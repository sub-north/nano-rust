# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Take a left-out check apart by test function, and write the tests that enter through the contract.

A conversion (graph_contract.convert) left a check out whole when one test of its files certainly
used a private name, and every test beside it that used the public interface alone left the
acceptance with it. Here the unit of decision is the test function together with what it needs:

- the function itself, with its decorators (its parametrization among them) and default values;
- what it uses of its own file: helper functions and classes, constants and imports, and of its
  class the methods it calls, the fixtures it takes, setUp and tearDown in their unittest and
  pytest spellings, its hooks, and whatever else stands in the class body; of a class with a
  base, every method that is no test, since the base may call any of them by its name (Django's
  setUpTestData, an overridden run);
- fixtures: those it takes by parameter name or names in ``usefixtures``, in its class, its file
  and the conftest.py files above it, every autouse fixture in reach, and what each of those
  uses in turn;
- what runs for every test of the file: the file's top level outside its definitions, pytest's
  hooks and the module's setup functions, an import that nothing else of the file names and a
  plain import of a module inside a package (``import pkg.plugins``: what importing does may be
  all either is there for), the test modules its imports bring, every package __init__.py above
  it, and what every conftest.py above it runs when pytest loads it: its imports and statements,
  and what its definitions evaluate (the decorators and defaults of each fixture, taken or not).

A test that a class pytest collects inherits from another class of the file is a test of that
class as well (``TestFive::test_total``), as pytest collects it: it is written with the class.

Every test of a left-out check's files gets one disposition:

- ``kept``: its whole file uses nothing beyond the contract (another file cost the check), so the
  file runs as it stands, in a check of its own;
- ``recovered``: the test and what it needs use nothing beyond the contract. It is written into a
  new test file beside the original one, which holds the recovered tests of that file and what
  they need of it, line for line as they stand there: no assertion is touched. The file enters
  the manifest as a contract check of its own, and a job measures it like any check (it has to
  pass on the original, the same way each time, and to fail with its capability knocked out);
- ``migrate``: the test, or something it needs, uses a private name or a name outside the
  contract, but it also uses the public interface: the behavior it protects needs a test written
  another way, which is the test design's to do. So does a test that nothing shows to test a
  capability, and one that reads a file no candidate can hold (both below);
- ``internal``: what it reads of the project is all beyond the contract: nothing of the public
  interface is tested by it;
- ``not_behavior``: it holds no statement;
- ``deselected``: its check's own selection deselects it, a ``-k`` or ``-m`` expression or a node
  id given to ``--deselect`` (take_apart): the check never ran it, and it is not written.

No private name is stated in the contract for a recovered test: one that needs such a name is not
recovered. A name the contract already states (for a check that was kept whole) is in the contract.
A test that names something by its own test file's module name in a string is not recovered
either: what it says holds in that file alone (click: a test expects ``<test_options.Class1
object at ...>``, how an object of a class the test file defines is printed), and a written
file has another name. Nor is one that finds something by its own file's name
(``Path(__file__).with_suffix(".json")``, a plugin's fixture that keeps a module's files under
its name: _own_path); a path built from the file's directory alone holds beside it as well.

A test is recovered only where something shows which capability it tests, or may. What
shows it is read from the test's own part of its file (Module.closure, exact): the test with
what it asks for as Python scopes names, and nothing that is written for every test of the
file, so that an autouse fixture or a statement of the file's top level shows nothing of one
test, and neither does a local variable called like an import or like a fixture. In that
part: a name of the project that it reads or imports; a fixture of a conftest.py that it
asks pytest for and that does; a test module it imports that does; a module of the project
that it imports by a name in a string; or a command of a Python interpreter that it writes
out and that runs a module of the project with ``-m`` or source that uses the project with
``-c``. Where the part may reach the project in a way that no reading follows, the
conversion does not know, and the test stays where it always was, recovered with its check's
capabilities (Recovery._unfollowed): it starts a program or runs or imports code that it
names only when it runs, it asks for a fixture that neither its file nor a conftest.py above
it defines (one of a plugin, or one that a conftest.py imports), it reads a name that only
a star import of the project or of a test module can bind, or it imports relatively from
what is no test module (tests that lie inside the package). A test without any of these (it
checks the text of a workflow file, a license, the layout of the repository) would enter the
acceptance of the capabilities its check happened to declare, beside the tests that do test
them, and nothing after the conversion judges one test of a check: it is ``migrate``, with
those capabilities, whose designers are given it. A test that reads a file which other tools
run or obey (rewrite.acted_on: a workflow under .github, an agent's or an editor's settings)
is ``migrate`` too, unless the manifest carries that file or its check declared it as an
input: what an author writes at such a path is left out of every candidate, so no candidate
could pass the test.

A recovered test belongs to the capabilities whose public names it and its closure use, each
found as the conversion finds where a name belongs. A capability that the selection of a job
always holds beside another one of the test (it is required, or the other depends on it or
lies below it) is left out of the list, so that a check declares the capabilities whose
selection decides whether its tests can run, and one check holds the tests that share that
list. The tests of one file may therefore be written into several files.

Beside what it tests, a check declares what its file cannot be collected and run without
(Recovery.declared): the capabilities of every project name that the text uses, the names it
only imports among them and for each name the modules above it, of a module it imports by a
name in a string, and of what the files around the test use that run with it (the test
modules its imports bring, the package __init__.py files above it, and of every conftest.py
above it the imports of its top level, what it runs for every test and the fixtures the test
takes). cactus-core: a file of the tests of training imported speech at its top, its check
declared training alone, and a selection without speech kept a check no candidate could
pass. The file is not written another way for it: it is the file without its other tests,
as it stands, and the check says that it needs speech. Of what a file needs, a capability
that every selection holds decides nothing and is not declared (tqdm: the required
capability that owns the package's __init__.py depends on the parts it re-exports; counted,
it would stand for all of them and every check would be a check of it alone). What a check
tests stays in its list whatever else the file needs: the check is still the check of that.

A selection that leaves out one of the capabilities a recovered check declares retires the
check (capabilities.classify_checks): its tests use what was left out, nobody wrote the check
and so nobody could adapt it, and the record of the original checks then says that those
tests are outside the selected scope.

How a file is read. Its top-level statements are its parts; a class's body is read the same
way. A part is needed when its name is one of the words the needed code holds: a name it reads,
a parameter (pytest hands a fixture by a parameter's name), an attribute's name for the members
of a class, a string that spells an identifier (``usefixtures("db")``). That takes more than
Python would (a local variable called like a helper brings the helper), never less, so a test
may be held back that could have been recovered, and none is recovered whose text lacks what it
uses. Whether text is coupled is judged by the one definition the conversion and the freeze
audit share (graph_contract.private_structure, graph_contract.uses), on the text as it would be
written: first each test with its closure, then the file that holds them together, since a
reading that infers an instance from every binding of a name can find in the whole what no part
showed. A test the whole is coupled through is held back, and the rest is judged again.
"""
from __future__ import annotations

import ast
import builtins
import copy
import json
import re
from pathlib import Path, PurePosixPath

from .original_checks import DESELECTED
from .repository import RECOVERED_TEST_PREFIX, pytest_class, pytest_function, pytest_tests, pytest_unittest

PREFIX = RECOVERED_TEST_PREFIX  # how a written file's name starts: a test file wherever it lies (repository.recovered_test)
MAX_TESTS = 5000   # test functions of one file that are judged
MAX_NAMES = 10     # names a test's entry lists
MAX_REASON = 300   # characters of a reason
MAX_ROUNDS = 8     # times the tests of one written file are judged together
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
# What a file's top level binds for pytest or Python to find, read by nobody in the file itself.
_READ_BY_NAME = frozenset({"pytestmark", "pytest_plugins", "collect_ignore", "collect_ignore_glob"})
# Functions pytest, unittest and nose call by name around the tests of a module, and of a class.
_MODULE_SETUP = frozenset({"setup_module", "teardown_module", "setup_function", "teardown_function", "setUpModule",
                           "tearDownModule", "setup", "teardown"})
_CLASS_SETUP = frozenset({"setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp", "asyncTearDown",
                          "setup_method", "teardown_method", "setup_class", "teardown_class", "setup", "teardown"})
_HEADER = re.compile(r"^# Generated by nanolize contract-propose from (.+)\. Do not edit\.\r?$", re.M)
HEADER_LINES = 60  # lines from a file's top among which its header is looked for
_FORMS = {
    "import": "imports the private name {name}",
    "attribute": "reads the private attribute {name} off a name it imported",
    "instance": "reads the private attribute {name} off an instance it made",
    "derived": "reads the private attribute {name} through a class its file derives from a class of the project",
    "named": "names {name} in a string given to getattr, setattr or a patch",
    "spelled": "spells {name} in a string",
    "computed": "names {name} in a string it puts together when it runs, which no reading can follow",
    "assigned": "assigns or deletes {name}, which the external contract does not cover",
    "outside": "uses {name}, which the external contract does not cover",
    "own_file": "names something by its own test file's module name ({name}) in a string, which holds in that file alone",
    "own_path": "finds something by its own test file's name ({name}), which another file's name does not find",
    "tool_file": "reads {name}, a file that other tools run or obey: no candidate holds it",
}
_NOT_NAMES = frozenset({"own_file", "own_path", "tool_file"})  # the forms whose name is none of the project's
NO_EVIDENCE = "It reads no name of the project's contract, so nothing shows which capability it tests."
MAX_PATH = 300  # characters of a path that a test names
# The fixtures of pytest itself that hand a test nothing of a project.
# pytest's fixtures that hand a test a temporary directory: what a test makes there is its own.
_TEMPORARY = frozenset({"tmp_path", "tmpdir", "tmp_path_factory", "tmpdir_factory"})
_PYTEST_FIXTURES = frozenset({
    "tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory", "capsys", "capsysbinary", "capfd", "capfdbinary", "caplog",
    "monkeypatch", "recwarn", "request", "cache", "pytestconfig", "record_property", "record_xml_attribute",
    "record_testsuite_property", "doctest_namespace", "subtests"})
# Words by which a test starts another program, or runs or imports code that it names only when it runs:
# what that reaches, no reading follows.
_OPAQUE = frozenset({
    "subprocess", "Popen", "popen", "system", "check_output", "check_call", "getoutput", "getstatusoutput", "runpy",
    "run_module", "run_path", "exec", "eval", "pexpect", "__import__", "importlib", "import_module", "execv", "execve",
    "execvp", "execl", "execlp", "spawnv", "spawnl", "spawnvp", "spawnlp", "startfile", "multiprocessing", "entry_points",
    "load_entry_point", "pkg_resources", "getfixturevalue", "pytester", "testdir", "script_runner"})
# Fixtures of pytest plugins that keep a test module's files under the module's name (pytest-datadir,
# pytest-regressions, syrupy and pytest-snapshot): a written file of another name finds none of them.
_KEYED = frozenset({"datadir", "original_datadir", "data_regression", "file_regression", "num_regression",
                    "dataframe_regression", "ndarrays_regression", "image_regression", "snapshot"})
_REQUESTED = (("path",), ("fspath",), ("node", "path"), ("node", "fspath"), ("module", "__file__"))  # request.<these>
_SAME_PATH = frozenset({"Path", "PurePath", "PosixPath", "PurePosixPath", "WindowsPath", "abspath", "realpath",
                        "normpath", "str", "fspath", "local"})  # calls that give the path they are given, as a path or text
# What reads a path's name: its parts and what is made of them, and what text is cut or made of it.
_NAMING = frozenset({"stem", "name", "suffix", "suffixes", "with_suffix", "with_name", "with_stem", "basename",
                     "purebasename", "ext", "new", "replace", "split", "rsplit", "partition", "rpartition",
                     "removesuffix", "rstrip", "strip"})


def header(source):
    """The lines a written file starts with: what it is, and the original file it was written from,
    which is how a later conversion knows the file as its own (written_from)."""
    return ("# Generated by nanolize contract-propose from " + source + ". Do not edit.\n"
            "# The tests of that file that use the project's external contract alone, with what they need of\n"
            "# the file, line for line as they stand there. Run nanolize contract-propose again to regenerate it.\n")


def written_from(text):
    """The original test file a written file names in its header, or None for any other text. The
    header is the file's first line as it is written, and is looked for among its first
    HEADER_LINES: a hook of the repository may have put a notice of its own above it."""
    found = _HEADER.search("".join(text.splitlines(keepends=True)[:HEADER_LINES]))
    return found.group(1) if found else None


def _apart_from_layout(text):
    """What Python text holds apart from its layout, its comments and the order and grouping of
    its imports: (the names its top level imports, its other statements in order). What a
    formatter or an import sorter changes is not in it. None for text that does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    imports, rest = set(), []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.update(("", alias.name, alias.asname, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.update((node.module or "", alias.name, alias.asname, node.level) for alias in node.names)
        else:
            rest.append(ast.dump(node))
    return imports, rest


def contents(root, paths):
    """{path: the bytes that stand there, None where nothing does} for ``paths`` under ``root``:
    what restore puts back."""
    found = {}
    for path in paths:
        target = Path(root) / path
        try:
            found[path] = target.read_bytes() if target.is_file() and not target.is_symlink() else None
        except OSError:
            found[path] = None
    return found


def restore(root, before):
    """Put ``before`` (contents) back: a conversion that is refused after it wrote its files
    leaves the repository as it found it."""
    for path, data in before.items():
        target = Path(root) / path
        try:
            if data is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(data)
        except OSError:
            pass  # the refusal that brought this about is what the caller is told


def is_recovered(path):
    """Whether a path is named as the files written here are."""
    return PurePosixPath(path).name.startswith(PREFIX)


def is_recovered_check(check):
    """Whether a manifest check is one a conversion added for the tests it recovered: a contract
    check whose test files are all files written here."""
    nodes = [node for node in check.get("test_nodes") or [] if isinstance(node, str)]
    return check.get("role") == "contract" and bool(nodes) and all(is_recovered(node.split("::", 1)[0]) for node in nodes)


def _last(node):
    node = node.func if isinstance(node, ast.Call) else node
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _fixture(node):
    """(the names under which a function is a fixture, whether it is used without being asked for);
    no name for a function that is none."""
    for decorator in node.decorator_list:
        if _last(decorator) in {"fixture", "yield_fixture"}:
            given = {item.arg: item.value for item in decorator.keywords} if isinstance(decorator, ast.Call) else {}
            name, auto = given.get("name"), given.get("autouse")
            names = [name.value] if isinstance(name, ast.Constant) and isinstance(name.value, str) else [node.name]
            # Anything but a literal false may be true when the file runs.
            return names, auto is not None and not (isinstance(auto, ast.Constant) and not auto.value)
    return [], False


def _is_test(node, naming=None, unittest=False):
    """Whether a statement is a test function as repository.holds_tests counts one: by the name the
    project's pytest configuration gives a test (``naming``: repository.pytest_naming; a unittest
    case's methods by ``test``), and no fixture."""
    return pytest_function(node, naming, unittest)


def _collected(node, naming=None):
    """Whether pytest collects the class: by its name (``naming``), or as a unittest case by a base's name."""
    return pytest_class(node, naming)


def _dunder(name):
    return name.startswith("__") and name.endswith("__")


def _empty(node):
    """Whether a function holds no statement but a docstring, ``pass`` or ``...``."""
    return all(isinstance(item, ast.Pass) or isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)
               for item in node.body)


def _first_line(node):
    return min([node.lineno, *(item.lineno for item in getattr(node, "decorator_list", ()))])


def _own_path(text):
    """{what: the lines it stands on} where Python text finds something by its own file's name:
    ``__file__``, or pytest's ``request.path`` (``fspath``, ``node.path``, ``module.__file__``),
    read for that name (``Path(__file__).with_suffix(".json")``, ``os.path.basename(__file__)``,
    ``__file__[:-3]``, ``request.path.stem``); and a parameter named like a fixture of a plugin
    that keeps a test module's files under the module's name (_KEYED: ``datadir``,
    ``data_regression``, ``snapshot``) where the text defines no function of that name. A file
    written from it has another name. It lies in the same directory: a path built from that
    alone (``Path(__file__).parent``, ``os.path.dirname(__file__)``) still holds, and so does the
    file's own path given whole (``pytest.main([__file__])``)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    above = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    defined = {node.name for node in ast.walk(tree) if isinstance(node, _FUNCTIONS)}
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg in _KEYED and node.arg not in defined:
            found.setdefault(node.arg, set()).add(node.lineno)
            continue
        chain, base = [], node
        while isinstance(base, ast.Attribute):
            chain.append(base.attr)
            base = base.value
        if isinstance(node, ast.Name) and node.id == "__file__":
            name = "__file__"
        elif isinstance(node, ast.Attribute) and isinstance(base, ast.Name) and base.id == "request" \
                and tuple(reversed(chain)) in _REQUESTED:
            name = "request." + ".".join(reversed(chain))
        else:
            continue
        current = node
        while True:  # through what gives the same path: Path(__file__), os.path.abspath(...), .resolve()
            parent = above.get(id(current))
            if isinstance(parent, ast.Call) and parent.args and parent.args[0] is current and _last(parent) in _SAME_PATH:
                current = parent
            elif isinstance(parent, ast.Attribute) and parent.attr in {"resolve", "absolute"} \
                    and isinstance(above.get(id(parent)), ast.Call):
                current = above[id(parent)]
            else:
                break
        parent = above.get(id(current))
        if (isinstance(parent, ast.Attribute) and parent.attr in _NAMING
                or isinstance(parent, ast.Call) and any(item is current for item in parent.args)
                and _last(parent) in {"basename", "splitext", "split"}
                or isinstance(parent, ast.Subscript) and parent.value is current
                or isinstance(parent, (ast.BinOp, ast.FormattedValue))):
            found.setdefault(name, set()).add(node.lineno)
    return {name: sorted(lines) for name, lines in found.items()}


def _words(nodes):
    """(names, attribute names) the statements ``nodes`` hold: what they may need of the code around
    them. A name they read or bind, a parameter, a string that spells an identifier; and apart
    from these the names of the attributes they read."""
    names, attributes, pending = set(), set(), list(nodes)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Attribute):
            attributes.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 100 \
                and node.value.isidentifier():
            names.add(node.value)
        pending.extend(ast.iter_child_nodes(node))
    return names, attributes


def _targets(node):
    """The plain names an assignment binds, or None when it binds anything else (an attribute, an item)."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    found, pending = set(), list(targets)
    while pending:
        target = pending.pop()
        if isinstance(target, ast.Name):
            found.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            pending.extend(target.elts)
        elif isinstance(target, ast.Starred):
            pending.append(target.value)
        else:
            return None
    return found


class _Part:
    """One statement of a module's top level or of a class body, or the statements that share a
    line with it. ``kind`` says when it is written: ``always``; ``import`` (name by name, those at
    the positions of ``always`` whenever the file is); ``plain`` and ``class`` (when a name of
    ``names`` is needed); in a class body also ``test`` and ``needed``. ``names`` are the names it
    is needed by."""

    def __init__(self, node):
        self.nodes, self.start, self.end = [node], _first_line(node), node.end_lineno
        self.kind, self.names, self.test = "always", set(), False
        self.aliases, self.members, self.shell, self.collected = [], [], [], False
        self.always = set()  # of an import, the names always written
        self._words = None

    @property
    def words(self):
        """What the part holds when it is written whole; of a class, what always stands in it."""
        if self._words is None:
            always = [node for member in self.members if member.kind == "always" for node in member.nodes]
            self._words = _words(self.shell + always if self.kind == "class" else self.nodes)
        return self._words


def _grouped(body):
    """The statements ``body`` as parts, those that share a line as one."""
    parts = []
    for node in body:
        if parts and _first_line(node) <= parts[-1].end:
            parts[-1].nodes.append(node)
            parts[-1].end = max(parts[-1].end, node.end_lineno)
        else:
            parts.append(_Part(node))
    return parts


def _bound(nodes):
    """The names the statements ``nodes`` bind where they stand, those under their if, try, with and
    loop blocks included: what a part that is always written gives the rest of the file."""
    from .graph_contract import _statements

    found = set()
    for node in _statements(nodes):
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
            found.update(inner.id for inner in ast.walk(node) if isinstance(inner, ast.Name)
                         and isinstance(inner.ctx, ast.Store))
    return found


def _rebound(node):
    """Every name the statement ``node`` may bind or unbind in the scope it stands in, for a reading
    in which a name must mean one thing: what _bound finds, and what it has no use for: the name of
    an assignment expression anywhere in the statement (in a decorator, a default, a condition), a
    name ``del`` unbinds (the scope around is then met under it again), the name of an ``except``
    clause, what a ``match`` pattern captures, a type alias, an import under a ``match``, and a name
    declared ``global`` or ``nonlocal`` (bound here, it is another scope's). What a function, a
    lambda or a class inside the statement binds in its own body is not the statement's, and the
    variable of a comprehension is the comprehension's."""
    found, pending = set(_bound([node])), [node]
    while pending:
        item = pending.pop()
        if isinstance(item, ast.Name):
            found.update([item.id] if isinstance(item.ctx, (ast.Store, ast.Del)) else [])
        elif isinstance(item, (*_FUNCTIONS, ast.ClassDef)):
            found.add(item.name)
            # Evaluated where the statement stands: its decorators, and a function's defaults and annotations
            # or a class's bases. Its body is a scope of its own.
            pending.extend([*item.decorator_list, *([item.args, *([item.returns] if item.returns else [])]
                                                    if isinstance(item, _FUNCTIONS) else [*item.bases, *item.keywords])])
        elif isinstance(item, ast.Lambda):
            pending.append(item.args)
        elif isinstance(item, ast.comprehension):
            pending.extend([item.iter, *item.ifs])
        else:
            if isinstance(item, (ast.Global, ast.Nonlocal)):
                found.update(item.names)
            elif isinstance(item, (ast.Import, ast.ImportFrom)):
                found.update((alias.asname or alias.name).split(".")[0] for alias in item.names)
            elif isinstance(item, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                found.update([item.name] if item.name else [])
            elif isinstance(item, ast.MatchMapping):
                found.update([item.rest] if item.rest else [])
            pending.extend(ast.iter_child_nodes(item))
    return found


def _module_parts(body, naming=None):
    """The parts of a module's top level, each with its kind; a test is named as ``naming`` says
    (repository.pytest_naming)."""
    parts = _grouped(body)
    for part in parts:
        node = part.nodes[0]
        if len(part.nodes) > 1:
            part.names = _bound(part.nodes)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            star = any(alias.name == "*" for alias in node.names)
            if star or isinstance(node, ast.ImportFrom) and node.module == "__future__":
                part.names = _bound([node])
            else:
                part.kind = "import"
                part.aliases = [(alias.asname or alias.name).split(".")[0] for alias in node.names]
                part.names = set(part.aliases)
                # import pkg.plugins binds pkg and runs pkg.plugins, which may be all it is there for
                # (a module that registers something when it is imported): written whenever the file is.
                part.always = {position for position, alias in enumerate(node.names)
                               if isinstance(node, ast.Import) and "." in alias.name and not alias.asname}
        elif isinstance(node, _FUNCTIONS):
            names, auto = _fixture(node)
            part.names = {node.name, *names}
            part.test = _is_test(node, naming)
            if not (auto or node.name in _MODULE_SETUP or node.name.startswith("pytest_") or _dunder(node.name)):
                part.kind = "plain"
        elif isinstance(node, ast.ClassDef):
            part.kind, part.names, part.collected = "class", {node.name}, _collected(node, naming)
            part.shell = [*node.decorator_list, *node.bases, *(item.value for item in node.keywords)]
            part.members = _class_parts(node.body, part.collected, _based(node), naming, pytest_unittest(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names = _targets(node)
            if names is None or names & _READ_BY_NAME or any(_dunder(name) for name in names):
                part.names = _bound([node])
            else:
                part.kind, part.names = "plain", names
        else:
            part.names = _bound([node])
    return parts


def _based(node):
    """Whether a class is made of another class than ``object``, or by a metaclass it names."""
    return bool(node.keywords) or any(not (isinstance(base, ast.Name) and base.id == "object") for base in node.bases)


def _class_parts(body, collected, based=False, naming=None, unittest=False):
    """The parts of a class body. Only a class that pytest collects is taken apart: its tests are
    its own, and a method of it that is no test is written when something names it, where the
    class has no base (``based``: _based). Pytest calls such a class's methods by name only as its
    setup and teardown, its autouse fixtures and its hooks (pytest_generate_tests), which are
    always written. A base may call any method by its name, from a file that is not this one
    (Django's TestCase calls setUpTestData, unittest's calls an overridden run): of a class with
    one, every method that is no test is always written. Any other class stands whole: what calls
    its methods is mostly not in the file (a subclass of a class of the project overrides what the
    project calls; a method named like a test runs with every class that inherits it). A test is
    named as ``naming`` says, of a unittest case (``unittest``) by ``test``."""
    parts = _grouped(body)
    for part in parts:
        node = part.nodes[0]
        if not collected or len(part.nodes) > 1 or not isinstance(node, _FUNCTIONS):
            continue
        names, auto = _fixture(node)
        part.names = {node.name, *names}
        if auto or node.name in _CLASS_SETUP or _dunder(node.name) or node.name.startswith("pytest_"):
            continue
        if _is_test(node, naming, unittest):
            part.kind, part.test = "test", True
        elif not based:
            part.kind = "needed"
    return parts


def _requested(node):
    """The fixtures that a test or a fixture function asks pytest for: its parameters, but for the
    object or class a method is given, a parameter with a default, and a name that one of its
    decorators hands it (the names of a parametrization, a keyword of a decorator's call)."""
    arguments = node.args
    positional = [*arguments.posonlyargs, *arguments.args]
    named = [item.arg for item in positional[:len(positional) - len(arguments.defaults)]]
    named += [item.arg for item, default in zip(arguments.kwonlyargs, arguments.kw_defaults) if default is None]
    handed = {"self", "cls"}
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call):
            handed.update(item.arg for item in decorator.keywords if item.arg)
            if _last(decorator) == "parametrize":
                first = decorator.args[0] if decorator.args else next(
                    (item.value for item in decorator.keywords if item.arg == "argnames"), None)
                items = first.elts if isinstance(first, (ast.List, ast.Tuple)) else [first]
                handed.update(name.strip() for item in items if isinstance(item, ast.Constant)
                              and isinstance(item.value, str) for name in item.value.split(","))
    return [name for name in named if name not in handed]


def _evaluated(node):
    """What Python evaluates of a definition where it stands, without calling it: of a function its
    decorators, its defaults and its annotations; of a class its decorators, bases and keywords and
    its body, each definition in it read the same way. Any other statement is itself."""
    if isinstance(node, _FUNCTIONS):
        arguments = node.args
        given = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                 *(item for item in (arguments.vararg, arguments.kwarg) if item is not None)]
        return [*node.decorator_list, *arguments.defaults, *(item for item in arguments.kw_defaults if item is not None),
                *(item.annotation for item in given if item.annotation is not None),
                *([node.returns] if node.returns is not None else [])]
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(item.value for item in node.keywords),
                *(found for item in node.body for found in _evaluated(item))]
    return [node]


def _shell(node):
    """A definition as it is written where what it evaluates is all of it that runs (_evaluated):
    a function with ``...`` for its body, a class whose definitions are written the same way."""
    shell = copy.copy(node)
    if isinstance(node, _FUNCTIONS):
        shell.body = [ast.Expr(ast.Constant(...))]
    elif isinstance(node, ast.ClassDef):
        shell.body = [_shell(item) for item in node.body]
    return shell


class _Selection:
    """What of a module is written: its parts (by position), of an import the names it keeps, of a
    class the members beside those that always stand; ``shells``, the definitions of which only
    what they evaluate is written (_shell); and ``words``, the names all of it holds.
    Of an exact closure (Module.closure) also ``asked``, the names it reads that are no variables
    of its own functions, ``fixtures``, the fixtures it asks pytest for, and ``attributes``,
    the attributes it reads."""

    def __init__(self):
        self.parts, self.aliases, self.members, self.words, self.shells = set(), {}, {}, set(), set()
        self.asked, self.fixtures, self.attributes = set(), set(), set()

    def holds(self, index, member=None):
        """Whether the part ``index`` is written, or of a class its member ``member``."""
        if member is None:
            return index in self.parts or bool(self.aliases.get(index))
        return member in self.members.get(index, ())


class Module:
    """A test file read into its parts (see the module's docstring). ``tests`` are its test
    functions in the order pytest collects them (repository.pytest_tests, as the project's pytest
    configuration names tests: ``naming``, repository.pytest_naming), each ``(name, part,
    member)``: ``name`` as an id ends (``test_x``, ``TestA::test_x``), ``member`` None for a
    function of the top level. A test that a class pytest collects inherits from a class of the
    file is the class's own test (``TestB::test_x``), at the part and member that define it;
    ``collecting`` gives for its name the part of the class that pytest collects it from."""

    def __init__(self, text, naming=None):
        self.lines = text.splitlines(keepends=True)
        self.tree = ast.parse(text)
        self.parts = _module_parts(self.tree.body, naming)
        # An import that nothing else of the file names is there for what importing does: always written.
        named = _words([node for part in self.parts if part.kind != "import" for node in part.nodes])[0]
        for part in self.parts:
            part.always |= {position for position, name in enumerate(part.aliases) if name not in named}
        places, classes = {}, {}  # each function definition's (part, member); each class's part
        for index, part in enumerate(self.parts):
            places.update((id(node), (index, None)) for node in part.nodes)
            classes.update((id(node), index) for node in part.nodes if isinstance(node, ast.ClassDef))
            for position, member in enumerate(part.members):
                places.update((id(node), (index, position)) for node in member.nodes)
        self.tests, self.collecting = [], {}
        for name, function, owner in pytest_tests(self.tree, naming):
            index, position = places[id(function)]
            self.tests.append((name, index, position))
            if owner is not None and classes[id(owner)] != index:  # inherited: collected from the class that inherits it
                self.collecting[name] = classes[id(owner)]
        # The fixtures the top level defines, by the names tests ask for them.
        self.fixtures = {name for part in self.parts if len(part.nodes) == 1 and isinstance(part.nodes[0], _FUNCTIONS)
                         for name in _fixture(part.nodes[0])[0]}
        self._where = None  # {id of a Name node: the scope it stands in} (graph_contract._variables), when asked for
        self.naming, self._tested = naming, {id(self.node(test)) for test in self.tests}

    def node(self, test):
        """The function definition of a test of ``tests``."""
        _, index, member = test
        part = self.parts[index]
        return (part if member is None else part.members[member]).nodes[0]

    def _asks(self, nodes):
        """``(names, attributes, fixtures)`` that the statements ``nodes`` ask of what stands around
        them, as Python scopes names: the names they read that are no variables of their own
        functions (a local variable called like a helper of the file asks for nothing), the
        attributes they read, and the fixtures a test or a fixture among them asks pytest for
        (_requested, and the names given to usefixtures or getfixturevalue in a string). A test
        is one that pytest collects from the file (``tests``, an inherited one too) or that the
        project's configuration names as one (``naming``)."""
        if self._where is None:
            from .graph_contract import _variables

            self._where = _variables(self.tree)[0]
        names, attributes, fixtures = set(), set(), set()
        for top in nodes:
            if isinstance(top, _FUNCTIONS) and (id(top) in self._tested or _is_test(top, self.naming)
                                                or _fixture(top)[0]):
                fixtures.update(_requested(top))
            for node in ast.walk(top):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    scope = self._where.get(id(node))
                    if scope is None or scope.binder(node.id).parent is None:
                        names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    attributes.add(node.attr)
                elif isinstance(node, ast.Call) and _last(node) in {"usefixtures", "getfixturevalue"}:
                    fixtures.update(item.value for item in node.args
                                    if isinstance(item, ast.Constant) and isinstance(item.value, str))
        return names, attributes, fixtures

    def closure(self, tests=(), wanted=(), whole=False, exact=False, loaded=False, bare=False):
        """The selection that holds ``tests`` and everything they need, with what is always written
        and whatever binds a name of ``wanted``; with ``whole``, the file without its other
        tests: everything else of it stands, needed or not. With ``loaded``, everything the file
        runs when it is imported (a conftest.py, which pytest loads as it stands): every import
        whole, every statement but a definition, and of a function or class that nothing needs
        what its definition evaluates (``shells``: its decorators, defaults and annotations, and
        of a class what its body holds besides the bodies of its methods).

        With ``exact``, the tests' own part of the file and no more: what they ask for as Python
        scopes names (_asks: not every word they hold), followed the same way, and nothing that
        is written for every test of the file (a statement of its top level, an autouse
        fixture, an import that is written whenever the file is). That is no text to write (it
        may lack what the tests need to run); it is what a reading asks to know what a test
        itself does. Not asked together with ``loaded``.

        With ``bare``, without the imports that are written whenever the file is (``_Part.always``)
        unless something of the selection names them: what the tests hold of the file by name."""
        chosen, names, attributes = _Selection(), set(wanted), set()

        def ask(nodes):
            found = self._asks(nodes)
            names.update(found[0] | found[2])
            attributes.update(found[1])
            chosen.asked.update(found[0])
            chosen.fixtures.update(found[2])

        def enter(index):
            part = self.parts[index]
            chosen.parts.add(index)
            if part.kind == "class":
                chosen.members.setdefault(index, set())
            if exact:
                ask(part.shell + [node for member in part.members if member.kind == "always" for node in member.nodes]
                    if part.kind == "class" else part.nodes)
            else:
                names.update(part.words[0])
                attributes.update(part.words[1])

        def take(index, position):
            member = self.parts[index].members[position]
            chosen.members[index].add(position)
            if exact:
                ask(member.nodes)
            else:
                found = _words(member.nodes)
                names.update(found[0])
                attributes.update(found[1])

        for index, part in enumerate(self.parts):
            if part.always and not exact and not bare:
                chosen.aliases[index] = set(part.always)
            if part.kind == "always" and not exact or whole and part.kind != "import" and not part.test:
                enter(index)
            elif loaded and part.kind == "import":
                chosen.aliases[index] = set(range(len(part.aliases)))
            elif loaded and part.kind == "class" or loaded and isinstance(part.nodes[0], _FUNCTIONS):
                found = _words(_evaluated(part.nodes[0]))  # what defining it runs, needed or not
                names.update(found[0])
                attributes.update(found[1])
            elif loaded:
                enter(index)
        for name, index, member in tests:
            for place in (self.collecting.get(name), index):  # an inherited test: with the class that inherits it
                if place is not None and place not in chosen.parts:
                    enter(place)
            if member is not None and member not in chosen.members[index]:
                take(index, member)
        if whole:
            for index, part in enumerate(self.parts):
                if part.kind == "import":
                    chosen.aliases[index] = set(range(len(part.aliases)))
                for position, member in enumerate(part.members if index in chosen.parts else ()):
                    if member.kind == "needed" and position not in chosen.members[index]:
                        take(index, position)
        changed = True
        while changed:
            changed = False
            for index, part in enumerate(self.parts):
                if part.kind == "import":
                    kept = chosen.aliases.setdefault(index, set())
                    more = {position for position, name in enumerate(part.aliases) if name in names} - kept
                    kept |= more  # an import reads nothing of the file
                elif index not in chosen.parts and part.names & names:
                    enter(index)
                    changed = True
                if part.kind == "class" and index in chosen.parts:
                    for position, member in enumerate(part.members):
                        if member.kind != "always" and position not in chosen.members[index] \
                                and member.names & (names | attributes):
                            take(index, position)
                            changed = True
        if loaded:
            chosen.shells = {index for index, part in enumerate(self.parts) if index not in chosen.parts and (
                part.kind == "class" or part.kind != "import" and isinstance(part.nodes[0], _FUNCTIONS))}
        chosen.words, chosen.attributes = names, attributes
        return chosen

    def render(self, chosen):
        """``(text, origin)``: the file with the parts of ``chosen`` alone, every line as it stands
        (an import that keeps some of its names is written again with those), and for each line of
        the text the part it came from, ``(part, member)``, None for a line after the last part.
        The lines between two parts (blank lines, comments) go with the part that follows them:
        a comment above a function that is not written is not written either."""
        out, origin = [], []

        def emit(first, last, mark):
            for line in self.lines[first - 1:last]:
                out.append(line if line.endswith("\n") else line + "\n")
                origin.append(mark)

        line = 1
        for index, part in enumerate(self.parts):
            before, line = line, part.end + 1
            if part.kind == "import":
                kept = chosen.aliases.get(index) or set()
                if not kept:
                    continue
                emit(before, part.start - 1, (index, None))
                if len(kept) == len(part.aliases):
                    emit(part.start, part.end, (index, None))
                else:
                    pruned = copy.copy(part.nodes[0])
                    pruned.names = [alias for position, alias in enumerate(part.nodes[0].names) if position in kept]
                    out.append(ast.unparse(pruned) + "\n")
                    origin.append((index, None))
            elif index in chosen.shells:  # what its definition evaluates, written again
                for text in ast.unparse(_shell(part.nodes[0])).splitlines():
                    out.append(text + "\n")
                    origin.append((index, None))
            elif index not in chosen.parts:
                continue
            elif part.kind != "class":
                emit(before, part.end, (index, None))
            else:
                emit(before, part.start - 1, (index, None))
                inner, written = part.start, False
                for position, member in enumerate(part.members):
                    first, inner = inner, member.end + 1
                    if position == 0:  # the lines the class begins with stand, whatever follows them
                        emit(first, member.start - 1, (index, None))
                        first = member.start
                    if member.kind == "always" or position in chosen.members[index]:
                        emit(first, member.end, (index, position))
                        written = True
                emit(inner, part.end, (index, None))
                if not written:  # every statement of the body was a test that is not written
                    out.append(" " * part.members[0].nodes[0].col_offset + "pass\n")
                    origin.append((index, None))
        emit(line, len(self.lines), None)
        return "".join(out), origin


def references(tree, roots, aliases=None):
    """The project names a parsed source reads outside its import statements, each as far as its
    attributes go (``pkg.Class.method`` for ``Class.method`` after ``from pkg import Class``):
    what a test does with the project, apart from having imported it. ``roots`` are the
    project's top-level modules, ``aliases`` the names the source takes from a test-side module
    that binds them to names of the project (graph_contract.test_side_aliases). An imported
    name is followed as Python scopes it (graph_contract._shadowing): not where a function's
    own parameter or variable of that name hides it (``fetch = tmp_path / "x"`` in a test whose
    file imports ``fetch``). A name that the module itself binds again is still followed: it
    may be the import (``except ImportError: fast = None`` after ``from pkg import fast``)."""
    from .graph_contract import _shadowing

    aliases, skipped = dict(aliases or {}), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in roots:
                    aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module and node.module.split(".")[0] in roots:
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = node.module + "." + alias.name
    shadowed, _ = _shadowing(tree, set(aliases))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and id(node) not in skipped:
            chain, base = [], node
            while isinstance(base, ast.Attribute):
                skipped.add(id(base))
                chain.append(base.attr)
                base = base.value
            if isinstance(base, ast.Name) and base.id in aliases and id(base) not in shadowed:
                skipped.add(id(base))
                found.add(".".join([aliases[base.id], *reversed(chain)]))
        elif isinstance(node, ast.Name) and id(node) not in skipped and node.id in aliases \
                and id(node) not in shadowed and isinstance(node.ctx, ast.Load):
            found.add(aliases[node.id])
    return found


def _joined(node):
    """``(strings, start)`` for an expression that joins a path with ``/``: the strings it joins
    in order, and the expression they are joined to (``ROOT / ".github" / "workflows"``: the
    two names, and ROOT). No string where one of the parts after the start is not a string
    that is written out; no start where the first part is a string too."""
    parts = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)):
            return [], None
        parts.append(node.right.value)
        node = node.left
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value, *parts[::-1]], None
    return parts[::-1], node


def _sentence(subject, form, name, more):
    text = subject + " " + _FORMS[form].format(name=name) + (f" (and {more} more names)" if more else "")
    return text[:MAX_REASON]


class Recovery:
    """One conversion's judgement of the tests of its left-out checks.

    ``judge(text, path)`` reads Python text as the conversion reads the test file at ``path``:
    ``(found, beyond, used, places, named)``, the private structure it is coupled to ({name: form}), the names it uses outside
    the contract, every project name it uses, the lines of each name of ``found``, and the
    names it imports or runs by a name in a string; None for
    text that does not parse. ``tests`` holds the readable test-side sources by path,
    ``reached(files, sources, links, shared)`` is graph_contract._reached, ``belongs(name)`` the
    capability a project name belongs to (None when none), ``reduced(capabilities)`` the list a
    check declares for them, ``roots`` the project's top-level module names, ``texts`` the
    sources to read where they are more than ``tests``, ``aliases(path)`` the names a file
    takes from a test-side module that binds them to names of the project, and ``naming`` how the
    project's pytest configuration names tests (repository.pytest_naming; pytest's own where None).
    ``files`` are the files of the repository and ``carried`` those of them that the manifest
    carries into every candidate: by them a file that a test reads is known to be one no
    candidate holds. ``permanent`` are the capabilities that every selection holds."""

    def __init__(self, judge, tests, reached, belongs, reduced, roots, texts=None, aliases=None, files=(), carried=(),
                 permanent=(), naming=None):
        self.judge, self.tests, self.reached = judge, tests, reached
        self.belongs, self.reduced, self.roots = belongs, reduced, roots
        self.aliases, self.naming = aliases or (lambda path: {}), naming
        self.every, self.carried, self.permanent = frozenset(files), frozenset(carried), frozenset(permanent)
        # What is read: with the test modules a check runs by name, which are no test-side file to
        # any check but the one that names them (graph_contract.convert).
        self.texts = tests if texts is None else texts
        self.links, self.files, self.modules, self.shared = {}, {}, {}, {}

    def read(self, name):
        """A test-side file read as a whole: (what it holds beyond the contract, {name: form},
        the names outside the contract under the form ``outside``; the project names it uses;
        those it reads apart from importing them). A file that cannot be read holds something
        unknown, named by its path."""
        if name not in self.files:
            text = self.texts.get(name)
            self.files[name] = self._held(None if text is None else self.judge(text, name), name, text)
        return self.files[name]

    def whole(self, name):
        """What a test-side file holds beyond the contract, read as a whole (read)."""
        return self.read(name)[0]

    def _held(self, verdict, name, text=None):
        """(what text of the file ``name`` holds beyond the contract, the project names it uses,
        those that ``text`` reads apart from importing them when it is given), from how it was
        judged."""
        if verdict is None:
            return {name: "outside"}, frozenset(), frozenset()
        return ({**dict.fromkeys(verdict[1], "outside"), **verdict[0]}, frozenset(verdict[2]),
                frozenset(() if text is None else self._references(text, name)))

    def needs(self, used):
        """The capabilities that text which uses the project names ``used`` cannot be collected and
        run without: for each name the one it belongs to, and the one that the module or name
        right above it belongs to (``from pkg.api import run`` needs the capability that owns
        pkg/api.py beside the one whose contract lists ``pkg.api.run``). That is what the scope
        audit reads off an import. The packages further up are not counted: a candidate has a
        package there whatever it holds, and counting their owners made a check leave with a
        capability its file passes without (tqdm: the tests of tqdm.contrib.logging with the
        owner of tqdm/contrib/__init__.py)."""
        found = set()
        for name in used:
            parts = name.split(".")
            found.update(self.belongs(".".join(parts[:end])) for end in range(max(1, len(parts) - 1), len(parts) + 1))
        return found - {None}

    def declared(self, tested, used):
        """The capabilities a check declares for tests of the capabilities ``tested`` (their list)
        in text that uses the project names ``used``: those, and beside them what the text
        cannot be collected and run without (needs). Of what it needs, a capability that every
        selection holds decides nothing and is left out before the rest is reduced: one that
        owns the package's __init__.py and depends on the package's parts would otherwise stand
        for all of them. What the tests test stays in the list whatever the text needs beside
        it, so the check is still the check of that."""
        return sorted({*tested, *self.reduced(self.needs(used) - self.permanent)})

    def module(self, name):
        """The file ``name`` read into its parts, or None when it cannot be."""
        if name not in self.modules:
            try:
                self.modules[name] = Module(self.texts[name], self.naming)
            except (KeyError, SyntaxError, ValueError, RecursionError, MemoryError):
                self.modules[name] = None
        return self.modules[name]

    def around(self, path, text, names):
        """The files around a test, for the test file ``path`` written as ``text`` whose code holds
        the words ``names``: the test modules its imports bring (each read whole: importing one
        runs all of it), the package __init__.py files above it, and of every conftest.py above
        it what pytest runs of it when it loads it, its autouse fixtures and the fixtures the
        test takes (_conftest). ``(found, used)``: what they hold beyond the contract,
        ``[(subject, {name: form})]``, and the project names they use, which the test needs
        with them."""
        self.links.pop(path, None)  # the text at this path is another one each time
        shared = set()
        brought = self.reached([path], {**self.tests, path: text}, self.links, shared)
        self.links.pop(path, None)
        found, used = [], set()
        for name in brought:
            if name == path:
                continue
            if name in shared and PurePosixPath(name).name == "conftest.py" and self.module(name) is not None:
                held, needed, _ = self._conftest(name, names)
                subject = "the conftest.py above it, in what runs for every test or in a fixture the test takes,"
            else:
                held, needed, _ = self.read(name)
                subject = ("a file every test below it shares (" + name + ")" if name in shared
                           else "a test module it imports (" + name + ")")
            used |= needed
            if held:
                found.append((subject, held))
        return found, used

    def _conftest(self, name, names):
        """A conftest.py in the part a test runs: what it runs when pytest loads it (Module.closure
        with ``loaded``: its imports, every one of them whatever uses it, since pytest imports
        the file before any test below it, its statements, and what its definitions evaluate,
        the decorators and defaults of every fixture among them), its autouse fixtures, and its
        fixtures among ``names``. (What that part holds beyond the contract, the project names
        it uses, nothing.)"""
        module = self.module(name)
        wanted = frozenset(module.fixtures & set(names))
        if (name, wanted) not in self.shared:
            chosen = module.closure(wanted=wanted, loaded=True)
            self.shared[name, wanted] = self._held(self.judge(module.render(chosen)[0], name), name)
        return self.shared[name, wanted]

    def _shows(self, path, module, chosen):
        """Whether something shows which capability a test tests, or may, in its own part
        ``chosen`` of the file ``path`` (an exact closure of ``module``: the test with what it
        asks for; of a conftest.py, the fixtures that a test asks pytest for).

        It does where that part reads or imports a name of the project that belongs to a
        capability, also by a name in a string or in a command it writes out; where a test
        module it imports reads one; and where a fixture of a conftest.py above it that it
        asks for does, judged the same way. It may where the part reaches the project in a way
        no reading follows (_unfollowed): the conversion then does not know what the test
        tests, and the test stays with its check's capabilities, as it did before."""
        text = module.render(chosen)[0]
        if self.needs(self._references(text, path)):
            return True
        verdict = self.judge(text, path)
        if verdict is None or self.needs(verdict[2]) or self._unfollowed(path, module, chosen, text):
            return True
        self.links.pop(path, None)
        shared = set()
        brought = self.reached([path], {**self.tests, path: text}, self.links, shared)
        self.links.pop(path, None)
        within = PurePosixPath(path).name == "conftest.py"  # what a conftest.py imports is listed as shared
        for name in brought:
            kind = PurePosixPath(name).name
            if name == path or kind == "__init__.py":
                continue
            other = self.module(name)
            if name in shared and kind == "conftest.py":
                wanted = frozenset(other.fixtures & chosen.fixtures) if other is not None else None
                if wanted and self._shows(name, other, other.closure(wanted=wanted, exact=True)):
                    return True
            elif (name not in shared or within) and (self.needs(self.read(name)[2]) or self._opaque(name)):
                return True
        return False

    def _opaque(self, name):
        """Whether a test module may reach the project in a way no reading follows: it cannot be
        read, it holds a star import or a relative import of what is no test module, or a word
        by which code starts a program or runs code that it names when it runs (_OPAQUE)."""
        module = self.module(name)
        if module is None:
            return True
        names, attributes = _words(module.tree.body)
        return bool((names | attributes) & _OPAQUE) or any(
            isinstance(node, ast.ImportFrom) and (any(alias.name == "*" for alias in node.names)
                                                  or node.level and not self._test_side(name, node))
            for node in ast.walk(module.tree))

    def _test_side(self, path, node):
        """Whether every name of the relative import ``node`` in the file ``path`` comes from a
        test-side file: the module it names, or for ``from . import name`` that module or the
        package itself, among the sources read here. A name that stands for a name of the
        project (aliases) is followed where it is read and counts too."""
        above = [parent.as_posix() for parent in Path(path).parents]
        module = node.module.split(".") if node.module else []
        known = self.aliases(path)

        def found(parts):
            return any(stem and (stem + ".py" in self.texts or stem + "/__init__.py" in self.texts)
                       for base in above[node.level - 1:node.level]
                       for stem in ["/".join(([] if base == "." else [base]) + parts)])
        return all((alias.asname or alias.name) in known or found(module) or found(module + [alias.name])
                   for alias in node.names)

    def _unfollowed(self, path, module, chosen, text):
        """Whether the part ``chosen`` of the file ``path`` (``text`` as it is rendered) may reach
        the project in a way that no reading follows:

        - it holds a word by which code starts a program or runs or imports code that it names
          only when it runs (_OPAQUE: subprocess, os.system, runpy, exec, importlib);
        - it asks pytest for a fixture that the reading does not find: none of pytest's own that
          hand a test nothing of a project (_PYTEST_FIXTURES), none that the file binds, none
          that a conftest.py above the file defines (a fixture of a plugin, or one that a
          conftest.py imports or names in pytest_plugins, may be anything);
        - it reads a name that nothing in the file binds and that is no builtin, while the file
          has a star import of the project or of a test module, which may bind it;
        - it imports relatively from what is no test module (tests inside the package).
        """
        if (chosen.words | chosen.attributes) & _OPAQUE:
            return True
        bound = {name for part in module.parts for name in part.names}
        known = set(_PYTEST_FIXTURES) | bound | {
            name for part in module.parts for member in part.members
            if len(member.nodes) == 1 and isinstance(member.nodes[0], _FUNCTIONS) for name in _fixture(member.nodes[0])[0]}
        for parent in Path(path).parents:
            above = (parent / "conftest.py").as_posix()
            if above in self.texts and above != path:
                other = self.module(above)
                if other is None:
                    return True  # a conftest.py that cannot be read may define anything
                known |= other.fixtures
        if chosen.fixtures - known:
            return True
        stars = [node for part in module.parts for node in part.nodes
                 if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)]
        if any(name not in bound and not hasattr(builtins, name) for name in chosen.asked) and any(
                node.level or (node.module or "").split(".")[0] in self.roots or self._absolute_test_side(path, node)
                for node in stars):
            return True
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return True
        return any(isinstance(node, ast.ImportFrom) and node.level and not self._test_side(path, node)
                   for node in ast.walk(tree))

    def _absolute_test_side(self, path, node):
        """Whether the absolute import ``node`` in the file ``path`` names a test-side module: a
        file of that name beside the file, above it or at the repository's top."""
        parts = (node.module or "").split(".")
        return any(stem + ".py" in self.texts or stem + "/__init__.py" in self.texts
                   for parent in Path(path).parents
                   for stem in ["/".join(([] if parent.as_posix() == "." else [parent.as_posix()]) + parts)])

    def file(self, path, selected=None, fallback=(), inputs=(), deselected=frozenset()):
        """The tests of the file ``path``: ``{"tests": [...], "written": [...], "kept": ...}``.

        ``tests`` has one entry a test function, in the file's order (those of ``selected``, a
        predicate over a test's name, when given): ``name`` (as its id ends), ``disposition``,
        and where they apply ``reason``, ``names``, ``capabilities`` and ``group`` (the position
        in ``written`` of the file a recovered test is written into). ``written`` lists the files
        to write, each ``{"capabilities": [...], "tests": [names], "text": ...}`` without its
        header. ``kept`` is the capability list of the file when it runs as it stands, else None.
        ``fallback``: the capabilities its check declared, which a test lists that needs a test
        written another way and reads no public name: its designers are found by them.
        ``inputs``: the single files that check declared as inputs, which a check made here
        freezes as they are. A test of ``deselected`` (names), which the expression of the
        command the written file runs by deselects, is ``deselected``: never judged or written.
        None for a file that cannot be read or holds no test.

        Every test lists the capabilities whose public names it reads, else those of its check;
        a test that is recovered lists beside them what its text and the files around it
        cannot be collected and run without (declared). A test is recovered only where something shows which
        capability it tests (the module's docstring): one that reads no name of the contract
        is no criterion of the capabilities its check happened to declare."""
        module = self.module(path)
        if module is None or not module.tests:
            return None
        tests = [test for test in module.tests[:MAX_TESTS] if selected is None or selected(test[0])]
        entries, clean = [], {}
        for test in tests:
            name = test[0]
            if name in deselected:
                entries.append({"name": name, "disposition": "deselected", "reason": DESELECTED})
                continue
            if _empty(module.node(test)):
                entries.append({"name": name, "disposition": "not_behavior", "reason": "The test holds no statement."})
                continue
            chosen = module.closure([test])
            text, _ = module.render(chosen)
            verdict = self.judge(text, path)
            if verdict is None:
                entries.append({"name": name, "disposition": "migrate", "capabilities": list(fallback),
                                "reason": "The test and what it needs of its file could not be read apart."})
                continue
            found, beyond, used = verdict[:3]
            if self._own_name(text, path):
                found = {**found, PurePosixPath(path).stem: "own_file"}
            found = {**found, **dict.fromkeys(_own_path(text), "own_path")}
            lost = self._tool_files(text, inputs)
            if lost:
                found = {**found, lost[0]: "tool_file"}
            public = self._public(text, found, beyond, path)
            problems = [("the test, or what it uses of its file,", {**dict.fromkeys(beyond, "outside"), **found})] \
                if found or beyond else []
            around, brought = self.around(path, text, chosen.words)
            problems += around
            if not problems and not self._shows(path, module, module.closure([test], exact=True)):
                entries.append({"name": name, "disposition": "migrate", "reason": NO_EVIDENCE, "names": [],
                                "capabilities": list(fallback)})
                continue
            # What the test tests, and where the test design looks for it: the capabilities whose public names it reads.
            capabilities = self.reduced({self.belongs(item) for item in public} - {None}) or list(fallback)
            if not problems:
                capabilities = self.declared(capabilities, used | brought)
                clean[name] = (test, chosen, tuple(capabilities))
                entries.append({"name": name, "disposition": "recovered", "capabilities": capabilities})
                continue
            own = bool(found or beyond)
            subject, held = problems[0]
            first = sorted(held)[0]
            # The names beyond the contract: not the file's own name, which is none of the project's.
            every = {item for _, group in problems for item in group}
            listed = sorted({item for _, group in problems for item, form in group.items() if form not in _NOT_NAMES})
            entries.append({
                "name": name,
                # It reads the project, and nothing it reads is in the contract.
                "disposition": "internal" if own and not public and self._reads(text, path) else "migrate",
                "reason": _sentence(subject[0].upper() + subject[1:], held[first], first, len(every) - 1) + ".",
                "names": listed[:MAX_NAMES], "capabilities": capabilities})
        written = self._written(path, module, clean, entries)
        kept = None
        if selected is None and len(module.tests) <= MAX_TESTS and len(written) == 1 and len(written[0]["tests"]) == sum(
                entry["disposition"] not in {"not_behavior", "deselected"} for entry in entries) and not self.whole(path):
            # Every test of the file is one, and nothing of the file is beyond the contract: it runs as it
            # stands (its tests without a statement run too; by the same command, which deselects what it
            # deselected), where the whole of it needs no more than each
            # of its tests declares. A file that needs more stays a written one: its check declares that, and
            # a check of the conversion's own making that declares more than its tests test has to leave
            # with the capability, like a recovered one. Nobody wrote it, so nobody could adapt it, and as a
            # check of the original it would be held as a mixed one and stop the job.
            # What each test declares is read here by what the test itself holds (_alone): an import that
            # nothing of the file names is written with every test, but a file that needs a capability
            # through such an import alone needs more than its tests show, and stays a written one.
            _, brought = self.around(path, self.texts[path], module.closure(module.tests, whole=True).words)
            needed = self.declared(written[0]["capabilities"], self.read(path)[1] | brought)
            unnamed = any(part.always for part in module.parts)
            if all((self._alone(path, module, clean[name][0], fallback) if unnamed else list(clean[name][2])) == needed
                   for name in written[0]["tests"]):
                kept, written = needed, []
                for entry in entries:
                    if entry["disposition"] == "recovered":
                        entry.update(disposition="kept", capabilities=kept)
                        entry.pop("group", None)
        return {"tests": entries, "written": written, "kept": kept}

    def _alone(self, path, module, test, fallback):
        """The capabilities a check of ``test`` alone would declare by what the test itself holds of
        its file: declared as ``file`` declares a recovered test, for its closure without the
        imports that are written whenever the file is (Module.closure, ``bare``). None for text
        that cannot be read."""
        chosen = module.closure([test], bare=True)
        text = module.render(chosen)[0]
        verdict = self.judge(text, path)
        if verdict is None:
            return None
        found, beyond, used = verdict[:3]
        tested = self.reduced({self.belongs(item) for item in self._public(text, found, beyond, path)} - {None}) \
            or list(fallback)
        return self.declared(tested, used | self.around(path, text, chosen.words)[1])

    def _own_name(self, text, path):
        """The lines of ``text`` on which a string names something of the test file ``path`` by the
        file's own module name (``test_options.Class1``): what such a string says holds in that
        file alone. A docstring is no such string, and neither is the file's path
        (``tests/test_options.py``, which a written file beside it finds as before) or a word
        that merely is the file's name (a file called tests.py and the directory ``tests/``)."""
        stem = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(PurePosixPath(path).stem) + r"\.(?!py(?![A-Za-z0-9_]))[A-Za-z_]")
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return []
        bare = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        return sorted({node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant)
                       and isinstance(node.value, str) and id(node) not in bare and stem.search(node.value)})

    def _references(self, text, path):
        """The project names that text of the file ``path`` reads, apart from importing them
        (references); none for text that does not parse."""
        try:
            return references(ast.parse(text), self.roots, self.aliases(path))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return set()

    def _reads(self, text, path):
        """Whether text of the file ``path`` reads a name of the project at all, apart from importing it."""
        return bool(self._references(text, path))

    def _public(self, text, found, beyond, path):
        """The project names text of the file ``path`` reads that are in the contract: not one it is
        coupled to or uses outside the contract, and nothing behind such a name."""
        barred = [*found, *beyond]
        return {name for name in self._references(text, path)
                if not any(name == item or name.startswith(item + ".") for item in barred)}

    def _tool_files(self, text, inputs=()):
        """The files of the repository that ``text`` names and no candidate could hold: files that
        other tools run or obey (rewrite.acted_on: a CI service's workflows, an editor's or an
        agent's settings). What an author writes at such a path is left out of every candidate
        (rewrite.integrate), and the original's file is there only where the manifest carries
        it or the test's check freezes it as an input (``inputs``). A name is a string of the
        text, strings joined by ``/`` (``ROOT / ".github" / "workflows" / "publish.yaml"``, with
        the strings of a call they are joined to before them: ``Path(".github") / "workflows" /
        "publish.yaml"``) or the strings given to one call (``os.path.join(root, ".github", "publish.yaml")``,
        ``ROOT.joinpath(".github", "workflows", "publish.yaml")``), read as a path from the
        repository's top, and counts where the repository has a file of that name: however
        the test gets to the repository (the place of its file, the working directory, a
        fixture). Two things are no name of the repository's file. What the test joins to a
        temporary directory (``tmp_path / ".pre-commit-config.yaml"``, a call on such a
        directory or with one as its first argument, a formatted string with one; _TEMPORARY
        and the variables made from them): a file of its own making. And a string that the
        test only compares or asks something of (``name == ".pre-commit-config.yaml"``,
        ``".pre-commit-config.yaml".endswith(".yaml")``). Not seen: a directory of such
        files that a test lists (``(ROOT / ".github" / "workflows").glob("*.yml")``), and a
        file the test writes at a plain relative path after it changed into a temporary
        directory, which is taken for the repository's."""
        from .rewrite import acted_on

        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return []
        temporary = set(_TEMPORARY)

        def made(node):
            return node is not None and any(isinstance(item, ast.Name) and item.id in temporary for item in ast.walk(node))

        def strings(nodes):
            return [item for item in nodes if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        for _ in range(3):  # a variable made from one of them is one: target = tmp_path / "repo"
            temporary.update(node.targets[0].id for node in ast.walk(tree)
                             if isinstance(node, ast.Assign) and len(node.targets) == 1
                             and isinstance(node.targets[0], ast.Name) and made(node.value))
        named, own, asked = set(), set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                chain, first = [], node
                while isinstance(first, ast.BinOp) and isinstance(first.op, ast.Div):
                    chain.append(first.right)
                    first = first.left
                if made(first):
                    own.update(id(item) for item in strings(chain))
                else:
                    # Path(".github") / "workflows" / "publish.yaml": the strings the first part is called
                    # with stand before the rest.
                    parts, start = _joined(node)
                    named.add("/".join([*(item.value for item in strings(start.args if isinstance(start, ast.Call) else ())),
                                        *parts]))
            elif isinstance(node, ast.Call):
                given = strings(node.args)
                if made(node.args[0] if node.args else None) or made(getattr(node.func, "value", None)):
                    own.update(id(item) for item in given)
                else:
                    named.add("/".join(item.value for item in given))
            elif isinstance(node, ast.JoinedStr) and made(node):
                own.update(id(item) for item in strings(node.values))
            elif isinstance(node, ast.Attribute):
                asked.add(id(node.value))
            elif isinstance(node, ast.Compare):
                asked.update(id(item) for item in (node.left, *node.comparators))
        named.update(node.value for node in strings(ast.walk(tree)) if id(node) not in own and id(node) not in asked)
        held, found = self.carried | set(inputs), set()
        for name in named:
            parts = [part for part in name.replace("\\", "/").split("/") if part not in {"", "."}] \
                if len(name) <= MAX_PATH else []
            while parts and parts[0] == "..":
                parts = parts[1:]
            path = "/".join(parts)
            if path in self.every and path not in held and acted_on(path):
                found.add(path)
        return sorted(found)

    def _written(self, path, module, clean, entries):
        """The files the recovered tests of ``path`` are written into, one for each list of
        capabilities, largest first by that list's order. The tests of each are judged together;
        one that the whole is coupled through is held back (its entry of ``entries`` becomes a
        test that needs migration) and the rest judged again. Each file is declared with the
        list of its tests and with what its own text needs beside that (declared), which its
        tests' entries then list too: the file without its other tests holds what only they
        use, an import or a constant of another capability among it."""
        by_name = {entry["name"]: entry for entry in entries}
        groups = {}
        for name, (_, _, capabilities) in clean.items():
            groups.setdefault(capabilities, []).append(name)
        written = []
        for capabilities in sorted(groups):
            names, declared = groups[capabilities], list(capabilities)
            for attempt in range(MAX_ROUNDS + 1):
                if not names:
                    break
                # First the file as it stands without its other tests; where that is coupled (a helper
                # nobody of these tests uses), only what these tests need. Never the second for what the
                # first needs: a test needs more of its file than it names (a function that a decorator
                # registers, a fixture that stands in for another, a statement that sets something up).
                chosen = module.closure([clean[name][0] for name in names], whole=not attempt)
                text, origin = module.render(chosen)
                verdict = self.judge(text, path)
                held = {} if verdict is None else {**dict.fromkeys(verdict[1], "outside"), **verdict[0]}
                named = [] if verdict is None else self._own_name(text, path)
                if named:
                    held[PurePosixPath(path).stem] = "own_file"
                paths = {} if verdict is None else _own_path(text)
                held.update(dict.fromkeys(paths, "own_path"))
                around, brought = ([], set()) if verdict is None else self.around(path, text, chosen.words)
                if verdict is not None and not held and not around:
                    declared = self.declared(capabilities, verdict[2] | brought)
                    break
                if not attempt:
                    continue
                # The parts the names stand in, and the tests that brought them.
                lines = [*named, *(line for found in paths.values() for line in found),
                         *(line for name in (verdict[0] if verdict else ()) for line in verdict[3].get(name, ()))]
                marks = {origin[line - 1] for line in lines if 0 < line <= len(origin)} - {None}
                blamed = [name for name in names
                          if any(clean[name][1].holds(*mark) for mark in marks)] if marks and not (
                              verdict[1] or around) else list(names)
                first = sorted(held)[0] if held else sorted(around[0][1])[0] if around else None
                for name in blamed:
                    by_name[name].update(
                        disposition="migrate",
                        names=sorted(item for item, form in held.items() if form not in _NOT_NAMES)[:MAX_NAMES],
                        reason=("Written together with the other recovered tests of its file, the tests "
                                + (_FORMS[(held or around[0][1])[first]].format(name=first) if first else
                                   "could not be read") + ".")[:MAX_REASON])
                names = [name for name in names if name not in blamed]
            else:
                for name in names:  # judged MAX_ROUNDS times and still coupled: none of them is written
                    by_name[name].update(disposition="migrate", names=[],
                                         reason="Its file's recovered tests stayed coupled when written together.")
                names = []
            if names:
                for name in names:
                    by_name[name].update(group=len(written), capabilities=declared)
                written.append({"capabilities": declared, "tests": names, "text": text})
        return written


def places(tracked):
    """The files ``tracked`` and every directory above one of them: what a command's argument may
    name in the repository (command)."""
    return frozenset(item for name in tracked for item in (name, *(parent.as_posix() for parent in PurePosixPath(name).parents)))


def command(argv, source, target, known=frozenset()):
    """The pytest command ``argv`` given ``target`` to run and nothing else. Every argument stays
    where it stands, the value of an option too, whichever option it is (``--show-capture no``:
    no list of pytest's options and its plugins' is complete), but those that name what pytest
    runs: the first that names ``source``, a test of it (``source::test``) or a directory above it
    gives way to ``target``, and every other one of these, and one that names another file or
    directory of the repository (``known``: places), is left out. ``source`` is renamed where an
    option's value selects tests of it (``--deselect file::test``). A selection by expression
    (``-k``, ``-m``) stays: the written file holds the original's test functions with their marks,
    and its name holds the original's, so that of its tests the command selects those it selected
    of the original's. None for a command whose program is not pytest."""
    from .verification import PYTEST_VALUE_OPTIONS, pytest_program

    program = pytest_program(argv)
    if program is None:
        return None
    kept, value, placed = [], False, False
    for argument in argv[program + 1:]:
        if value or argument.startswith("-"):
            kept.append(argument.replace(source + "::", target + "::"))
            value = not value and argument in PYTEST_VALUE_OPTIONS
            continue
        file = argument.split("::", 1)[0].rstrip("/")
        if file in {"", "."} or file == source or source.startswith(file + "/"):
            kept += [] if placed else [target]
            placed = True
        elif file not in known:
            kept.append(argument)  # no file pytest is given to run: the value of an option it alone knows
    return [*argv[:program + 1], *kept, *([] if placed else [target])]


def selectors(argv, path):
    """What a pytest command selects of the file ``path``: None for the whole file (the command
    names it, or a directory above it), else the selections after ``::`` among its targets, each a
    list (``["TestA", "test_x"]``)."""
    from .verification import pytest_program, pytest_targets

    program = pytest_program(argv)
    if program is None:
        return None
    found = []
    for target in pytest_targets(argv, program):
        file, _, rest = target.partition("::")
        if file.rstrip("/") == path and rest:
            found.append(re.sub(r"\[.*", "", rest).split("::"))
        elif file.rstrip("/") == path or path.startswith(file.rstrip("/") + "/") or file in {".", ""}:
            return None
    return found or None


# Selection by expression: what a check's -k and -m select of the tests of its files, read without
# running pytest, by pytest's own grammar and matching (_pytest/mark), and what the node ids it
# gives to --deselect leave of them (_pytest/main: a test whose node id starts with one is left
# out). A test that the check's own selection deselects never ran in it: it is recorded as
# ``deselected`` and is not written. What cannot be read (a mark made by a call, a parametrization
# of values that are no literals, a hook of a conftest.py that changes what is collected) leaves the
# check whole rather than being guessed.
_FLAGS = frozenset("hlqsvxV")    # pytest's short options that take no value
_VALUED = frozenset("ckmnoprW")  # and those that take one (-n: pytest-xdist's)
# Hooks by which a conftest.py or a test module changes what pytest collects, how it parametrizes
# and names a test, or which marks it has: with one in reach, no selection is read statically.
_COLLECTION_HOOKS = frozenset({"pytest_collection_modifyitems", "pytest_itemcollected", "pytest_generate_tests",
                               "pytest_make_parametrize_id", "pytest_pycollect_makeitem", "pytest_pycollect_makemodule",
                               "pytest_collect_file", "pytest_collect_directory", "pytest_collection",
                               "pytest_ignore_collect"})
_ROOT_FILES = frozenset({"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "pyproject.toml", "tox.ini",
                         "setup.cfg", "setup.py"})  # where pytest may find its rootdir
_ROOT_OPTIONS = ("--rootdir", "-c", "--config-file", "--inifile")
_PYTEST_MODULES = frozenset({"pytest", "_pytest"})  # the packages whose names may make a mark
# Marks that an installed plugin puts on a test while pytest collects it, by what the test is and not
# by anything its file writes: ``hypothesis`` on every test that ``@given`` wraps (Hypothesis's
# plugin; the decorator itself sets no mark), ``asyncio`` on every coroutine test (pytest-asyncio in
# its auto mode). Which plugins a check's environment holds is not known here, and a decorator that
# is no mark may be ``@given`` under any name: whether an expression that names such a mark selects
# a test that may get it is not read. {the mark: the tests that may get it}; only marks seen to be
# put this way stand here.
_PLUGIN_MARKS = {"hypothesis": "wrapped", "asyncio": "coroutine"}
_TOKEN = re.compile(r"(:?\w|:|\+|-|\.|\[|\]|\\|/)+")  # an identifier of a -k or -m expression, as pytest reads it


def expressions(argv, addopts=()):
    """``{"-k": text, "-m": text}``: the expressions the pytest command ``argv`` selects its tests by,
    the last of each as pytest takes it, ``addopts`` (what the configuration's addopts and
    PYTEST_ADDOPTS put before the command's own arguments: options) read first. One that selects
    every test is left out: none, or a -k of blanks. None where the arguments cannot be read for
    them: a group of short options holding k or m after a letter pytest does not have (a plugin's
    may take a value), a value joined by ``=`` after another letter, -k or -m without a value.
    Empty for a command that does not run pytest."""
    from .verification import PYTEST_VALUE_OPTIONS, pytest_program

    program = pytest_program(argv)
    if program is None:
        return {}
    found, waiting, skipping = {}, None, False
    for argument in [*addopts, *argv[program + 1:]]:
        if waiting is not None:
            found[waiting], waiting = argument, None
        elif skipping:
            skipping = False
        elif argument == "--":
            break
        elif argument.startswith("--"):
            skipping = argument in PYTEST_VALUE_OPTIONS
        elif argument.startswith("-") and len(argument) > 1:
            for position, letter in enumerate(argument[1:], 1):
                if letter in _FLAGS:
                    continue
                if letter not in _VALUED:  # a plugin's option: what follows may be its value, or more options
                    if {"k", "m"} & set(argument[position:]):
                        return None
                    break
                rest, joined = argument[position + 1:], False
                if rest.startswith("="):
                    if position > 1:
                        return None
                    rest, joined = rest[1:], True
                if letter in "km":
                    if rest or joined:
                        found["-" + letter] = rest
                    else:
                        waiting = "-" + letter
                else:
                    skipping = not rest and not joined
                break
    if waiting is not None:
        return None
    return {option: text for option, text in found.items() if (text.lstrip() if option == "-k" else text)}


def deselections(argv, addopts=()):
    """The node ids the pytest command ``argv`` deselects (``--deselect ID``, ``--deselect=ID``), every
    one of them as pytest takes them, those of ``addopts`` first (what the configuration's addopts
    and PYTEST_ADDOPTS put before the command's own arguments). pytest runs no test whose node id
    starts with one of them, so one may name a case, a test, a class, a file or a directory. Empty
    for a command that does not run pytest."""
    from .verification import PYTEST_VALUE_OPTIONS, pytest_program

    program = pytest_program(argv)
    if program is None:
        return []
    found, option = [], None
    for argument in [*addopts, *argv[program + 1:]]:
        if option is not None:
            found += [argument] if option == "--deselect" else []
            option = None
        elif argument == "--":
            break
        elif argument.startswith("--deselect="):
            found.append(argument.split("=", 1)[1])
        elif argument in PYTEST_VALUE_OPTIONS:
            option = argument
    return found


def addopts(settings, check):
    """The arguments pytest puts before a check's own: the configuration's ``addopts``
    (``settings``: repository.pytest_settings), then PYTEST_ADDOPTS of the check's environment.
    None where they cannot be split as pytest splits them."""
    import shlex

    value = (settings or {}).get("addopts")
    environment = check.get("env") if isinstance(check.get("env"), dict) else {}
    try:
        found = (shlex.split(value) if isinstance(value, str) else
                 [item for item in value if isinstance(item, str)] if isinstance(value, list) else [])
        extra = environment.get("PYTEST_ADDOPTS")
        return found + (shlex.split(extra) if isinstance(extra, str) else [])
    except ValueError:
        return None


def _tokens(text):
    """The tokens of a -k or -m expression, as pytest's scanner reads them: (kind, text)."""
    position = 0
    while position < len(text):
        char = text[position]
        if char in " \t":
            position += 1
        elif char in "(),=":
            yield char, char
            position += 1
        elif char in "'\"":
            end = text.find(char, position + 1)
            if end == -1 or "\\" in text:
                raise ValueError("an unclosed string, or a backslash")
            yield "string", text[position + 1:end]
            position = end + 1
        else:
            found = _TOKEN.match(text, position)
            if found is None:
                raise ValueError("an unexpected character")
            word = found.group(0)
            yield (word if word in {"or", "and", "not"} else "ident"), word
            position = found.end()
    yield "end", ""


def parse_expression(text):
    """A -k or -m expression as a tree, by pytest's grammar: ``("or", [...])``, ``("and", [...])``,
    ``("not", tree)``, ``("name", identifier, keyword arguments or None)``, ``("empty",)`` for an
    expression of nothing, which selects no test. ValueError where pytest refuses it."""
    import keyword

    tokens, position = list(_tokens(text)), 0

    def take(kind):
        nonlocal position
        if tokens[position][0] != kind:
            raise ValueError("expected " + kind)
        position += 1
        return tokens[position - 1][1]

    def expression(kind="or"):
        items = [expression("and") if kind == "or" else negation()]
        while tokens[position][0] == kind:
            take(kind)
            items.append(expression("and") if kind == "or" else negation())
        return items[0] if len(items) == 1 else (kind, items)

    def negation():
        if tokens[position][0] == "not":
            take("not")
            return "not", negation()
        if tokens[position][0] == "(":
            take("(")
            found = expression()
            take(")")
            return found
        name, given = take("ident"), None
        if tokens[position][0] == "(":
            take("(")
            given = dict([argument()])
            while tokens[position][0] == ",":
                take(",")
                given.update([argument()])
            take(")")
        return "name", name, given

    def argument():
        key = take("ident")
        if not key.isidentifier() or keyword.iskeyword(key):
            raise ValueError("not a keyword argument")
        take("=")
        if tokens[position][0] == "string":
            return key, take("string")
        word = take("ident")
        if word.isdigit() or word.startswith("-") and word[1:].isdigit():
            return key, int(word)
        if word not in {"True", "False", "None"}:
            raise ValueError("not a value")
        return key, {"True": True, "False": False, "None": None}[word]

    if tokens[0][0] == "end":
        return ("empty",)
    found = expression()
    take("end")
    return found


def _evaluate(tree, match):
    """True, False, or None where it cannot be known: ``tree`` (parse_expression) with each name
    judged by ``match(name, keyword arguments)``, which may say None."""
    if tree[0] == "empty":
        return False
    if tree[0] == "name":
        return match(tree[1], tree[2])
    if tree[0] == "not":
        value = _evaluate(tree[1], match)
        return None if value is None else not value
    return (_all if tree[0] == "and" else _any)([_evaluate(item, match) for item in tree[1]])


def _all(values):
    return False if any(value is False for value in values) else True if all(value is True for value in values) else None


def _any(values):
    return True if any(value is True for value in values) else False if all(value is False for value in values) else None


def _pytests_mark(node, packages):
    """Whether an expression is pytest's ``mark`` written out: ``pytest.mark``, of a name the module's
    top binds to the package (``packages``, _Scope). The ``mark`` of anything else is not (a module of
    the repository may have one of its own)."""
    return (isinstance(node, ast.Attribute) and node.attr == "mark" and isinstance(node.value, ast.Name)
            and node.value.id in packages)


def _mark(node, aliases, sources=frozenset(), packages=frozenset()):
    """The mark an expression is, written as one (``pytest.mark.NAME`` of a name the module's top
    binds to the package: ``packages``; or ``tag.NAME`` of a name it binds to pytest's ``mark``:
    ``sources``, _Scope; called or not; or a name the
    module's top binds to one: ``aliases``): ``(name, keyword arguments, the call)``, the arguments
    None where they are not all literal; None for any other expression."""
    call = node if isinstance(node, ast.Call) else None
    target = node.func if call is not None else node
    if isinstance(target, ast.Attribute) and (_pytests_mark(target.value, packages)
                                               or isinstance(target.value, ast.Name) and target.value.id in sources):
        if call is None:
            return target.attr, {}, None
        try:
            given = {item.arg: ast.literal_eval(item.value) for item in call.keywords} \
                if all(item.arg for item in call.keywords) else None
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            given = None
        return target.attr, given, call
    return aliases.get(target.id) if call is None and isinstance(target, ast.Name) else None


def _mentions_mark(node, sources=frozenset()):
    """Whether an expression names ``mark`` anywhere (``getattr(pytest.mark, name)``), or a name that
    pytest's ``mark`` is bound to (``sources``)."""
    return any(isinstance(item, ast.Attribute) and item.attr == "mark"
               or isinstance(item, ast.Name) and (item.id == "mark" or item.id in sources) for item in ast.walk(node))


def _mark_source(node, packages):
    """The names a statement of a file's top binds to pytest's ``mark``: ``from pytest import mark``,
    ``from pytest import mark as tag``, ``tag = pytest.mark`` (_pytests_mark: no other ``mark``)."""
    if isinstance(node, ast.ImportFrom):
        return [] if node.level or node.module != "pytest" else [
            alias.asname or alias.name for alias in node.names if alias.name == "mark"]
    single = isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    return [node.targets[0].id] if single and _pytests_mark(node.value, packages) else []


class _Scope:
    """What the top of a test file binds that its decorators and marks may name: ``packages``, names
    bound once to pytest itself (``import pytest``, ``import pytest as pt``: ``pt.mark`` is then
    pytest's ``mark``, and the ``mark`` of no other name is); ``sources``, names
    bound once to pytest's ``mark`` (_mark_source: ``tag.slow`` is then the mark ``slow``, and
    ``mark.slow`` is one only where ``mark`` is such a name); ``aliases``, names bound once to a mark
    (``slow = pytest.mark.slow``); ``local``, names whose value may make a mark that cannot be read
    here (a function of the file, a name bound otherwise or more than once, a name imported from a
    module of the repository: ``modules``, the names its files and directories give; whatever else
    is imported from pytest: ``from _pytest.mark import MARK_GEN``); ``foreign``, names the file's
    top imports from anywhere else and binds no other way: only a decorator of such a name, or of a
    builtin, is one of another library, which sets no mark; ``starred``, whether a star
    import from a module of the repository may bind any name. A class body is a scope of its own
    (inside). What a name means is read only where it can mean one thing: bound once, by a
    statement of the scope's own top (_rebound counts every way a statement binds or unbinds a
    name), and declared ``global`` nowhere in the file (a function or a class body may then bind
    the file's name again).

    The call of a mark that a name is bound to (``cases = pytest.mark.parametrize(...)``) was
    evaluated where the name was bound, and the names inside it meant what they meant there, not
    what they mean where the name is used: ``home`` gives the scope to read such a call in."""

    def __init__(self, tree, modules):
        counts = {}
        for node in tree.body:
            for name in _rebound(node):
                counts[name] = counts.get(name, 0) + 1
        shared = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
        for name in shared:
            counts[name] = counts.get(name, 0) + 1
        self.aliases, self.local, self.foreign, self.starred = {}, set(shared), set(), False
        # {id of the call an alias is bound to: the scope it was evaluated in, or (class body, line) for
        # inside}; and what inside has read of each class body. Shared with the scopes of the class bodies.
        self.top, self.homes, self.bodies, self.insides = self, {}, {}, {}
        # First, since a file's top may name them in any order. One that is bound again is none: which
        # of its values a decorator meets is not read.
        self.packages = frozenset(alias.asname or alias.name for node in tree.body if isinstance(node, ast.Import)
                                  for alias in node.names if alias.name == "pytest" and counts[alias.asname or alias.name] == 1)
        self.sources = frozenset(name for node in tree.body for name in _mark_source(node, self.packages)
                                 if counts[name] == 1)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                ours = isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] in modules)
                for alias in node.names:
                    # Whatever else pytest gives a name may make a mark (``from _pytest.mark import MARK_GEN``,
                    # ``import _pytest.mark as m``). ``import pytest`` binds the package, whose ``mark`` is
                    # read where it is named.
                    origin = (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
                    pytests = (not ours and origin.split(".")[0] in _PYTEST_MODULES
                               and not (isinstance(node, ast.Import) and alias.name == "pytest"))
                    if alias.name == "*":
                        self.starred |= bool(ours)
                    elif ours or pytests or isinstance(node, ast.Import) and alias.name.split(".")[0] in modules:
                        self.local.add((alias.asname or alias.name).split(".")[0])
                    else:
                        self.foreign.add((alias.asname or alias.name).split(".")[0])
                continue
            single = isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            mark = _mark(node.value, {}, self.sources, self.packages) if single and counts[node.targets[0].id] == 1 else None
            if mark is not None:
                self.aliases[node.targets[0].id] = mark
                self.homes.update({id(mark[2]): self} if mark[2] is not None else {})
            else:
                self.local |= _rebound(node)
        self.local -= set(self.aliases) | self.sources
        self.foreign -= self.local

    def inside(self, body, line):
        """The scope that a decorator or a ``pytestmark`` at ``line`` of the class body ``body`` stands
        in. A name the body binds hides the file's: one it binds once, above that line, to pytest's
        ``mark`` (``tag = pytest.mark``) or to a mark (``billing = pytest.mark.billing``) is read as
        the file's own would be, and any other name of the body may be anything (``local``): one it
        binds below that line (until then Python meets the file's), more than once, another way (an
        assignment expression, an import, a loop), or unbinds again (``del``). Asked of the file's
        scope."""
        if id(body) not in self.bodies:
            counts = {}
            for node in body:
                for name in _rebound(node):
                    counts[name] = counts.get(name, 0) + 1
            plain = [node for node in body if isinstance(node, ast.Assign) and len(node.targets) == 1
                     and isinstance(node.targets[0], ast.Name) and counts[node.targets[0].id] == 1]
            self.bodies[id(body)] = body, counts, sorted(plain, key=lambda node: node.lineno)
        _, counts, plain = self.bodies[id(body)]
        if not counts:
            return self
        above = [node for node in plain if node.lineno < line]
        key = id(body), len(above)  # the scope is the same wherever the same assignments stand above
        if key not in self.insides:
            self.insides[key] = self._inside(body, set(counts), above)
        return self.insides[key]

    def _inside(self, body, hidden, above):
        inner = copy.copy(self)
        inner.packages, inner.foreign = self.packages - hidden, self.foreign - hidden
        bound = {node.targets[0].id: node.lineno for node in above if _pytests_mark(node.value, inner.packages)}
        inner.sources = (self.sources - hidden) | set(bound)
        inner.aliases = {name: mark for name, mark in self.aliases.items() if name not in hidden}
        for node in above:
            # What the value names is what stands above it: the file's names the body leaves alone, and the
            # body's own names of pytest's ``mark`` that are bound by then.
            mark = _mark(node.value, {}, (self.sources - hidden) | {name for name, at in bound.items() if at < node.lineno},
                         inner.packages)
            if mark is not None:
                inner.aliases[node.targets[0].id] = mark
                # Its call is read in the body as it stood at the alias's own line.
                self.homes.update({id(mark[2]): (body, node.lineno)} if mark[2] is not None else {})
        inner.local = (self.local | hidden) - set(inner.aliases) - inner.sources
        return inner

    def home(self, call):
        """The scope to read the names inside ``call`` in, the call of a mark this scope has read: for
        one written where it is used, this scope; for one a name is bound to, the scope that name was
        bound in, as it stood there (the file's top, or the class body down to the alias's line)."""
        where = self.homes.get(id(call), self)
        return self.top.inside(*where) if isinstance(where, tuple) else where

    def mark(self, node):
        """The mark an expression is where this scope reads it as one (_mark), else None."""
        return _mark(node, self.aliases, self.sources, self.packages)

    def marks(self, items):
        """The marks of ``items`` (a pytestmark's or a pytest.param's ``marks``: a mark, or a list or
        tuple of them), or None where one of them is no mark written as such."""
        found = [self.mark(item) for item in (items.elts if isinstance(items, (ast.List, ast.Tuple)) else [items])]
        return None if any(mark is None for mark in found) else found

    def decorator(self, node):
        """(the mark a decorator is or None, whether marks it may put cannot be read): those of a name
        of the file, of the repository or of pytest's own, of a mark called again, of anything that
        names ``mark`` (the ``mark`` of a module of the repository: ``helpers.mark.slow``), and of a
        name nothing here is seen to bind (a class body's, a star import's). Only a builtin, and a
        name the file's top imports from another library, is known to set no mark."""
        mark = self.mark(node)
        if mark is not None:
            return mark, False
        base = node.func if isinstance(node, ast.Call) else node
        while isinstance(base, ast.Attribute):
            base = base.value
        root = base.id if isinstance(base, ast.Name) else None
        return None, (root is None or root in self.local or root in self.aliases or _mentions_mark(node, self.sources)
                      or not (hasattr(builtins, root) or root in self.foreign and not self.starred))


def _pytestmark(body, scope):
    """(marks, whether more cannot be read) of the ``pytestmark`` a module's or class's body binds:
    a mark or a list or tuple of them, written as such and bound once by a plain assignment."""
    plain = [node for node in body if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "pytestmark"]
    other = [node for node in body if not any(node is item for item in plain) and "pytestmark" in _rebound(node)]
    if other or len(plain) > 1:
        return [], True
    found = scope.marks(plain[0].value) if plain else []
    return (found, False) if found is not None else ([], True)


def _value_id(node, name, index):
    """The id pytest gives one parameter value of a parametrization (_pytest.python.IdMaker), or
    None where it cannot be known here: a literal string or bytes of printable ASCII, a number,
    a boolean or None as written; a literal container by the parameter's name and the case's
    place; anything else (a call, a name) by what it is when it runs."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii") if value.isascii() else ""
    if isinstance(value, str):
        return value if value and value.isascii() and value.isprintable() and "\\" not in value else None
    if value is None or isinstance(value, (bool, int, float, complex)):
        return str(value)
    return name + str(index) if isinstance(value, (list, tuple, dict, set)) else None


def _parametrized(call, scope):
    """[(id, marks)] of the cases one parametrize mark makes, or None where they cannot be read: the
    names and the values are literals or ``pytest.param`` of them, the ids literal, every id known,
    not empty and none twice (pytest would add a number to make it unique)."""
    if any(item.arg is None for item in call.keywords):
        return None
    given = {item.arg: item.value for item in call.keywords}
    names_node = call.args[0] if call.args else given.get("argnames")
    values_node = call.args[1] if len(call.args) > 1 else given.get("argvalues")
    ids_node = call.args[3] if len(call.args) > 3 else given.get("ids")
    try:
        names = ast.literal_eval(names_node) if names_node is not None else None
        ids = ast.literal_eval(ids_node) if ids_node is not None else None
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if isinstance(names, str):
        names = [name.strip() for name in names.split(",") if name.strip()]
    if (not isinstance(names, (list, tuple)) or not names or any(not isinstance(name, str) for name in names)
            or not isinstance(values_node, (ast.List, ast.Tuple)) or not values_node.elts
            or ids is not None and (not isinstance(ids, (list, tuple)) or len(ids) != len(values_node.elts)
                                    or any(item is not None and not isinstance(item, str) for item in ids))):
        return None
    cases = []
    for index, item in enumerate(values_node.elts):
        marks, own = [], None
        if isinstance(item, ast.Call) and _last(item) == "param":  # pytest.param(*values, marks=..., id=...)
            values = item.args
            for keyword in item.keywords:
                if keyword.arg == "marks":
                    marks = scope.marks(keyword.value)
                elif keyword.arg == "id" and isinstance(keyword.value, ast.Constant) and (
                        keyword.value.value is None or isinstance(keyword.value.value, str)):
                    own = keyword.value.value
                else:
                    return None
            if marks is None:
                return None
        else:
            values = [item] if len(names) == 1 else item.elts if isinstance(item, (ast.Tuple, ast.List)) else None
        if values is None or len(values) != len(names) or any(isinstance(value, ast.Starred) for value in values):
            return None
        if own is not None or ids is not None and ids[index] is not None:
            case = own if own is not None else ids[index]
            case = case if case and case.isascii() and case.isprintable() and "\\" not in case else None
        else:
            parts = [_value_id(value, name, index) for value, name in zip(values, names)]
            case = None if None in parts else "-".join(parts)
        if case is None:
            return None
        cases.append((case, marks))
    return cases if len({case for case, _ in cases}) == len(cases) else None


class _Context:
    """What the selections of a conversion's checks are read with: the test-side sources ``texts``
    (their conftest.py files above a test file among them), the repository's files ``tracked``,
    the pytest configuration's ``settings`` (repository.pytest_settings) and how it names tests
    (``naming``)."""

    def __init__(self, texts, tracked, settings, naming):
        self.texts, self.tracked, self.settings, self.naming = texts, set(tracked), settings, naming
        # The names a module of the repository may be imported by: each part of a file's path.
        self.modules = {part[:-3] if part.endswith(".py") else part for name in self.tracked
                        for part in PurePosixPath(name).parts}
        self.trees = {}

    def tree(self, name):
        """The parsed text of the test-side file ``name``; None where it cannot be read."""
        if name not in self.trees:
            try:
                self.trees[name] = ast.parse(self.texts[name])
            except (KeyError, SyntaxError, ValueError, RecursionError, MemoryError):
                self.trees[name] = None
        return self.trees[name]

    def conftests(self, path):
        """The conftest.py files above the test file ``path``, nearest last: [(name, tree or None)]."""
        found = []
        for parent in reversed(PurePosixPath(path).parents):
            name = (parent / "conftest.py").as_posix().removeprefix("./")
            if name in self.tracked:
                found.append((name, self.tree(name)))
        return found

    def rooted(self, path, arguments):
        """Whether pytest's rootdir is the repository's root for a command with ``arguments`` (the
        configuration's addopts and the command's own) that runs ``path``: the root holds a file
        pytest takes for its rootdir, no directory between it and ``path`` holds one, and the
        command names no rootdir or configuration file of its own. Where it is, every directory of
        the path is a name of the test (-k); else any of them may be."""
        if any(argument.split("=", 1)[0] in _ROOT_OPTIONS or argument.startswith("-c") for argument in arguments):
            return False
        between = [(parent / name).as_posix() for parent in PurePosixPath(path).parents if parent.as_posix() != "."
                   for name in _ROOT_FILES]
        return ((self.settings is not None or "setup.py" in self.tracked or "pyproject.toml" in self.tracked)
                and not any(name in self.tracked for name in between))

    def pinned(self, path, arguments):
        """Whether pytest's rootdir is the repository's root for such a command whatever lies above the
        repository: rooted, and by a pytest configuration at the root (``settings``). Where the root
        holds only a setup.py or a pyproject.toml without a pytest table, pytest looks for a
        configuration in the directories above it first, and those are the ones above the tree a
        check runs in, which no conversion sees. A node id starts at the rootdir, so node ids are
        read only where this holds."""
        return self.settings is not None and self.rooted(path, arguments)


def _module_match(word, path):
    """Whether the -k word ``word`` (lowercase) is in the name of the test file ``path`` as pytest
    matches it, there and in the file a recovered test of it is written into (path_for), which
    has another name: True or False where both say the same, None where they may not."""
    original, stem = PurePosixPath(path).name.lower(), PurePosixPath(path).stem.lower()
    if word in stem:
        return True
    there, prefix = word in original, PREFIX.lower() + stem
    if any(char.isdigit() for char in word):  # the number of a written file is not known yet
        return False if not there and set(word) - set(prefix + "_0123456789of.py") else None
    # A word without a digit lies in one stretch between the numbers: prefix_1.py, prefix_1_of_2.py.
    alike = {word in prefix + ".py", word in prefix + "_" or word in "_of_" or word in ".py"}
    return there if alike == {there} else None


def _unrenamed(path, deselected, fixed):
    """The node ids of ``fixed`` that name a part of the test file ``path`` (a class, a test, a case
    of one) which none of the command's own node ids removes as well. ``fixed`` are those of
    ``deselected`` that the command does not hold itself: the configuration's addopts and
    PYTEST_ADDOPTS give them. The command of a file written from ``path`` holds the command's own
    node ids under the file's new name (command); these still name the original file there, so
    the written file's check runs whatever the written file holds of that part: the case that was
    left out, or the whole test where a test that is written brings its definition along (a base
    class whose test a written class inherits, a test another one calls)."""
    renamed = tuple(prefix for prefix in deselected if prefix not in fixed)
    return sorted(prefix for prefix in set(fixed) if prefix.startswith(path + "::") and not prefix.startswith(renamed))


def _selected(trees, path, module, context, arguments, deselected=(), fixed=()):
    """{test name: True, False or None}: whether the expressions ``trees`` ({"-k": tree, "-m": tree},
    parse_expression) select a case of each test of ``path`` (Module ``module``) that the node ids
    ``deselected`` (deselections) leave, as pytest matches
    -k against the names of a test (the directories of its path where pytest's rootdir is the
    root, its file's, its class's and its own with its case's id, and its marks') and -m against
    its marks (its decorators', its class's and the classes' it is made of, its module's and its
    case's). None where that cannot be read here: a word that only ``pytestmark`` holds, the
    attribute a function's own marks are kept in, which pytest matched before 9.2 and does not
    since (which pytest runs the project's checks is not known here);
    a mark or a parametrization not written as literals, a decorator that is no mark (it may set
    names or marks on the test), a mark that an installed plugin may put on the test as it is
    collected (_PLUGIN_MARKS), a parametrized fixture in reach, a hook of the file or a
    conftest.py above it that changes what pytest collects, ``pytest_plugins``; and a test the
    original's name selects where a file written from it, whose name is another, may not be
    selected alike (_module_match). A node id deselects every case whose own node id starts with
    it, and that starts at pytest's rootdir: so none is read where the rootdir may not be the
    repository's root (_Context.pinned), nor one that names a case of a test whose cases' ids are not known, nor one
    that may name a file written from this one without naming this one (the written file's
    command keeps it). ``fixed`` are those of ``deselected`` that the command itself does not hold
    (the configuration's addopts and PYTEST_ADDOPTS give them): a written file's command holds the
    command's own node ids under the file's new name (command), and these still name the original
    file there. So where one of them names a part of this file that the command's own do not
    remove as well (_unrenamed), no test that the selection leaves is read: a file written from
    this one may hold that part again, and its check would run what the original left out. Where
    the selection leaves no test of the file, nothing of it is written, and the verdicts stand.
    ``arguments``: what the command and the configuration's addopts give pytest (a rootdir of
    their own)."""
    from .repository import class_lineages, pytest_tests

    tree = module.tree
    scope = _Scope(tree, context.modules)
    lineages, places = class_lineages(tree), {id(node): index for index, node in enumerate(tree.body)}
    conftests = context.conftests(path)
    hooked = any(item is None for _, item in conftests) or any(
        _rebound(node) & (_COLLECTION_HOOKS | {"pytest_plugins"})
        for body in [tree.body, *(item.body for _, item in conftests if item is not None)] for node in body)
    module_marks, opened = _pytestmark(tree.body, scope)
    dirs = [part.lower() for part in PurePosixPath(path).parts[:-1]]
    rooted, pinned = context.rooted(path, arguments), context.pinned(path, arguments)
    fixtures = [node for body in [tree.body, *(item.body for _, item in conftests if item is not None)]
                for node in body if isinstance(node, _FUNCTIONS) and _fixture(node)[0]]
    deselected, fixed = tuple(deselected), tuple(fixed)
    beside = (PurePosixPath(path).parent / (PREFIX + PurePosixPath(path).stem)).as_posix()  # how a written file's path begins
    classes = {}

    def given_by(node):
        """What the class ``node`` gives every test made of it: (the marks of its ``pytestmark``, read in
        its body, and of its decorators, read at the file's top; for those that are calls, the scope
        their names are read in; whether more cannot be read). Read once for a class."""
        if id(node) not in classes:
            body = scope.inside(node.body, min([item.lineno for item in node.body if "pytestmark" in _rebound(item)],
                                               default=0))
            given, unknown = _pytestmark(node.body, body)
            homes = {id(mark[2]): body.home(mark[2]) for mark in given if mark[2] is not None}
            unknown |= any(isinstance(item, _FUNCTIONS) and item.name in _COLLECTION_HOOKS for item in node.body)
            for decorator in reversed(node.decorator_list):
                mark, unread = scope.decorator(decorator)
                given += [mark] if mark is not None else []
                unknown |= unread or mark is None
            classes[id(node)] = given, homes, unknown
        return classes[id(node)]
    found = {}
    for name, function, owner in pytest_tests(tree, context.naming):
        lineage = [tree.body[place] for place in lineages[places[id(owner)]]] if owner is not None else []
        marks, unread, names_open, wrapped = [], hooked or opened, hooked, False
        # A method's decorators stand in the body of the class that defines it, whose names hide the file's.
        home = next((node for node in lineage if any(item is function for item in node.body)), None)
        within = scope if home is None else scope.inside(home.body, min(
            [function.lineno, *(decorator.lineno for decorator in function.decorator_list)]))
        # For a mark that is a call, the scope its names are read in (a parametrization's marks=): where the
        # call was evaluated, which for a name bound to it is where that name was bound (_Scope.home).
        scopes = {}
        for decorator in reversed(function.decorator_list):  # bottom up, as pytest stores them
            mark, unknown = within.decorator(decorator)
            marks += [mark] if mark is not None else []
            scopes.update({id(mark[2]): within.home(mark[2])} if mark is not None and mark[2] is not None else {})
            unread |= unknown
            names_open |= mark is None  # a decorator may set any name on the function
            wrapped |= mark is None
        # The marks a plugin may put on this test as it is collected, which no reading of its file finds.
        plugged = {word for word, kind in _PLUGIN_MARKS.items()
                   if (wrapped if kind == "wrapped" else isinstance(function, ast.AsyncFunctionDef))}
        named = ["pytestmark"] if marks else []
        for node in reversed(lineage):  # the classes it is made of, from the base (pytest reads the MRO)
            given, homes, unknown = given_by(node)
            marks += given
            scopes.update(homes)
            unread |= unknown
            for base in node.bases:
                if not (isinstance(base, ast.Name) and any(base.id == item.name for item in lineage)):
                    unread |= scope.decorator(base)[1]  # a base of the repository may carry marks of its own
        marks += module_marks
        # The fixtures the test may take: by its parameters, usefixtures and autouse, and theirs.
        wanted = set(_parameters(function))
        for mark_name, given, call in marks:
            if mark_name == "usefixtures":
                values = [item.value for item in (call.args if call is not None else [])
                          if isinstance(item, ast.Constant) and isinstance(item.value, str)]
                unread |= call is None or len(values) != len(call.args)
                wanted.update(values)
        within = fixtures + [item for node in lineage for item in node.body if isinstance(item, _FUNCTIONS) and _fixture(item)[0]]
        wanted |= {fixture for node in within for fixture in _fixture(node)[0] if _fixture(node)[1]}
        parametrized, grew = False, True
        while grew:
            grew = False
            for node in within:
                if set(_fixture(node)[0]) & wanted:
                    parametrized |= any(isinstance(decorator, ast.Call) and any(item.arg == "params" for item in decorator.keywords)
                                        for decorator in node.decorator_list)
                    more = set(_parameters(node)) - wanted
                    grew |= bool(more)
                    wanted |= more
        cases = [("", [])]
        for mark_name, given, call in marks:
            if mark_name == "parametrize":
                made = _parametrized(call, scopes.get(id(call), scope)) if call is not None else None
                cases = None if made is None or cases is None else [
                    (first + "-" + second if first else second, [*before, *after])
                    for first, before in cases for second, after in made]
        if parametrized or unread:  # a parametrization or a mark not seen here may give it cases of its own
            cases = None
        certain = [*(dirs if rooted else []), *([owner.name.lower()] if owner is not None else [])]
        dubious = [] if rooted else dirs
        nodeid = path + "::" + name  # its node id, and how each of its cases' begins, where the rootdir is the root

        def judged(case_name, case_marks, open_names, open_marks, written):
            """Whether the case is selected: in the original file, or (``written``) both there and in
            a file written from it, whose name is another (_module_match)."""
            every = [*marks, *case_marks]
            names = [*certain, case_name.lower(), *(mark[0].lower() for mark in every)]

            def keyword(word, given):
                if given is not None:
                    return None  # pytest refuses keyword arguments in -k when it reaches them
                word = word.lower()
                module_word = _module_match(word, path) if written else word in PurePosixPath(path).name.lower()
                if module_word or any(word in item for item in names):
                    return True
                # ``named``: the attribute a function's own marks are kept in, which pytest matched before 9.2.
                # ``plugged``: a mark's name is a name of its test, a plugin's mark as much as a written one.
                return None if (module_word is None or open_names
                                or any(word in item for item in [*dubious, *named, *plugged])) else False

            def marked(word, given):
                held = [mark for mark in every if mark[0] == word]
                if any(not given or mark[1] is not None and all(mark[1].get(key, _UNSET) == value
                                                                for key, value in given.items()) for mark in held):
                    return True
                return None if (open_marks or word in plugged
                                or given and any(mark[1] is None for mark in held)) else False
            return _all([_evaluate(trees["-k"], keyword) if "-k" in trees else True,
                         _evaluate(trees["-m"], marked) if "-m" in trees else True])

        def remains(case, written):
            """Whether the node ids the command deselects leave the case: ``case`` is its id in brackets,
            "" for a test that has no cases and None where the test's cases are not known."""
            if not deselected:
                return True
            if not pinned or written and any(not prefix.startswith(path + "::") and (
                    beside.startswith(prefix) or prefix.startswith(beside)) for prefix in deselected):
                return None
            if case is not None:
                return not (nodeid + case).startswith(deselected)
            if nodeid.startswith(deselected):
                return False  # whatever its cases are called
            return None if any(prefix.startswith(nodeid + "[") for prefix in deselected) else True

        def selected(written):
            if cases is None:  # its cases' ids and marks are not known: any name or mark may be among them
                return _all([judged(function.name, [], True, True, written), remains(None, written)])
            return _any([_all([judged(function.name + ("[" + case + "]" if case else ""), case_marks, names_open, unread,
                                      written), remains("[" + case + "]" if case else "", written)])
                         for case, case_marks in cases])
        # A test the original selects is written, and selected there by the same command only where the written
        # file's name changes nothing; one it deselects is never written as a test.
        found[name] = selected(False)
        if found[name] and selected(True) is not True:
            found[name] = None
    # What a node id of the configuration removes of this file, a file written from it may hold again, and no
    # command of a written file leaves it out: with anything of the file left to write, nothing is read.
    if _unrenamed(path, deselected, fixed) and any(value is not False for value in found.values()):
        found = {name: False if value is False else None for name, value in found.items()}
    return found


_UNSET = object()


def _parameters(node):
    """The names of a function's parameters: by them pytest hands it fixtures."""
    arguments = node.args
    return [item.arg for item in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]]


def path_for(source, position, count, numbered=False):
    """Where the ``position``-th of ``count`` files written from the test file ``source`` lies: beside
    it, so that the conftest.py files above it, its relative imports and the paths it builds from
    its own directory still hold (one that finds a file by its own file's name is not written:
    _own_path). With ``numbered`` its name says which of how many files it is (paths_for)."""
    stem = PurePosixPath(source).stem + ("" if count == 1 else "_" + str(position + 1)
                                         + ("_of_" + str(count) if numbered else ""))
    return (PurePosixPath(source).parent / (PREFIX + stem + ".py")).as_posix()


def paths_for(counts):
    """Where the files written from several test files lie ({test file: how many files}): {test
    file: [path, ...]} by path_for. Two of these would be one path where a test file's name ends
    in a number that another one beside it is written into as many parts as that
    (tests_meter.py into two files, tests_meter_1.py into one: both test_nanolize_recovered_
    tests_meter_1.py): then the files of the test file written into several say which of how
    many each is (..._tests_meter_1_of_2.py), whichever test file is read first, and the other
    keeps its name. ValueError where that does not part them either: one file would take the
    place of another, and a check would run tests that its record gives to another."""
    claims = {}
    for source, count in counts.items():
        for position in range(count):
            claims.setdefault(path_for(source, position, count), []).append(source)
    shared = {source for claimants in claims.values() if len(claimants) > 1 for source in claimants}
    found = {source: [path_for(source, position, count, source in shared and count > 1) for position in range(count)]
             for source, count in counts.items()}
    taken = {}
    for source, paths in found.items():
        for path in paths:
            if path in taken:
                raise ValueError("Two recovered test files would be written at one path, " + path + ": from "
                                 + taken[path] + " and from " + source + "; rename one of these test files, or "
                                 "convert with --no-recover")
            taken[path] = source
    return found


def write(root, files):
    """Write the recovered test files ``files`` ({path: (the original test file, the text without its
    header)}) under ``root``: {"written": [...], "changed": [...], "unchanged": [...]}.

    A file that is there with the same bytes stays. One that an earlier conversion wrote from
    the same original file (its header says so) stays as well where it holds the same tests in
    another layout (_apart_from_layout): a hook of the repository that formats a file, sorts
    its imports or puts a notice above it when it is committed changes its bytes, and writing
    it again would only have the hook change it again, at every conversion. Where it holds
    something else it is written again and listed as changed: its original changed, or the
    contract did. Any other file of that name is the owner's and is never written over:
    nothing is written then, and the error names it. Nothing is written through a symbolic
    link."""
    result = {"written": [], "changed": [], "unchanged": []}
    for status, path, data in _planned(root, files):
        if status != "unchanged":
            (Path(root) / path).write_bytes(data)
        result[status].append(path)
    return result


def planned(root, files):
    """What write would do with ``files``, and nothing written: the same three lists. Raises what
    write raises for a file it would not write over."""
    result = {"written": [], "changed": [], "unchanged": []}
    for status, path, _ in _planned(root, files):
        result[status].append(path)
    return result


def _planned(root, files):
    """[(``written`` | ``changed`` | ``unchanged``, path, the bytes to stand there)] for write."""
    root, plan = Path(root), []
    for path in sorted(files):
        source, body = files[path]
        data, target = (header(source) + body).encode("utf-8"), root / path
        current = root
        for part in PurePosixPath(path).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("A recovered test file would be written through a symbolic link: " + path
                                 + "; convert with --no-recover, or remove the link")
        if not target.exists():
            plan.append(("written", path, data))
            continue
        try:
            existing = target.read_bytes() if target.is_file() else None
        except OSError:
            existing = None
        held = None if existing is None else existing.decode("utf-8", errors="replace")
        if existing == data:
            plan.append(("unchanged", path, data))
        elif held is not None and written_from(held) == source:
            same = _apart_from_layout(held)
            plan.append(("unchanged" if same is not None and same == _apart_from_layout(data.decode("utf-8"))
                         else "changed", path, data))
        else:
            raise ValueError("A recovered test file would replace a file this conversion did not write (it has no "
                             "header saying it was generated from " + source + "): " + path
                             + "; move that file away, or convert with --no-recover")
    return plan


_SHARED = frozenset({"conftest.py", "__init__.py"})
_COPIED = ("timeout", "env", "env_allowlist", "runtime", "gpus", "network", "sandbox")  # of a check, what its recovered check keeps
NO_COMMAND = ("Its check runs it with a program other than pytest, so no command is known that runs a file "
              "written from it.")
SELECTED_DIFFERENTLY = "selected_differently"  # held: the left-out checks that run a file select its tests by different expressions


def _slug(stem):
    return re.sub(r"[^a-z0-9_]+", "_", stem.lower()).strip("_") or "tests"


def take_apart(left_out, recovery, taken, reduced, running=None, tracked=(), held=None, settings=None):
    """Take the left-out checks ``left_out`` apart by test function: ``[(check, its own test
    files)]`` in the manifest's order, judged by ``recovery`` (Recovery). ``taken`` are the names
    of every check of the owner's manifest, which no new check may bear; ``reduced`` gives the
    capability list a check declares for the capabilities of another; ``running`` names, for a
    test file that a kept check already runs whole, that check: such a file needs no new one;
    ``tracked`` are the files of the repository, by which an input of a check is known to be a
    file. A new check's inputs are the file it runs and the single files its left-out check
    declared (a configuration, a data file: frozen for it as they were), never a directory:
    pytest's cache in a bound directory would read as a change of the acceptance evidence.
    ``held`` ({test file: why}) are files that are not taken apart (graph_contract.convert: one
    that is not committed as it stands), ``settings`` the pytest configuration's
    (repository.pytest_settings: its addopts).

    Returns ``{"checks": [...], "files": {...}, "made": {...}, "split": {...}, "held": {...},
    "skipped": {...}}``: the checks that
    enter the manifest (a contract check for each file to write, an original one for a file that
    runs as it stands), the files to write ({path: (the original test file, the text without its
    header)}, for write), what each new check is ({name: {"file", "from", "tests",
    "capabilities"}}), and for each left-out check with test functions their entries, in the
    order of its files: ``id`` (``file::function`` or ``file::Class::function``),
    ``disposition`` and, where they apply, ``check`` (the new check that runs the test),
    ``reason``, ``names`` and ``capabilities``. A file that several left-out checks name is
    judged once and run by one new check, with the command of the first of them that runs
    pytest (command); where one of them selects tests of the file by node id, only what any of
    them selects is judged. No two files are written at one path (paths_for).

    A check that selects its tests by expression (``-k``, ``-m``: expressions, with the
    configuration's addopts) or deselects some by node id (``--deselect``: deselections) has each
    test of its files read against them (_selected): one it deselects never ran in it and is
    ``deselected``, for that check, and a test the command of a written file deselects is not
    written (so no check is made for a file of which nothing is left); the recovered check keeps
    the expression and the node ids, so that
    it selects of the written file's tests what it selected of the original's. Where a check's
    selection cannot be read for every test of its files, it is not taken apart (``skipped``:
    {check: why}), rather than one of its tests being guessed to have run; nor where a node id
    that the configuration gives (its addopts, PYTEST_ADDOPTS) names a part of a file of which
    something is left: only the command's own node ids are renamed with a written file
    (_unrenamed). A file that the
    checks naming it select differently (by different expressions, or by different node ids that
    name something of it: a test, or one case of a parametrized test) is run by the command of one of
    them that selects nothing of it; without one it is not taken apart (``held``:
    SELECTED_DIFFERENTLY), since
    one command would run of it what another check never ran, or leave out what it did."""
    held, skipped, verdicts, usable, context = dict(held or {}), {}, {}, [], None
    expressed, reaching = set(), {}  # the checks that select by expression; {check: the node ids it deselects}
    for check, files in left_out:
        files = [path for path in files if path not in held]
        given = addopts(settings, check)
        found = expressions(check["argv"], given) if given is not None else None
        try:
            trees = {option: parse_expression(text) for option, text in (found or {}).items()}
        except ValueError:
            trees, found = None, None
        if found is None:
            skipped[check.get("name")] = ("The tests its -k or -m expression selects cannot be read from its command "
                                          "and the configuration's addopts, or pytest refuses the expression.")
            continue
        prefixes = deselections(check["argv"], given)
        fixed = set(prefixes) - set(deselections(check["argv"]))  # not the command's own: never renamed with a file
        if trees or prefixes:
            context = context or _Context(recovery.texts, tracked, settings, recovery.naming)
            verdicts[check.get("name")] = {}
            for path in files:
                module = recovery.module(path) if PurePosixPath(path).name not in _SHARED else None
                if module is not None:
                    verdicts[check.get("name")][path] = _selected(trees, path, module, context, [*given, *check["argv"]],
                                                                  prefixes, fixed)
            unknown = [(path, path + "::" + name) for path, found in verdicts[check.get("name")].items()
                       for name, value in found.items() if value is None]
            if unknown:
                del verdicts[check.get("name")]
                loose = _unrenamed(unknown[0][0], prefixes, fixed)
                unknown = [name for _, name in unknown]
                skipped[check.get("name")] = ((
                    "Whether its -k or -m expression selects " + unknown[0] + " cannot be read statically: a mark, a "
                    "parametrization or a decorator that is not written as a literal, or a hook that changes what pytest "
                    "collects." if not prefixes else
                    "A node id from the configuration's addopts or from PYTEST_ADDOPTS deselects a part of its test "
                    "file (" + loose[0] + "): it is not renamed with a file written from the test file, whose check "
                    "would run that part." if loose else
                    "Whether what it selects (-k, -m, --deselect) holds " + unknown[0] + " cannot be read statically: a "
                    "mark, a parametrization or a decorator that is not written as a literal, a hook that changes what "
                    "pytest collects, or a node id whose rootdir may not be the repository's root." if trees else
                    "Whether the node ids it deselects (--deselect) leave a case of " + unknown[0] + " cannot be read "
                    "statically: the ids of the test's cases are not written as literals, no pytest configuration at "
                    "the root pins pytest's rootdir there, or a node id may name a file written from this one."))[:MAX_REASON]
                continue
            expressed |= {check.get("name")} if trees else set()
            reaching[check.get("name")] = prefixes
        usable.append((check, files))

    def reached(check, path):
        """The node ids ``check`` deselects that name something of the file ``path``: the file, a directory
        above it, a test of it or a case of one."""
        return sorted({prefix for prefix in reaching.get(check.get("name"), ())
                       if (path + "::").startswith(prefix) or prefix.startswith(path + "::")})

    def selects(check, path):
        """Whether ``check`` may run less of the file ``path`` than a command that names it alone: it selects
        by expression, or a node id it deselects names something of the file. One case of a parametrized
        test is enough: the test is still one the check ran, and its command leaves that case out."""
        return check.get("name") in expressed or bool(reached(check, path))

    selections, sources, first, ways = {}, {}, {}, {}
    for check, files in usable:
        for path in files:
            # Not a file all tests share, not one written here, and not one whose name could not stand
            # in the comment a written file begins with (a line break in it would begin a line of code).
            if PurePosixPath(path).name in _SHARED or is_recovered(path) or not path.isprintable():
                continue
            chosen = selectors(check["argv"], path)
            selections[path] = (None if chosen is None or path in selections and selections[path] is None
                                else selections.get(path, []) + chosen)
            first.setdefault(path, check)
            # The command of a check that selects nothing of the file runs whatever another one selects of it.
            if command(check["argv"], path, path) is not None and (path not in sources or (
                    selects(sources[path], path) and not selects(check, path))):
                sources[path] = check
            # How the check selects the tests of this file: its expressions, and the node ids it deselects
            # that name something of the file.
            ways.setdefault(path, set()).add(json.dumps(
                [expressions(check["argv"], addopts(settings, check)), reached(check, path)], sort_keys=True))
    for path, found in ways.items():
        if len(found) > 1 and path in sources and selects(sources[path], path):
            held[path] = SELECTED_DIFFERENTLY

    def chooser(wanted):
        return None if wanted is None else lambda name: any(name.split("::")[:len(item)] == item for item in wanted)

    names, checks, known, files, made, results = set(taken), [], set(tracked), {}, {}, {}
    where = places(tracked)  # what an argument of a command may name in the repository

    def named(prefix, stem, suffix):
        base, count = prefix + _slug(stem) + suffix, 1
        name = base
        while name in names:
            count += 1
            name = base + "-" + str(count)
        names.add(name)
        return name

    for path in selections:
        if path in held:
            continue
        fallback = reduced(item for item in first[path].get("capabilities") or [] if isinstance(item, str))
        # The single files the left-out check declared as inputs: frozen for a check made here as they were.
        inputs = [item for item in (sources.get(path) or {}).get("inputs") or [] if isinstance(item, str) and item in known]
        # What the command of the written file deselects is not written (_selected).
        dropped = {name for name, value in verdicts.get((sources.get(path) or {}).get("name"), {}).get(path, {}).items()
                   if value is False}
        result = recovery.file(path, chooser(selections[path]), fallback, inputs, dropped)
        if result is not None:
            results[path] = result
    # Where each file is written, known once every test file is judged: two must never share a path.
    targets = paths_for({path: len(result["written"]) for path, result in results.items() if path in sources})
    for path, result in results.items():
        source, stem = sources.get(path), PurePosixPath(path).stem
        if source is None:  # no command to run a file with: nothing is written
            for entry in result["tests"]:
                if entry["disposition"] in {"kept", "recovered"}:
                    entry.update(disposition="migrate", reason=NO_COMMAND, names=[])
                    entry.pop("group", None)
            continue
        base = {key: copy.deepcopy(source[key]) for key in _COPIED if key in source}
        declared = [item for item in source.get("inputs") or [] if isinstance(item, str) and item in known]
        if result["kept"] is not None and path in (running or {}):
            for entry in result["tests"]:  # a kept check runs the file as it stands already
                if entry["disposition"] == "kept":
                    entry["check"] = running[path]
        elif result["kept"] is not None:
            name = named("kept-", stem, "")
            checks.append({**base, "name": name, "argv": command(source["argv"], path, path, where), "compare": "exit",
                           "capabilities": result["kept"], "test_nodes": [path], "inputs": sorted({path, *declared})})
            made[name] = {"file": path, "from": path, "capabilities": result["kept"],
                          "tests": sum(entry["disposition"] == "kept" for entry in result["tests"])}
            for entry in result["tests"]:
                if entry["disposition"] == "kept":
                    entry["check"] = name
        for position, item in enumerate(result["written"]):
            target = targets[path][position]
            name = named("recovered-", stem, "" if len(result["written"]) == 1 else "-" + str(position + 1))
            checks.append({**base, "name": name, "argv": command(source["argv"], path, target, where), "compare": "exit",
                           "role": "contract", "capabilities": item["capabilities"], "test_nodes": [target],
                           "inputs": sorted({target, *declared})})
            files[target] = (path, item["text"])
            made[name] = {"file": target, "from": path, "capabilities": item["capabilities"], "tests": len(item["tests"])}
            for entry in result["tests"]:
                if entry.get("group") == position:
                    entry["check"] = name
    split = {}
    for check, own in usable:
        entries, chosen = [], verdicts.get(check.get("name"), {})
        for path in own:
            wanted = chooser(selectors(check["argv"], path))
            for entry in results.get(path, {"tests": []})["tests"] if path not in held else []:
                if wanted is None or wanted(entry["name"]):
                    entries.append({"id": path + "::" + entry["name"],
                                    **({"disposition": "deselected", "reason": DESELECTED}
                                       if chosen.get(path, {}).get(entry["name"]) is False else
                                       {key: value for key, value in entry.items() if key not in {"name", "group"}})})
        if entries:
            split[check.get("name")] = entries
    return {"checks": checks, "files": files, "made": made, "split": split, "held": held, "skipped": skipped}
