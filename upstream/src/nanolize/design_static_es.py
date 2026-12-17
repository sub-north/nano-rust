"""The rules a designed test of an ES-module project obeys before it runs: a vitest file, or a Jest file.

design_static holds these rules for a pytest file and reads it with Python's parser. A vitest file is
read by es_modules, which nanolize has instead of a TypeScript parser, and each of Python's rules has its
counterpart here under the same code, in the same order, followed by the same list of names:

    does_not_parse      the text does not close a string, a template, a comment or a bracket
    no_test_function    no ``test`` or ``it`` call that is sure to run and to mean what it says: one
                        marked skip, todo, skipIf, runIf, fails or failing, itself or by a suite around
                        it, or in Jest's xdescribe, is none
    no_assertion        no ``expect`` and no ``assert``
    forbidden_import    what reaches the network or another process, loads code by a name only a run
                        knows or from a URL, or reaches into the runtime (Python: socket, requests,
                        subprocess, importlib, ctypes, unittest.mock); also where vitest's importActual
                        or importMock, or Jest's requireActual or requireMock, loads it
    forbidden_call      what replaces a part of the project under test, or runs text as code (Python:
                        setattr, patch, exec, eval, __import__), called by its name, under another name
                        an import gives it, with type arguments, through call, apply or bind, or reached
                        in a way that is no call by name: a computed member, an indirect call, a guarded
                        object taken as a value, a loading call of vitest or Jest that is no plain
                        call; and a snapshot whose value a run writes
    private_name        a name that starts with an underscore

A Jest file (``<name>.test.js``, which a design writes where the project's command starts Jest) is held to
the same rules by the same code: nothing here asks which of the two a file is. What Jest alone has (its
other calls that replace a module, ``requireActual``, ``failing``, ``xdescribe``) is refused in either
file, and named to the designer of either: the calls in FORBIDDEN_CALLS_TEXT, the marks in the paragraph
on what the harness refuses before a run (the catalog's test_designer.node). In a vitest file such a
name can only be a method of the project's own, as ``mock`` can in any. A CommonJS file takes the
project's exports with ``require``, which the rules read for the names it takes (_required, _taken).

design_static is also the program a designer runs on its drafts and imports nothing of nanolize; these
rules need the reader, so they are a module of their own. And this module is such a program too, for a
designer of vitest files or of Jest files:

    python3 .nanolize/check_vitest.py <the leaf's directory>/<name>.test.ts ...

The leaf's directory is the one its design gives it (leaf_test_design._directory: under
tests/nanolize_contracts/, or under a directory of that name beside the project's own tests or source where
the project's test runner collects no file of the first), and the program is told it (``settings``): no rule
here reads where a file stands but the one on its own path, and what a file loads is read from its own path.
The harness writes this file's text there, under a head of its own (SCRIPT, ``script``), with the reader's
beside it (READER, ``reader``) and what the rules need of the project (SETTINGS, ``settings``). So the rules before a run
(static_reasons and what it calls) use the standard library and the reader alone, and keep to syntax an
interpreter of Python 3.8 reads: a designer runs the program with whatever Python 3 its machine has.
What the program prints is no verdict: the harness applies the rules itself to the files an answer
lists. And the program does not judge the external contract (uses, outside): which file a name that is
no path leads to is read from the project's own files (es_imports), which the program does not have. It
knows the contract's list for one thing, the names and paths that are no private ones (static_reasons'
``listed``), and there too only for an import or a ``require`` written by its path; of any other it says
that it cannot tell.

The rules read the file's tokens, not what a run makes of them, as Python's read a syntax tree and no
values. Python's gate is the measure of how far they go: it refuses a forbidden name called on anything
and a name an import binds to one, and follows no value. So this gate does not see:

- a forbidden thing whose name the file never writes: one a package or a file of the project hands over
  (a function that returns ``fetch``, a module that mocks); ``constructor`` of a function, or ``require``
  of a module object, fetched by a call (``Reflect.get(f, "constructor")``) or taken as a value and
  called under another name (``const F = f.constructor; F("code")``); and a constructor that a matcher
  keeps: read back from one that was kept under a name (``const any = expect.any(Function);
  any.sample("code")``), or handed to a matcher or an ``expect`` the file makes itself; and a forbidden
  call or a guarded object under a name that no import and no plain pattern of a ``require`` gives it:
  the member read of a ``require`` kept under another name (``const watch = require("jest-mock").spyOn``,
  ``const j = require("@jest/globals").jest``), or a pattern that takes it out of such a member
  (``const { spyOn: watch } = require("@jest/globals").jest``);
- a member reached with a string that is put together when the file runs, on an object that is none of
  GUARDED_OBJECTS (``f["con" + "structor"]("code")``); on those objects every bracket is refused, and on
  any object a bracket that holds one of the forbidden names as a string or as a template without a
  substitution, also where the name is written with an escape; and a private member
  reached with a string (``calc["_state"]``: a key that is quoted is no name to these rules). Of a
  ``require`` two such forms are read as the name they are, the plain bracket directly after the call
  (``require(path)["_x"]``) and a quoted key of the plain pattern it is taken apart into; their
  neighbours are not (``require(path)?.["_x"]``, a template between the brackets, the call in
  parentheses, a computed key ``{ ["_x"]: x }``, ``jest.requireActual(path)["_x"]``), and under a
  contract those are a whole namespace;
- an interface that is on no list here (``process.kill``, a file written with ``node:fs``, a ``Worker``),
  and a package that runs a command, fetches or mocks and is none of FORBIDDEN_IMPORTS;
- a test that does not run for a reason that is no mark on its call or on a suite's: an options object
  (``test("a", { skip: true }, ...)``), ``ctx.skip()`` inside it, a condition around the call, another
  test marked ``only``, an ``each`` over no rows, and a mark on a suite whose call has type arguments
  (``describe.skip.each<Row>([...])("name", ...)``: the tests in it are counted as tests that run);
- for the contract gate (uses): a name that a bundler's configuration makes an alias and that is also
  a package the project's package.json or lock files list, or a module of Node's (an alias named
  ``lodash`` or ``path``); what the import table's resolver does not read (es_imports.Project: an
  ``extends`` of a tsconfig that names a package); what a listed file passes on from a file that is not
  listed; the text of a source file read with ``node:fs``, which a pytest file may read as well; and a
  module of the project reached through the runtime's own table of loaded modules, without a
  ``require`` of it that these rules read (``require.cache[require.resolve(path)].exports``,
  ``module.children[0].exports``);
- a snapshot matcher that is none of vitest's and Jest's own five (SNAPSHOT_CALLS, INLINE_SNAPSHOTS): one
  a package adds (``toMatchImageSnapshot``) writes its file as theirs do, under a name these rules do not
  know;
- a private directory that a path does not write: the rule on a part of a path reads the path as the file
  writes it, so a file that stands below such a directory itself (a leaf whose design put its files beside
  its own source, ``src/_core/nanolize_contracts/<leaf>/``) reaches the files beside it without naming it
  (``../../state``), where a file of the usual directory writes the name and is refused. Under a contract
  the list decides such an import where the file it loads is one of the plan's source; a file beside the
  tests that the plan does not hold (a helper, a fixture) passes both gates there.

And it refuses some of what is innocent, since it follows no name to what it is bound to: a variable,
a parameter without a type or a shorthand key that is named like a guarded object or a forbidden global
(``const fetch = vi.fn()``, ``{ fetch }``), such a name passed to a function of the project
(``isObject(Object)``, ``[1, 2].map(Object)``), ``new x.constructor()``, and such a name in a type these
rules do not take for one (_type_positions: a return type, a conditional type, a member of an
interface or a class, any type in a file that is not TypeScript's).
"""

import io
import json
import os
import re
import sys

try:
    from . import es_imports, es_modules
    from .design_static import MAX_CONTENT_BYTES, MAX_NAME, MAX_NAMED
except ImportError:
    # Run as the program in a designer's workspace (SCRIPT): the reader lies beside it (READER) and nothing
    # else of nanolize is there. The bounds are design_static's, written out; a test holds them to it. The
    # reader is looked for where this file lies, whatever the interpreter was told of its path (-I).
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import es_modules
    es_imports = None
    MAX_CONTENT_BYTES, MAX_NAME, MAX_NAMED = 64 * 1024, 120, 5

FORBIDDEN_IMPORTS = ("child_process", "cluster", "worker_threads", "net", "dgram", "tls", "dns", "http", "https", "http2",
                     "vm", "module", "inspector", "repl", "axios", "node-fetch", "undici", "got", "superagent", "request",
                     "ws", "execa", "shelljs", "cross-spawn", "sinon", "proxyquire", "rewire", "nock", "mock-fs")
# A call whose last name is one of these is refused, whatever it is called on, as Python's are.
FORBIDDEN_CALLS = ("mock", "doMock", "unmock", "doUnmock", "spyOn", "stubGlobal", "stubEnv", "defineProperty",
                   "defineProperties", "setPrototypeOf", "createRequire", "dlopen", "binding", "getBuiltinModule")
# Refused like those, on anything, and named to the designer with them (FORBIDDEN_CALLS_TEXT): Jest's other
# ways to give a test another module than the project's (a module set by hand, an automock, a property
# replaced), and a test that is run again until it passes. (They were named to the designer of Jest files
# alone, and refused in a vitest file too: there a method of the project's own that has such a name was
# refused for a rule its designer had not read.)
JEST_CALLS = ("setMock", "unstable_mockModule", "unstable_unmockModule", "enableAutomock", "autoMockOn", "dontMock",
              "deepUnmock", "replaceProperty", "createMockFromModule", "genMockFromModule", "onGenerateMock", "retryTimes")
# And a snapshot that a run writes to a file: the first run writes what the code gave and passes, the file is
# not kept with the test, and every later run passes for any value. One whose value stands in the test file
# (toMatchInlineSnapshot with its value) is a comparison like any other.
SNAPSHOT_CALLS = ("toMatchSnapshot", "toMatchFileSnapshot", "toThrowErrorMatchingSnapshot")
REFUSED_CALLS = FORBIDDEN_CALLS + JEST_CALLS + SNAPSHOT_CALLS
# A snapshot whose value stands in the test file is a comparison only once the value is written: called without
# one, the first run writes what the code gave into the file and passes (vitest always, Jest without --ci).
# These five are the snapshot matchers vitest and Jest themselves have; one that a package adds is not known here.
INLINE_SNAPSHOTS = ("toMatchInlineSnapshot", "toThrowErrorMatchingInlineSnapshot")
# These are refused as a member that is called, on anything: ``constructor`` of a function is Function, and
# ``require`` of a module object loads what an import may not. By their own name they are a class's
# constructor, which is no call, and the ``require`` the reader lists among the imports.
FORBIDDEN_MEMBERS = ("constructor", "require")
# These are refused by their own name and as a member of the global object, not as a method of anything
# else: a project's own ``client.fetch()`` is its interface.
FORBIDDEN_GLOBALS = ("eval", "Function", "fetch", "WebSocket", "XMLHttpRequest", "EventSource")
GLOBAL_OBJECTS = ("globalThis", "global", "window", "self")
# The objects the forbidden calls and globals are members of. One of them is written before a member's name
# or a call and in no other way: with brackets after it, assigned, passed on or taken apart it gives a
# forbidden member under a name these rules do not read.
GUARDED_OBJECTS = ("vi", "vitest", "jest", "process", "Reflect", "Object", "require") + GLOBAL_OBJECTS
# A module whose namespace or default export is such an object, and the object it is.
GUARDED_MODULES = {"vitest": "vitest", "@jest/globals": "jest", "process": "process", "node:process": "process"}
INDIRECT = ("call", "apply", "bind")  # the members of a function that call it or give it out again
# A call that takes a constructor to compare with: its argument names a guarded object or a forbidden
# global without reaching anything (expect.any(Function), toBeInstanceOf(Object), assert.instanceOf(x, Function)).
MATCHERS = ("any", "toBeInstanceOf", "instanceOf", "instanceof")
COMPARED = FORBIDDEN_GLOBALS + ("Object",)  # the constructors among the guarded names: what such a call may be given
# The calls of vitest and jest that load a module as an import does, and Vite's that loads files by a pattern.
LOADING_CALLS = ("importActual", "importMock", "requireActual", "requireMock")
GLOB_CALLS = ("glob", "globEager")
# What runs a designed file: a package to it, whether or not the project lists it. Jest gives a file its
# names where the file is loaded as an ES module only through @jest/globals, a package of Jest's own that the
# project's package.json does not list.
RUNNERS = ("vitest", "@jest")
# What the contract gate says of a name that is no path and that it cannot lay to a file of the plan's source.
UNPLACED = (" (the project's own name, an alias, or a package that no package.json or lock file of the project "
            "lists: it names no file of the contract)")
FORBIDDEN_CALLS_TEXT = ("a function or method named mock, doMock, unmock, doUnmock, spyOn, stubGlobal, stubEnv, "
                        "defineProperty, defineProperties, setPrototypeOf, createRequire, dlopen, binding or "
                        "getBuiltinModule, or one that Jest has to replace a module or to run a test again (setMock, "
                        "unstable_mockModule, unstable_unmockModule, enableAutomock, autoMockOn, dontMock, deepUnmock, "
                        "replaceProperty, createMockFromModule, genMockFromModule, onGenerateMock, retryTimes), on "
                        "anything (vi, jest, Object, Reflect, process and any other object alike), also "
                        "with type arguments, under another name an import gives it, through call, apply or bind, or "
                        "reached with brackets (x['mock']); a member named constructor or require, called on anything, "
                        "also through call, apply or bind; eval, Function, fetch, WebSocket, XMLHttpRequest and "
                        "EventSource, called or made with new, by their own name or as a member of globalThis, and "
                        "written in any other way than in a type (a type argument, a type alias, after as or satisfies, "
                        "the type of a variable or of a parameter), after typeof or instanceof, as the argument of "
                        "expect.any(), of toBeInstanceOf() or of another matcher of expect(...), or before a member other "
                        "than call, apply and bind (so never assigned, passed on, put in parentheses or followed by "
                        "brackets); vi, vitest, jest, process, Reflect, Object, require, globalThis, global, window and "
                        "self written in any other way than before a call or before a member's name other than call, "
                        "apply and bind (Reflect.apply is that object's own function), in a type, after typeof or "
                        "instanceof or, for Object, as such an argument (so no require.call(), no vi['mock'], no "
                        "const { stubGlobal } = vi, no second name for one of them); Reflect.set; and vi.importActual, "
                        "vi.importMock, jest.requireActual or jest.requireMock of one of the modules named above or of "
                        "a name only a run knows, or written in "
                        "any other way than a plain call with a plain string (no vi.importActual?.(), none through call, "
                        "apply or bind, none kept under a name)")
ALLOWED_NAMES = ("__dirname", "__filename")  # where a CommonJS file is, not a private name
# What the rule on private names says of an export that an import or a require names by a string the reader
# does not give (one with a backslash): it may be any name, so it is refused as one that is private.
UNREAD_NAME = "an export named with a backslash"
# fit and fdescribe are Jest's names for a test and a suite marked only, xdescribe its name for a suite that is
# skipped (its xit and xtest are no tests here, so they count for nothing).
TESTS, SUITES, ASSERTIONS = ("test", "it", "fit"), ("describe", "suite", "fdescribe", "xdescribe"), ("expect", "assert")
SKIPPED_SUITES = ("xdescribe",)
NOT_RUN = ("skip", "todo")  # a test so marked, or in a suite so marked, reports no executed case
# A test so marked, or in a suite so marked, runs by a condition only a run knows, or passes when its body
# fails (vitest's fails, Jest's failing): it is a case of the file (test_names) and no test a designed file
# can stand on (static_reasons).
NOT_SURE = ("skipIf", "runIf", "fails", "failing")
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")  # how a URL begins
# Where the harness puts this program, the reader it needs and what it is told, in a designer's workspace:
# the private directory design_static's program lies in for a design of pytest files.
SCRIPT = ".nanolize/check_vitest.py"
READER = ".nanolize/es_modules.py"
SETTINGS = ".nanolize/check_vitest.json"


def _calls(content, path):
    """The calls of a file (es_modules.calls) and those with type arguments, which the reader does not
    list (``vi.mock<typeof import("./a")>("./a")``): each with the same keys, in the order of the text."""
    return sorted(es_modules.calls(content, path) + _scan(content, path, None)[0], key=lambda call: call["start"])


def _required(tokens, item):
    """The names a ``require`` takes of the module it loads, where the text says them, or None (the whole
    module): the keys of the plain pattern it is taken apart into (``const { add, sub: minus } =
    require("./calc")``: add and sub), or the one member read of it (``require("./calc").add``, and with
    its name as a plain string between brackets, ``require("./calc")["add"]``: read as the whole module,
    the bracket was the one form by which a file took an export that starts with an underscore and no
    rule saw its name). A pattern that is more than names (a rest, a default, a pattern inside it) takes
    the whole module, and so does a require that is kept whole or passed on. ``tokens``: the file's
    (es_modules._Module); ``item``: the require's entry among its record's imports."""
    taken = _taken(tokens, item)
    # A name the reader does not give (a string with a backslash) is no name to hold to a list: the whole module.
    return [name for name, _ in taken[0]] if taken and all(name is not None for name, _ in taken[0]) else None


def _ends(tokens, j):
    """Whether an expression that is complete before the token at j ends there: nothing follows, or what
    follows cannot go on with it (``;``, ``,``, the ``}`` of a block around it, or on a later line a word,
    a string, a number, ``++``, ``--``, ``!`` or the ``{`` of a block, before each of which the language
    ends the statement). Anything else may go on with the expression: a member, a call, a template, an
    operator, also on the next line."""
    if not 0 <= j < len(tokens):
        return True
    kind, value, newline = tokens[j][0], tokens[j][1], tokens[j][4]
    if kind == "punct":
        return value in (";", ",", "}") or bool(newline) and value in ("++", "--", "!", "{")
    return bool(newline) and kind in ("name", "string", "number") and value not in ("in", "instanceof", "as", "satisfies")


def _taken(tokens, item):
    """_required with what the rule on private names needs of it: ([(the name taken, the name the file
    binds it to)], the offset where the text that names them starts, the offset where it ends), or None.
    A name is None where the reader does not give it (a string with a backslash). A pattern binds each
    key to the name written for it (``{ add }``: add; ``{ sub: minus }``: minus), and its text is its
    braces; a member that is read binds nothing (None), and its text is what follows the call: the dot
    and the name, or the bracket. That text holds nothing but the names: a name written there is an
    export of the module or the name a binding is given, as inside the clause of an import statement
    (_clauses), and what stands inside the call's own parentheses is read like the rest of the file.

    A pattern is what the require is taken apart into only where the call is all that is taken apart:
    where the expression goes on after it (``require(path)?.inner``, ``require(path)()``, a template, an
    operator; _ends), the pattern takes its names out of another value, and the require is the whole
    module."""
    at = next((index for index, token in enumerate(tokens)
               if token[0] == "name" and token[1] == "require" and token[2] == item["start"]), None)
    if at is None:
        return None
    end = next((index for index in range(at, len(tokens)) if tokens[index][3] == item["end"]), None)
    if end is not None and _is(tokens, end + 1, "punct", ".") and _is(tokens, end + 2, "name"):
        return [(tokens[end + 2][1], None)], tokens[end + 1][2], tokens[end + 2][3]
    if end is not None and _is(tokens, end + 1, "punct", "[") and _is(tokens, end + 2, "string") \
            and _is(tokens, end + 3, "punct", "]"):
        return [(tokens[end + 2][1], None)], tokens[end + 1][2], tokens[end + 3][3]
    if end is None or not _ends(tokens, end + 1) or not (_is(tokens, at - 1, "punct", "=") and _is(tokens, at - 2, "punct", "}")):
        return None
    opened = next((index for index in range(at - 3, -1, -1) if tokens[index][0] == "punct" and tokens[index][1] in "{}"), None)
    if opened is None or tokens[opened][1] != "{" or not _is(tokens, opened - 1, "name", "const", "let", "var"):
        return None
    names, part = [], []
    for token in [*tokens[opened + 1:at - 2], ("punct", ",")]:
        if token[0] == "punct" and token[1] == ",":
            shape = [(kind, value if kind == "punct" else None) for kind, value, *_ in part]
            if shape in ([("name", None)], [("name", None), ("punct", ":"), ("name", None)],
                         [("string", None), ("punct", ":"), ("name", None)]):
                names.append((part[0][1], part[-1][1]))
            elif part:
                return None
            part = []
        else:
            part.append(token)
    return (names, tokens[opened][2], tokens[at - 2][3]) if names else None


def _loads(record, calls, tokens=()):
    """What a file loads when it runs, as (specifier, names, form): the imports of its record that load
    something, with the names a static one takes (``*`` for a whole module, which every other form is:
    a namespace, an import for its effect, ``import()``, TypeScript's ``import m = require()``, and a
    ``require`` but where the text says which names it takes, _required, with ``tokens``), and the calls
    that load a module as an import does (LOADING_CALLS: the whole module)
    or files by a pattern (``import.meta.glob``: form ``glob``, the pattern for the specifier). A
    specifier is None where only a run knows the name."""
    for item in record["imports"]:
        if item["type_only"]:
            continue
        if item["form"] in ("static", "reexport"):
            names = [name["name"] for name in item["names"] if not name["type_only"]]
            if names or not item["names"]:
                # (An export named by a string the reader does not give, one with a backslash, is no name to
                # hold to a list: the whole module.)
                yield item["specifier"], names if names and None not in names else ["*"], item["form"]
        elif item["form"] == "require":
            yield item["specifier"], _required(tokens, item) or ["*"], item["form"]
        else:
            yield item["specifier"], ["*"], item["form"]
    for call in calls:
        parts = _parts(call["name"])
        if parts[-1] in LOADING_CALLS:
            yield call["first"], ["*"], call["name"].replace("()", "")
        elif parts[:2] == ["import", "meta"] and len(parts) == 3 and parts[2] in GLOB_CALLS:
            yield call["first"], ["*"], "glob"


def _target(specifier, importer, files, project):
    """(the files of ``files`` that ``specifier``, written in ``importer``, names; or what to say of a
    specifier that may load the project and leads to none): a path beside the importer or from the root
    of the tree, where Vite resolves one that begins with ``/``, and with ``project`` (es_imports.Project)
    a name that is no path, as the project's own files place it: the project's own name, a workspace's,
    an alias of the root's tsconfig.json or a ``#`` name. Such a name may lead to several files (one
    for each condition of an ``exports`` entry): all of them are named, since which one loads is the
    runtime's choice. ([], None) for a package and for a path to a file that is none of ``files``. A
    name that the project's files neither place nor know for a package (an alias only a bundler's
    configuration makes, a package no package.json or lock file lists) may be the project's, and is
    said; the runner of the designed file itself is a package whoever lists it. What follows a ``?``
    names no other file: Vite loads the file before it."""
    plain = specifier.split("?", 1)[0]
    if es_modules.is_relative(plain):
        found = es_modules.resolve(plain, importer, files)
        return ([found] if found is not None else []), None
    if plain.startswith("/"):
        found = es_modules.resolve("./" + plain.lstrip("/"), "", files)
        return ([found], None) if found is not None else ([], specifier + " (an absolute path)")
    if project is None:
        return [], None
    found = project.resolve(plain, importer)
    if found and all(file in files for file in found):
        return list(found), None
    if found or plain.split("/")[0] not in RUNNERS and project.internal(plain):
        return [], specifier + UNPLACED
    return [], None


def uses(content, path, files, root=None, whole=frozenset()):
    """The exports a test file takes from the project's files (``files``: the plan's source, by path), as
    ``file:export``, each once in their order: a name it imports, ``default``, a name a ``require`` is taken
    apart into (``const { add } = require(...)``, which is how a CommonJS test takes one), and ``*`` for a
    whole module (a namespace, an import for its effect, ``import()``, a ``require`` kept whole, ``import m =
    require()``, and vitest's
    ``importActual`` and ``importMock``, which load a module without an import). An import of a type alone
    loads nothing and is not listed; nor is a package, or a file that is none of ``files``. None for a
    text that does not close what it opens.

    With ``root``, the tree the file is designed for, a specifier that is no path is asked of the
    project's own files as the import table asks them (es_imports.Project): the project's own name, a
    workspace's, an alias of the root's tsconfig.json and a ``#`` name are imports of the file they lead
    to. What may load the project and cannot be laid to a file of ``files`` is listed by its form, in
    words no contract holds, so that outside names it: the project's own name or an alias that leads to
    no such file, a name nothing of the project places or knows for a package, an absolute path, and
    ``import.meta.glob``, whose pattern is more than any list of names.

    ``whole``: the files whose module itself the contract fixes (``path:=``: a CommonJS file whose
    ``module.exports`` is one value), each as the contract names it. What a ``require`` gives of such a
    file is that value, and a name it is taken apart into is a member of the value and no export beside
    it: so a ``require`` of such a file is the whole module however it is written (``const { add } =
    require(...)`` as ``const calc = require(...)``, which is what such a pattern was read as before a
    ``require`` was read for its names). An import statement names exports, and is listed by its names."""
    record = es_modules.read(content, path)
    if not record["complete"]:
        return None
    project = None if root is None else es_imports.Project(root, es_imports._OnDisk(root, files))
    used = []
    for specifier, names, form in _loads(record, _calls(content, path), es_modules._Module(content, path).tokens):
        if form == "glob":
            used.append("import.meta.glob(%s) (files by a pattern)" % ("..." if specifier is None else repr(specifier)))
        elif specifier is not None:  # a name only a run knows is refused before this is asked (static_reasons)
            named, beyond = _target(specifier, path, files, project)
            used += [beyond] if beyond is not None else [
                file + ":" + name for file in named
                for name in (["*"] if form == "require" and (es_modules.declared_by(file, files) or file) in whole else names)]
    return list(dict.fromkeys(used))


def outside(used, external):
    """Those of ``used`` (uses) that the external contract does not fix (``external``: graph_contract.es_names):
    an export the contract does not list for that file, and a whole module, which is more than any list of names."""
    fixed = set(external)
    return [name for name in used if name not in fixed]


def is_es(path):
    """Whether a designed file is one of an ES-module project, by its name."""
    return str(path).lower().endswith(es_modules.SUFFIXES)


def _parts(name):
    """The names of a callee as the reader writes it: ``test.each()`` is test, each."""
    return (name or "").replace("()", "").split(".")


def _tests(calls, sure=False):
    """The calls of a file that are tests which run: (the call, the names of the suites around it). A test
    marked not to run (NOT_RUN), or in a suite so marked, is none. ``sure``: nor is one that runs by a
    condition only a run knows or passes when its body fails (NOT_SURE), itself or by its suite."""
    off = set(NOT_RUN) | (set(NOT_SURE) if sure else set())

    def within(call, suite):
        return suite["start"] < call["start"] and call["end"] <= suite["end"]
    suites = [call for call in calls if _parts(call["name"])[0] in SUITES]
    return [(call, [suite["first"] for suite in suites if suite["first"] is not None and within(call, suite)])
            for call in calls
            if _parts(call["name"])[0] in TESTS and not set(_parts(call["name"])[1:]) & off
            and not any((set(_parts(suite["name"])[1:]) & off or _parts(suite["name"])[0] in SKIPPED_SUITES)
                        and within(call, suite) for suite in suites)]


def test_names(content, path="designed.test.ts"):
    """The cases a vitest file's text holds, as vitest's report names them (``suite > test``); None for a text
    that does not close what it opens. A test whose name is no plain string (a computed one) is not listed,
    nor is one that reports no executed case: marked skip or todo, or in a suite so marked."""
    if not es_modules.read(content, path)["complete"]:
        return None
    return [" > ".join(around + [call["first"]]) for call, around in _tests(es_modules.calls(content, path))
            if call["first"] is not None]


def refused_import(specifier, owned=frozenset()):
    """Whether a designed vitest file may not import ``specifier``: a module of FORBIDDEN_IMPORTS, with or
    without ``node:``, or a file of one, or a URL (``data:``, ``http:``, ``file:``). A relative specifier is
    the project's own file, and so is a package of ``owned`` (the project's own package names) unless it is
    written with ``node:``."""
    if specifier.startswith((".", "/")):
        return False
    builtin = specifier.startswith("node:")
    if _SCHEME.match(specifier) and not builtin:
        return True  # a URL: code from the network, or text run as a module (data:)
    name = specifier[5:] if builtin else specifier
    root = "/".join(name.split("/")[:2]) if name.startswith("@") else name.split("/")[0]
    return root in FORBIDDEN_IMPORTS and (builtin or root not in owned)


def _private(name, part=False):
    """Whether a name is private: it starts with an underscore. A part of an imported path that also ends with
    two (``__fixtures__``) is a directory's name by a convention of the test tools; a name of the code has no
    such exception (``__proto__`` reaches into an object as a private name does)."""
    return name.startswith("_") and name != "_" and name not in ALLOWED_NAMES and not (
        part and len(name) > 4 and name.startswith("__") and name.endswith("__"))


_ESCAPE = re.compile(r"\\(?:u\{([0-9A-Fa-f]{1,6})\}|u([0-9A-Fa-f]{4})|x([0-9A-Fa-f]{2})|(\r\n|[\s\S]))")
_ESCAPED = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0", "\n": "", "\r": "", "\r\n": ""}
_SUBSTITUTION = re.compile(r"(?<!\\)(?:\\\\)*\$\{")  # ``${`` that no backslash escapes


def _unescaped(text):
    """What the text between the quotes of a string or a template says once its escapes are read
    (``\\x63``, ``\\u0063``, ``\\u{63}``, ``\\n``; any other escaped character is itself). The reader gives a
    string that holds a backslash no value; the rules that compare a string with a name read it here."""
    def one(found):
        code = found.group(1) or found.group(2) or found.group(3)
        if code:
            return chr(int(code, 16)) if int(code, 16) <= 0x10FFFF else ""
        return _ESCAPED.get(found.group(4), found.group(4))
    return _ESCAPE.sub(one, text)


def _is(tokens, j, kind, *values):
    return 0 <= j < len(tokens) and tokens[j][0] == kind and (not values or tokens[j][1] in values)


def _after_types(tokens, close, j):
    """The token after the type arguments that open at j (a ``<``), or None where it opens none: a
    comparison, by what no list of types holds (es_modules._Module._angle, for any list of tokens)."""
    depth, last = 0, min(len(tokens), j + es_modules.MAX_ANGLE)
    while j < last:
        kind, value = tokens[j][0], tokens[j][1]
        if kind == "punct":
            if value == "<":
                depth += 1
            elif value == ">":
                depth -= 1
                if not depth:
                    return j + 1
            elif value in es_modules._PAIRS:
                if j not in close:
                    return None
                j = close[j]
            elif value in es_modules._NO_TYPE_PUNCTUATORS:
                return None
        elif kind == "name" and value in es_modules._NO_TYPE_WORDS:
            return None
        j += 1
    return None


# The words no type is named by, in a place where these rules look for one.
_NO_TYPE_NAMES = es_modules._NO_TYPE_WORDS | {"new", "in", "of", "instanceof", "as", "satisfies", "typeof", "keyof", "readonly"}
TYPESCRIPT = (".ts", ".tsx", ".mts", ".cts")  # the files in which a type is written at all
_NO_VALUE_WORDS = es_modules._NO_TYPE_WORDS | es_modules._BEFORE_VALUE  # after one of these no value has ended


def _plain_type(tokens, close, j):
    """The token after the type that starts at j, or None where what stands there is no type these rules
    know for one. They know a small part of TypeScript's types, and take nothing else for a type: names
    with their members and type arguments, strings and numbers, ``typeof``, ``keyof`` and ``readonly``
    before one, ``[]`` after one, unions and intersections, a tuple, an object type with keys, a type in
    parentheses, and a function type with parameters that are written with their types. No conditional
    type: ``a as b ? c : d`` is a condition on values."""
    if _is(tokens, j, "punct", "|", "&"):
        j += 1
    while True:
        while _is(tokens, j, "name", "typeof", "keyof", "readonly"):
            j += 1
        if _is(tokens, j, "string") or _is(tokens, j, "number"):
            j += 1
        elif _is(tokens, j, "name") and tokens[j][1] not in _NO_TYPE_NAMES:
            j += 1
            while _is(tokens, j, "punct", ".") and _is(tokens, j + 1, "name"):
                j += 2
            if _is(tokens, j, "punct", "<"):
                j = _plain_types(tokens, close, j + 1, ">")
                if j is None:
                    return None
        elif _is(tokens, j, "punct", "(") and j in close:
            end = close[j]
            if _is(tokens, end + 1, "punct", "=>"):  # a function type: its parameters, then what it returns
                k = j + 1
                while k < end:
                    k += _is(tokens, k, "punct", "...")
                    if not (_is(tokens, k, "name") and tokens[k][1] not in _NO_TYPE_NAMES):
                        return None
                    k += 1 + _is(tokens, k + 1, "punct", "?")
                    if not _is(tokens, k, "punct", ":"):
                        return None
                    k = _plain_type(tokens, close, k + 1)
                    if k is None or k != end and not _is(tokens, k, "punct", ","):
                        return None
                    k += k != end
                j = _plain_type(tokens, close, end + 2)
                if j is None:
                    return None
            elif _plain_type(tokens, close, j + 1) == end:
                j = end + 1
            else:
                return None
        elif _is(tokens, j, "punct", "[") and j in close:
            if close[j] != j + 1 and _plain_types(tokens, close, j + 1, "]") != close[j] + 1:
                return None
            j = close[j] + 1
        elif _is(tokens, j, "punct", "{") and j in close:
            k, end = j + 1, close[j]
            while k < end:
                if not (_is(tokens, k, "name") or _is(tokens, k, "string")):
                    return None
                k += 1 + _is(tokens, k + 1, "punct", "?")
                if not _is(tokens, k, "punct", ":"):
                    return None
                k = _plain_type(tokens, close, k + 1)
                if k is None or k != end and not _is(tokens, k, "punct", ",", ";"):
                    return None
                k += k != end
            j = end + 1
        else:
            return None
        while _is(tokens, j, "punct", "[") and close.get(j) == j + 1:
            j += 2
        if not _is(tokens, j, "punct", "|", "&"):
            return j
        j += 1


def _plain_types(tokens, close, j, closing):
    """The token after a list of plain types that starts at j and ends with ``closing``, or None."""
    while True:
        j = _plain_type(tokens, close, j)
        if j is None:
            return None
        if _is(tokens, j, "punct", closing):
            return j + 1
        if not _is(tokens, j, "punct", ","):
            return None
        j += 1


def _type_positions(tokens, close, line):
    """The tokens of a TypeScript file that stand in a type and are no values: of a plain type (_plain_type)
    that follows ``as`` or ``satisfies`` after a value on its line (and is not in parentheses: ``as(x)`` may
    be a call of a function so named), ``type Name =`` with the name on the word's line, the colon after the
    name a ``const``, ``let`` or ``var`` declares, the colon after a parameter's name (a name written
    with a colon directly in parentheses is nothing else), or that is a type argument of a call
    (``f<Function>()``: plain types between ``<`` and ``>(`` after a name or a bracket, which is how
    the compiler reads them). ``line``: the line of a token's index."""
    parent, opened, closing = {}, [], {end: start for start, end in close.items()}
    for index in range(len(tokens)):
        if index in closing and opened and opened[-1] == closing[index]:
            opened.pop()
        parent[index] = opened[-1] if opened else None
        if index in close:
            opened.append(index)
    found = set()

    def take(start, end):
        if end is not None:
            found.update(range(start, end))
    for j, token in enumerate(tokens):
        if token[0] == "name" and token[1] in ("as", "satisfies"):
            # After a value on the same line, and before a type on it: a name ``as`` at a line's end is a variable.
            # ``as`` is also a name a file may give a variable or a function: ``if (c) as(fetch)`` calls it. So
            # no type in parentheses is taken after it, and none after a word that is no value.
            before = tokens[j - 1] if j else ("", "")
            value = (before[0] == "name" and before[1] not in _NO_VALUE_WORDS or before[0] in ("string", "number", "template")
                     or before[0] == "punct" and before[1] in (")", "]", "}"))
            if value and line(j - 1) == line(j) == line(j + 1) and not _is(tokens, j + 1, "punct", "("):
                take(j + 1, _plain_type(tokens, close, j + 1))
        elif token[0] == "name" and token[1] == "type" and _is(tokens, j + 1, "name") and line(j) == line(j + 1):
            k = j + 2
            if _is(tokens, k, "punct", "<"):
                k = _after_types(tokens, close, k)
            if k is not None and _is(tokens, k, "punct", "=") and (
                    not j or _is(tokens, j - 1, "punct", ";", "{", "}") or _is(tokens, j - 1, "name", "export", "declare")
                    or line(j - 1) != line(j)):
                take(k + 1, _plain_type(tokens, close, k + 1))
        elif token[0] == "punct" and token[1] == ":" and _is(tokens, j - 1, "name") or (
                token[0] == "punct" and token[1] == ":" and _is(tokens, j - 1, "punct", "?") and _is(tokens, j - 2, "name")):
            name = j - 1 if _is(tokens, j - 1, "name") else j - 2
            declared = _is(tokens, name - 1, "name", "const", "let", "var") and name == j - 1
            parameter = (_is(tokens, name - 1, "punct", "(", ",") or _is(tokens, name - 1, "punct", "...")
                         and _is(tokens, name - 2, "punct", "(", ",")) and parent[name] is not None \
                and tokens[parent[name]][1] == "("
            if declared or parameter:
                take(j + 1, _plain_type(tokens, close, j + 1))
        elif token[0] == "punct" and token[1] == "<" and j and (
                tokens[j - 1][0] == "name" and tokens[j - 1][1] not in es_modules._NOT_CALLED
                or _is(tokens, j - 1, "punct", ")", "]")):
            end = _plain_types(tokens, close, j + 1, ">")
            if end is not None and _is(tokens, end, "punct", "("):
                take(j + 1, end - 1)
    return found


def _expected(tokens, close, j):
    """Whether the name at j is a whole argument of a matcher of an expectation (``expect(x).toBe(Object)``,
    ``expect(x).not.toEqual(Function)``) whose result is not read: a constructor so named is compared with
    and reaches nothing."""
    if not (_is(tokens, j - 1, "punct", "(", ",") and _is(tokens, j + 1, "punct", ")", ",")):
        return False
    depth, k = 0, j - 1
    while k >= 0:
        if tokens[k][0] == "punct" and tokens[k][1] in (")", "]", "}"):
            depth += 1
        elif tokens[k][0] == "punct" and tokens[k][1] in es_modules._PAIRS:
            if not depth:
                break
            depth -= 1
        k -= 1
    if k < 2 or tokens[k][1] != "(" or k not in close or _is(tokens, close[k] + 1, "punct", ".", "?.", "[", "("):
        return False
    k -= 1  # the matcher's name, then the members before it, back to the parenthesis that closes expect(...)
    while _is(tokens, k, "name") and _is(tokens, k - 1, "punct", "."):
        k -= 2
    closing = {end: start for start, end in close.items()}
    return _is(tokens, k, "punct", ")") and k in closing and _is(tokens, closing[k] - 1, "name", "expect") \
        and not _is(tokens, closing[k] - 2, "punct", ".", "?.")


def _key(tokens, j):
    """Whether the name at j is a key and no value: of an object, of a pattern that takes one apart, of a
    type, or a parameter written with its type."""
    return _is(tokens, j - 1, "punct", "{", ",", ";", "(") and (
        _is(tokens, j + 1, "punct", ":") or _is(tokens, j + 1, "punct", "?") and _is(tokens, j + 2, "punct", ":"))


def _matched(tokens, close, j):
    """Whether the name at j is a whole argument of a call that compares with a constructor (MATCHERS) and
    whose result is itself handed on, not read (``expect.any(Function).sample`` is the constructor again)."""
    if not (_is(tokens, j - 1, "punct", "(", ",") and _is(tokens, j + 1, "punct", ")", ",")):
        return False
    depth, k = 0, j - 1
    while k >= 0:
        if tokens[k][0] == "punct" and tokens[k][1] in (")", "]", "}"):
            depth += 1
        elif tokens[k][0] == "punct" and tokens[k][1] in es_modules._PAIRS:
            if not depth:
                break
            depth -= 1
        k -= 1
    return (k >= 2 and tokens[k][1] == "(" and _is(tokens, k - 1, "name", *MATCHERS) and _is(tokens, k - 2, "punct", ".", "?.")
            and k in close and not _is(tokens, close[k] + 1, "punct", ".", "?.", "[", "("))


def _aliases(record, tokens=()):
    """Local name -> the name it stands for, for the names the imports of a file bind to a guarded object,
    a forbidden global or a forbidden call: ``import { vi as v }``, ``import { spyOn as watch }``, and
    the namespace or default export of a module that is such an object (GUARDED_MODULES). As Python's
    rules follow the names its imports give, and no other. With the file's ``tokens``, also the names
    that the plain pattern a ``require`` is taken apart into gives them (``const { spyOn: watch } =
    require("jest-mock")``), which is how a CommonJS file imports a name; not what a member read of a
    ``require`` or a ``require`` kept whole is then kept under."""
    known, found = set(GUARDED_OBJECTS) | set(FORBIDDEN_GLOBALS) | set(REFUSED_CALLS), {}
    for item in record["imports"] if record else ():
        taken = _taken(tokens, item) if item["form"] == "require" else None
        for name, local in taken[0] if taken else ():
            if local and name in known:
                found[local] = name
            elif local and name == "default" and item["specifier"] in GUARDED_MODULES:
                found[local] = GUARDED_MODULES[item["specifier"]]
        if item["form"] != "static" or item["type_only"]:
            continue
        for name in item["names"]:
            if name["type_only"] or not name.get("as"):
                continue
            if name["name"] in known:
                found[name["as"]] = name["name"]
            elif name["name"] in ("*", "default") and item["specifier"] in GUARDED_MODULES:
                found[name["as"]] = GUARDED_MODULES[item["specifier"]]
    return found


def _clauses(tokens, record):
    """Where the import statements of a file name what they take and bind: [(start, end)], the offsets from the
    first token of each ``import ... from`` and ``export ... from`` statement of ``record`` to the end of its
    specifier, among the file's own ``tokens``. A name written there is an export, or the name a binding
    is given, and is read from the record; what follows the specifier is read like the rest of the file.
    (The record's own end of a statement runs on through a block that follows ``with`` or ``assert``. On the
    line after an import, ``assert`` is a statement and the braces after it are a block the runtime
    executes: taken for a part of the import, such a block was read by no rule for names.)"""
    first = {token[2]: index for index, token in enumerate(tokens)}
    found = []
    for item in record["imports"]:
        if item["form"] not in ("static", "reexport") or item["end"] is None or item["start"] not in first:
            continue
        for index in range(first[item["start"]] + 1, len(tokens)):
            if tokens[index][2] >= item["end"]:
                break
            if tokens[index][0] == "string" and _is(tokens, index - 1, "name", "from"):
                found.append((item["start"], tokens[index][3]))
                break
    return found


def _scan(content, path, record):
    """What the tokens of a file show and its calls by name do not: (the calls with type arguments, in the
    form of es_modules.calls, each with ``declared``: whether it is the parameters of a function or of a
    method; the forbidden things the file names in a way that is no such call, each as it is written). ``record``: the file's record, for the names its imports give and the place of
    its import statements, where a name is only bound; None to read the calls alone.

    A forbidden global or a guarded object (FORBIDDEN_GLOBALS, GUARDED_OBJECTS, and the names an import
    gives them), by its own name or as a member of a guarded object, is refused where it is followed by
    brackets (``vi["mock"]``), where a forbidden member of it is named, called or not (``vi.mock``), where
    it is called by ``call``, ``apply`` or ``bind`` (``fetch.call``, ``require.call``; ``Reflect.apply`` is
    that object's own function), and wherever else it is a value: assigned, passed on, taken apart, put
    in parentheses and called. Not where it is called or another member of it is read, in a type
    (_type_positions), after ``typeof`` or ``instanceof``, as a key or a parameter with its type, or, for
    a constructor (COMPARED), as the argument of a matcher (MATCHERS, and any matcher of ``expect(...)``).
    On any object, brackets that hold a forbidden call's, member's, loading call's or inline snapshot's
    name as a plain string are refused (``f["constructor"]``), and a loading call of vitest or jest (LOADING_CALLS) that
    is a member and is not called plainly: called optionally (``vi.importActual?.()``), by ``call``,
    ``apply`` or ``bind``, in parentheses, or kept as a value, where nothing reads the module it loads.
    So is ``call``, ``apply`` or ``bind`` on what ``import`` gives (``import.meta.glob.call``)."""
    module = es_modules._Module(content, path)
    aliases = _aliases(record, module.tokens)
    guarded = set(GUARDED_OBJECTS) | {local for local, name in aliases.items() if name in GUARDED_OBJECTS}
    globals_ = set(FORBIDDEN_GLOBALS) | {local for local, name in aliases.items() if name in FORBIDDEN_GLOBALS}
    bound = _clauses(module.tokens, record) if record else []
    # The plain pattern a require is taken apart into binds its names as the clause of an import does.
    bound += [taken[1:] for item in (record["imports"] if record else ()) if item["form"] == "require"
              for taken in [_taken(module.tokens, item)] if taken and taken[0][0][1] is not None]
    # (An inline snapshot is judged by its value where it is called by its name, below: reached with
    # brackets it is a call the reader does not list, and it passed without a value.)
    keys = set(REFUSED_CALLS) | set(FORBIDDEN_MEMBERS) | set(LOADING_CALLS) | set(INLINE_SNAPSHOTS)
    typescript = str(path).lower().endswith(TYPESCRIPT)
    typed, refused = [], []
    for stream, tokens in enumerate([module.tokens, *module.aside]):
        close, opened = {}, []
        for index, token in enumerate(tokens):
            if token[0] == "punct" and token[1] in es_modules._PAIRS:
                opened.append(index)
            elif token[0] == "punct" and token[1] in (")", "]", "}") and opened \
                    and es_modules._PAIRS[tokens[opened[-1]][1]] == token[1]:
                close[opened.pop()] = index
        types = _type_positions(tokens, close, lambda index: module._place(tokens[index][2])[0]
                                if 0 <= index < len(tokens) else None) if typescript and record is not None else ()
        for j, token in enumerate(tokens):
            if token[0] == "punct":
                if (record is not None and token[1] == "[" and _is(tokens, j + 2, "punct", "]") and j
                        and (_is(tokens, j + 1, "string") or _is(tokens, j + 1, "template"))
                        and (tokens[j - 1][0] == "name" and tokens[j - 1][1] not in es_modules._BEFORE_VALUE
                             or _is(tokens, j - 1, "punct", ")", "]", "?."))):
                    # The name between the brackets, also where it is written with an escape or as a template
                    # (the reader gives such a string no value, and the plain string alone was compared).
                    held = tokens[j + 1][1]
                    held = _unescaped(content[tokens[j + 1][2] + 1:tokens[j + 1][3] - 1]) if held is None else held
                    if held in keys:
                        refused.append('["%s"]' % held)
                continue
            if token[0] != "name":
                continue
            value, root = token[1], j
            while _is(tokens, root - 1, "punct", ".", "?.") and _is(tokens, root - 2, "name"):
                root -= 2
            written = ".".join(tokens[index][1] for index in range(root, j + 1, 2))
            after, called = j + 1, False
            if _is(tokens, after, "punct", "<") and value not in es_modules._NOT_CALLED:
                end = _after_types(tokens, close, after)
                if end is not None and _is(tokens, end, "punct", "(") and end in close:
                    called = True
                    plain = _is(tokens, end + 1, "string") and _is(tokens, end + 2, "punct", ")", ",")
                    line, column = module._place(tokens[root][2])
                    typed.append({"name": ("." if _is(tokens, root - 1, "punct", ".", "?.") else "") + written,
                                  "first": tokens[end + 1][1] if plain else None, "new": _is(tokens, root - 1, "name", "new"),
                                  "line": line, "column": column, "start": tokens[end][2], "end": tokens[close[end]][3],
                                  # The parameters of a function or of a method, which the reader leaves out of
                                  # the calls it lists: after ``function``, or before a body or a return type.
                                  "declared": _is(tokens, root - 1, "name", "function")
                                  or _is(tokens, close[end] + 1, "punct", "{", ":")})
            if record is None or j in types:
                continue  # (a name in a type is no value)
            member = _is(tokens, j - 1, "punct", ".", "?.")
            if value in INLINE_SNAPSHOTS:
                # An inline snapshot is a comparison only where it is a member that is called plainly with its
                # value (_valued). Under any other form (called optionally, by call, apply or bind, in
                # parentheses, kept under a name, taken apart) nothing reads what it is given, and it passed
                # without a value, which the first run then writes.
                name = ("." if _is(tokens, root - 1, "punct", ".", "?.") else "") + written
                opened = end if called else after if _is(tokens, after, "punct", "(") and after in close else None
                if opened is None or not member:
                    indirect = _is(tokens, after, "punct", ".", "?.") and _is(tokens, after + 1, "name", *INDIRECT)
                    optional = _is(tokens, after, "punct", "?.") and _is(tokens, after + 1, "punct", "(")
                    refused.append(name + ("." + tokens[after + 1][1] if indirect else "?.()" if optional else " (as a value)"))
                elif not _valued(content, tokens, opened, close[opened]):
                    refused.append(name + " (without its value)")
                continue
            if value in LOADING_CALLS and member and not (called or _is(tokens, after, "punct", "(")):
                # What loads a module as an import does is an import only where it is called plainly: under
                # any other form the module it loads is read by nothing.
                indirect = _is(tokens, after, "punct", ".", "?.") and _is(tokens, after + 1, "name", *INDIRECT)
                optional = _is(tokens, after, "punct", "?.") and _is(tokens, after + 1, "punct", "(")
                refused.append(written + ("." + tokens[after + 1][1] if indirect else "?.()" if optional else " (as a value)"))
                continue
            if member and value in INDIRECT and tokens[root][1] == "import":
                refused.append(written)  # import.meta.glob.call(...): what an import form does, called indirectly
                continue
            if value not in guarded and value not in globals_:
                continue
            if not stream and any(start <= token[2] < end for start, end in bound):
                continue  # where an import binds the name
            if member and not (_is(tokens, j - 2, "name") and tokens[j - 2][1] in guarded):
                continue  # a member of something else: a project's own client.fetch, pipeline.process
            real = aliases.get(value, value)
            if _is(tokens, root - 1, "name", "typeof", "instanceof") or not member and (
                    _key(tokens, j) or real in COMPARED and (_matched(tokens, close, j) or _expected(tokens, close, j))):
                continue
            if called or _is(tokens, after, "punct", "("):
                continue  # a call: the calls' own rule, and a function of the file that has the name
            if _is(tokens, after, "punct", ".", "?.") and _is(tokens, after + 1, "name"):
                following = tokens[after + 1][1]
                # Reflect.apply is that object's own function: what it is given is a value, and refused as one.
                if (value in guarded and (following in REFUSED_CALLS or (real, following) == ("Reflect", "set"))
                        or following in INDIRECT and (real, following) != ("Reflect", "apply")):
                    refused.append(written + "." + following)
                continue
            brackets = _is(tokens, after, "punct", "[") or _is(tokens, after, "punct", "?.") and _is(tokens, after + 1, "punct", "[")
            refused.append(written + ("[...]" if brackets else " (as a value)"))
    return typed, refused


def _private_names(content, path, record, stated):
    """The private names a file writes (_private), each once, in their order. ``stated(specifier, name)``:
    whether the external contract fixes the export ``name`` of the file that ``specifier`` leads to.

    A name of an import statement is read from the file's record, as the name it is: the export it takes,
    and the name it binds where that is another. So an export taken by a string (``import { "_x" as x }``)
    is the name ``_x``; read as a string, it was no name at all, and any private export passed. An export
    the contract fixes is no private name, and neither is the name its import binds where that is the
    export's own: read by itself anywhere else in the file, it is that import (_reads_import). A member
    (``x._y``), a key and a name the file declares are no import, whatever they are named like: the
    contract fixes exports, and never a member of one.

    A ``require`` names what it takes in two forms (_taken), and there the same holds: the keys of the
    plain pattern it is taken apart into (``const { _x } = require(path)``, also a key that is quoted)
    and the one member read of it (``require(path)._x``) are exports of the file it loads, the name a key
    is bound to is the binding. (A CommonJS file has no other way to take an export. Read as any brace and
    any member are, both forms were refused for an export the contract lists, which its designer is told
    is public; and a private export taken by a quoted key was no name at all.)"""
    found, allowed = [], set()
    module = es_modules._Module(content, path)
    spans = _clauses(module.tokens, record)
    for item in record["imports"]:
        taken = _taken(module.tokens, item) if item["form"] == "require" else None
        if taken is not None:
            spans.append(taken[1:])
        for name, local in [(name["name"], name.get("as")) for name in item["names"]] + (taken[0] if taken else []):
            if name is None:
                # The reader does not give a string with a backslash, so no rule knows which export this is.
                found.append((0, item["start"], UNREAD_NAME))
            elif _private(name):
                if not stated(item["specifier"], name):
                    found.append((0, item["start"], name))
                elif local == name:
                    allowed.add(local)
            if local and local != name and _private(local):
                found.append((0, item["start"], local))
    for stream, tokens in enumerate([module.tokens, *module.aside]):
        opened = []  # the brackets that are open where a token stands
        for j, token in enumerate(tokens):
            if token[0] == "punct":
                if token[1] in es_modules._PAIRS:
                    opened.append(token[1])
                elif token[1] in (")", "]", "}") and opened:
                    opened.pop()
            if token[0] != "name" or not _private(token[1]):
                continue
            if not stream and any(start <= token[2] < end for start, end in spans):
                continue  # a name an import statement or a require takes or binds: read above
            if token[1] in allowed and _reads_import(tokens, j, opened[-1] if opened else None):
                continue
            found.append((stream, token[2], token[1]))
    return list(dict.fromkeys(name for _, _, name in sorted(found, key=lambda item: item[:2])))


def _reads_import(tokens, j, inside):
    """Whether the name at j stands where the binding of an import, or of the pattern a ``require`` is
    taken apart into, is read: by itself. Not as a member, not
    as a key, not after a word that declares it again, and not alone between the commas of braces
    (``inside``: the bracket that is open there): such a shorthand, in a pattern, takes the member of that
    name out of another value (``const { _x } = other``), and these rules cannot tell a pattern from an
    object that is written out."""
    if _is(tokens, j - 1, "punct", ".", "?.") or _key(tokens, j) \
            or _is(tokens, j - 1, "name", "const", "let", "var", "function", "class"):
        return False
    return not (inside == "{" and _is(tokens, j - 1, "punct", "{", ",") and _is(tokens, j + 1, "punct", "}", ",", "="))


def _valued(content, tokens, opened, closed):
    """Whether the call of an inline snapshot (INLINE_SNAPSHOTS) holds its value: its last argument is one
    string or one template without a substitution, written in the file (a comma may follow it, and
    matchers for properties may stand before it). Without one, with matchers for properties alone, or
    with anything else in its place (a name, an expression, also one that ends with a string, a template
    that computes what it holds), the run writes the value itself or compares with one the file does not
    show. ``tokens``: those of the file; ``opened``, ``closed``: where the call's parentheses stand among
    them. Read from the tokens and not from the text between the parentheses, where a quote inside a
    comment looked like a value's."""
    last = closed - 1 - _is(tokens, closed - 1, "punct", ",")
    if not (last > opened and tokens[last][0] in ("string", "template") and (
            last - 1 == opened or _is(tokens, last - 1, "punct", ","))):
        return False
    return tokens[last][0] == "string" or not _SUBSTITUTION.search(content[tokens[last][2]:tokens[last][3]])


def static_reasons(content, owned=frozenset(), path="designed.test.ts", listed=None, files=(), root=None):
    """design_static.static_reasons for a vitest file: the same codes in the same order, each followed by its names.

    does_not_parse: the text does not close a string, a template, a comment or a bracket (no parser reads
    it: what a compiler alone refuses shows when the file runs). no_test_function: no ``test`` or ``it``
    call that is sure to run (_tests: one marked skip, todo, skipIf, runIf or fails, or in a suite so
    marked, is none), with or without type arguments. no_assertion: no ``expect`` or ``assert``.
    forbidden_import: FORBIDDEN_IMPORTS, a
    URL, and an import, a ``require``, an ``importActual`` or an ``importMock`` of a name only a run knows.
    forbidden_call: FORBIDDEN_CALLS_TEXT (the calls by name, also with type arguments or under a name an
    import gives them, and what _scan refuses), and by the same rule Jest's other ways to replace a module
    or to run a test again (JEST_CALLS), a snapshot written to a file (SNAPSHOT_CALLS) and an inline
    snapshot that is written in any other way than called plainly with its value (INLINE_SNAPSHOTS, _scan,
    _valued). private_name: a name that starts
    with an underscore (a variable, a member, a key that is not quoted, a part of an imported path, an export
    an import or a ``require`` takes, also where it takes it by a string), but the lone ``_``,
    ``__dirname`` and ``__filename`` (_private).

    ``listed``: what the external contract fixes, where the job has one (graph_contract.es_names:
    ``path:export``). An export on that list is public whatever it is named: its reviewer is told so. So
    an import of it is no private name, nor is the name that import binds (_private_names), and a path
    that leads to a file the list names an export of is no private path, whatever its parts are named.
    The same holds for what a ``require`` takes by name, and for the path it loads.
    An import is laid to its file as the contract gate lays it (_target): by its path, among ``files``
    (the plan's source), and with ``root`` (the tree the file is designed for) by what the project's own
    files make of a name that is no path. Without ``root`` such a name leads nowhere, and what it imports
    stays private: the program a designer runs says so (report). (Before, the gate knew nothing of the
    list: a listed export that starts with an underscore, or lies below a directory so named, was refused
    in every form the designer was told of.)
    """
    record = es_modules.read(content, path)
    if not record["complete"]:
        opened = next(item for item in record["undecided"] if item["what"] in ("unterminated", "unbalanced"))
        return ["does_not_parse", "%s (line %d)" % (opened["what"], opened["line"])]
    named_calls = es_modules.calls(content, path)
    typed, written = _scan(content, path, record)
    calls = sorted(named_calls + typed, key=lambda call: call["start"])
    tokens = es_modules._Module(content, path).tokens
    aliases = _aliases(record, tokens)
    reasons, imports, called, privates = set(), [], [], []
    # A test with type arguments is a test (test.each<Row>(rows)(...)): the reader does not list its call. A
    # function or a method that is declared with type parameters under the name of one is none, as without them.
    if not _tests([call for call in calls if not call.get("declared")], sure=True):
        reasons.add("no_test_function")
    fixed = None if listed is None else set(listed)
    fixed_files = {name.rpartition(":")[0] for name in fixed or ()}
    project = es_imports.Project(root, es_imports._OnDisk(root, files)) if fixed and root is not None else None
    led = {}  # specifier -> the files it leads to, each as the contract names it

    def leads_to(specifier):
        if specifier not in led:
            led[specifier] = [es_modules.declared_by(file, files) or file
                              for file in _target(specifier, path, files, project)[0]] if fixed and specifier else []
        return led[specifier]

    def stated(specifier, name):
        return bool(leads_to(specifier)) and all(file + ":" + name in fixed for file in leads_to(specifier))
    if not any(_parts(call["name"])[0] in ASSERTIONS for call in calls):
        reasons.add("no_assertion")
    loaded = [(item["specifier"], item["line"]) for item in record["imports"]]
    loaded += [(call["first"], call["line"]) for call in calls if _parts(call["name"])[-1] in LOADING_CALLS]
    for specifier, line in sorted(loaded, key=lambda item: item[1]):
        if specifier is None:
            imports.append("a name only a run knows (line %d)" % line)
            continue
        if refused_import(specifier, owned):
            imports.append(specifier)
        if any(_private(part, True) for part in specifier.split("/")) and not (
                leads_to(specifier) and all(file in fixed_files for file in leads_to(specifier))):
            privates.append(specifier)
    for call in calls:
        parts = _parts(call["name"])
        # ``x.require.call(x, ...)`` and ``f.constructor.bind(f)`` call what may not be called, by another road.
        for parts in [parts] + ([parts[:-1]] if len(parts) > 1 and parts[-1] in INDIRECT else []):
            stands_for = aliases.get(parts[0]) if len(parts) == 1 else None  # the name an import gave it
            if (parts[-1] in REFUSED_CALLS or parts == ["Reflect", "set"]
                    or len(parts) > 1 and parts[-1] in FORBIDDEN_MEMBERS
                    or parts[-1] in FORBIDDEN_GLOBALS and all(part in GLOBAL_OBJECTS for part in parts[:-1])
                    or stands_for in REFUSED_CALLS or stands_for in FORBIDDEN_GLOBALS):
                called.append(call["name"].replace("()", ""))
                break
    called += written
    privates += _private_names(content, path, record, stated)
    named = {"forbidden_import": ("imports: ", imports), "forbidden_call": ("calls: ", called),
             "private_name": ("names: ", privates)}
    reasons |= {code for code, (_, names) in named.items() if names}
    listed = []
    for code in sorted(reasons):
        listed.append(code)
        if code in named:
            listed.append(named[code][0] + ", ".join(
                name[:MAX_NAME] for name in list(dict.fromkeys(named[code][1]))[:MAX_NAMED]))
    return listed


# The head the program has in a workspace, in the place of this module's own.
PROGRAM_HEAD = ('"""The rules a designed vitest or Jest file obeys before it runs, as a program for its designer.\n\n'
                "    python3 " + SCRIPT + " <directory>/<file> ...\n\n"
                "<directory> is the payload's directory, where this leaf's files are written (" + SETTINGS + " names it).\n"
                "It prints what the harness would refuse each file for before it runs it, and runs none of them.\n"
                "What it prints is no verdict: the harness applies the rules itself to the files an answer lists.\n"
                '"""\n')


def script():
    """The program the harness writes at SCRIPT in the workspace of a designer of vitest or Jest files: the text of
    this module with PROGRAM_HEAD in the place of its head. OSError where the installation gives no source
    to read.

    The module's head says, for whoever maintains these rules, what they do not see, with the forms that
    pass. A session that is held to the rules is not handed that list with them. Every statement after the
    head is the module's own, so the program applies the rules as the harness does."""
    import ast
    import inspect
    source = inspect.getsource(sys.modules[__name__])
    head = ast.parse(source).body[0]
    return PROGRAM_HEAD + "".join(source.splitlines(True)[head.end_lineno:])


def reader():
    """The text of the reader these rules read a file with: what the harness writes at READER, beside the
    program. OSError where the installation gives no source to read."""
    import inspect
    return inspect.getsource(es_modules)


def settings(directory, pattern, owned=frozenset(), contract=None, files=(), ending=None, benchmark=None):
    """What the program is told of the project, as the text of SETTINGS: the ``directory`` a leaf's files
    are written in, the ``pattern`` of a designed file's own name (that of the design's form: a vitest
    file's, or a Jest file's), and the project's
    ``owned`` package names, which are no forbidden import. For a job on a graph-contract manifest also
    ``contract``, the file of the workspace that lists what the external contract fixes (``path:export``,
    one a line), and ``files``, the plan's source files: what an import that is written by its path is
    laid to, as the harness lays it. ``ending``: how the name of a file of that form ends (``.test.js``),
    for what the program says of a file that is named otherwise; without it, a vitest file's.
    ``benchmark``: the pattern of a benchmark file's own name, for a leaf that is asked for benchmark files
    of ES modules; the program holds a file so named to what these rules say of a benchmark file (report)."""
    return json.dumps({"directory": directory, "pattern": pattern, "owned": sorted(owned),
                       **({"ending": ending} if ending else {}),
                       **({"benchmark": benchmark} if benchmark else {}),
                       **({"contract": contract, "files": sorted(files)} if contract else {})}, indent=1) + "\n"


def _unplaced(content, path):
    """The names that are no path by which a file imports a private name, or that have a private part
    themselves (_private): what the program, which has nothing to lay such a name to a file with, refuses
    whether or not the contract lists what it leads to."""
    found, tokens = [], es_modules._Module(content, path).tokens
    loads = [(item["specifier"], item["line"], [name["name"] for name in item["names"]] + (
        _required(tokens, item) or [] if item["form"] == "require" else [])) for item in es_modules.read(content, path)["imports"]]
    # And what a loading call of vitest or Jest loads, whose path the rule on private names reads as well.
    loads += [(call["first"], call["line"], []) for call in _calls(content, path) if _parts(call["name"])[-1] in LOADING_CALLS]
    for specifier, _, names in sorted(loads, key=lambda item: item[1]):
        if specifier and not es_modules.is_relative(specifier) and not specifier.startswith("/") and (
                any(name is not None and _private(name) for name in names)
                or any(_private(part, True) for part in specifier.split("/"))):
            found.append(specifier)
    return list(dict.fromkeys(found))


def report(path, directory=None, pattern=None, owned=frozenset(), root=None, listed=None, files=(), ending=None,
           benchmark=None):
    """What the rules before a run say of the vitest or Jest file at ``path``: (whether nothing refuses it, the
    lines that say so). ``directory`` is the one its leaf's files are written in, ``pattern`` that of
    its own name and ``ending`` how such a name ends (a vitest file's where it is not given), where they
    are known; a path is read from ``root`` (the workspace), however it is
    written and wherever the program is run. ``owned``: the project's own package names. ``listed`` and
    ``files`` (what the external contract fixes and the plan's source files, where the job has a
    contract and its list could be read): an export on the list, and the path of a file the list names,
    are then no private names (static_reasons). A private name that an import takes by a name that is no
    path, and such a name with a private part, is refused here whatever the list says, and a line says
    that the harness may read it otherwise.

    ``benchmark``: the pattern of a benchmark file's own name, where the leaf's benchmark files are ES modules
    (settings). A file so named is held to its place and to these rules as the harness holds a benchmark file
    to them (es_benchmarks' gate): it holds no test and asserts nothing, so the two codes that ask for them do
    not apply, and the contract's list is not read for it. A last line names what the harness holds such a
    file to besides, which this program does not have. A name that is such a file's but for its letters or
    its suffix is told how a benchmark file is named, and not that it is a test file under a wrong name."""
    name = path if root is None else os.path.relpath(os.path.abspath(path), root)
    name = name.replace(os.sep, "/")
    while name.startswith("./"):
        name = name[2:]
    base = name.rpartition("/")[2]
    timed = bool(benchmark and re.match(benchmark + r"\Z", base))
    if benchmark and not timed and re.match(benchmark.replace("[a-z0-9_]+", ".+").rpartition("\\.")[0] + r"\.\w+\Z", base):
        return False, ["invalid_path: a benchmark file of this design is named %s, with lowercase letters, digits and "
                       "underscores in <name>" % benchmark.replace("[a-z0-9_]+", "<name>").replace("\\", "")]
    if not is_es(name) or not timed and pattern and not re.match(pattern + r"\Z", base):
        return False, ["invalid_path: a designed file is named <name>%s, with lowercase letters, digits and "
                       "underscores before %s" % ((ending or ".test.ts",) * 2)]
    if directory and (not name.startswith(directory) or "/" in name[len(directory):]):
        return False, ["invalid_path: write the file directly in " + directory]
    try:
        with open(path, "rb") as stream:
            data = stream.read(MAX_CONTENT_BYTES + 1)
        if len(data) > MAX_CONTENT_BYTES:
            return False, ["too_large: a file holds at most %d bytes" % MAX_CONTENT_BYTES]
        content = data.decode("utf-8")
    except (OSError, ValueError) as error:
        return False, ["unreadable: " + type(error).__name__]
    lines = []
    if timed:  # a benchmark file, as the harness reads one: without the contract's list
        listed, files = None, ()
    reasons = static_reasons(content, owned, name, listed, files)
    if timed:  # it holds no test and asserts nothing
        reasons = [item for item in reasons if item not in ("no_test_function", "no_assertion")]
    for item in reasons:  # a code, and after some codes the names it is about
        if re.match(r"[a-z_]+\Z", item) or not lines:
            lines.append(item)
        else:
            lines[-1] += ": " + item
    unplaced = _unplaced(content, name) if listed is not None and "private_name" in reasons else []
    if unplaced:
        lines.append("(not decided here: " + ", ".join(repr(item)[:MAX_NAME] for item in unplaced[:MAX_NAMED])
                     + " is no path. Where it is the project's own name, a name of its package.json's imports or an "
                     "alias of its tsconfig.json, the harness reads it as the file it leads to and lets pass what the "
                     "contract lists there; this program cannot, so import what starts with an underscore, or lies "
                     "below a directory so named, by the path of its file)")
    if timed:
        lines.append("(not checked here, of a benchmark file: that it exports a bench_ function and how many it may "
                     "hold, the form of its bench_ and setup_ functions, the comment above each bench_ function, the "
                     "claim each measures where the payload gives claims, and that it defines no test and takes "
                     "nothing else from the test runner)")
    return not reasons, lines


def main(arguments=None):
    """Print what the rules before a run say of the files named on the command line; 0 when none is refused.
    A file that is named as a benchmark file of the leaf is held to what these rules say of such a file (report)."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if not arguments:
        print("usage: python3 %s FILE ...   (the designed files to check, by their paths in this workspace)" % SCRIPT)
        return 2
    found = {}
    try:
        with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(SETTINGS)),
                     encoding="utf-8") as stream:
            found = json.load(stream)
    except (OSError, ValueError):
        pass  # run somewhere else: the rules that need nothing of the project still hold
    found = found if isinstance(found, dict) else {}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the workspace this program lies in
    # What the external contract fixes, where the job has one: without its list every private name is refused.
    listed = None
    if isinstance(found.get("contract"), str):
        try:
            with io.open(os.path.join(root, found["contract"]), encoding="utf-8") as stream:
                listed = set(line.strip() for line in stream if line.strip())
        except (OSError, ValueError):
            # Said once, so that a refusal of a listed name is not taken for the harness's.
            print("(no list of the contract was read: a listed name is refused here as well)")
    files = frozenset(item for item in found.get("files") or () if isinstance(item, str))
    # How a benchmark file of this leaf is named, where the job asks the leaf for such files. One is no test
    # file: by the rules of a test file its name alone would be refused, and it holds no test (report).
    timed = found.get("benchmark") if isinstance(found.get("benchmark"), str) else None
    refused = 0
    for path in arguments:
        passes, lines = report(path, found.get("directory"), found.get("pattern"), frozenset(found.get("owned") or ()),
                               root, listed, files, found.get("ending") if isinstance(found.get("ending"), str) else None,
                               timed)
        refused += not passes
        print(path + ": " + ("passes the rules before a run" if passes else "REFUSED before it would run"))
        for line in lines:
            print("    " + line)
    print("These are the rules the harness applies to a file before it runs it; it applies them itself to what "
          "you answer with. They say nothing of what only a run shows (passing on the original, repeating, the "
          "time, the knockout of the leaf), and nothing of which exports of the project an external contract "
          "lets a file import.")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
