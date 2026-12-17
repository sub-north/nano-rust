# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of an ES module: every function of a JavaScript or TypeScript file throws when it is called.

A knockout asks whether a test notices that a leaf's code is gone (leaf_test_validity). A Python file
is rewritten through its syntax tree. nanolize has no parser of JavaScript or TypeScript and takes
none, so here a file's text stays as it is and this is added to it:

- where the body of a function of the leaf starts, a call that throws KNOCKED, the error a knocked
  Python function raises. A block gets it as its first statement (after the ``"use ..."`` directives
  that must stand first), and an arrow whose body is an expression gets it in front of that
  expression, ``(call(), (expression))``: a block for a block, an expression for an expression;
- in every ES module of the project's own source, the leaf's and the others, and in the test files the
  retained checks name (``mark``): a call in front of its first statement and one at its end, which say
  that the module's top level has begun and has ended (in one object of the global scope, so that the
  files of one program share it);
- at the end of each such file, the functions that are called, behind a comment that turns a linter
  off from the first added call on (a check that lints before it tests is not failed by what is added).

The call in a function throws unless the top level of a module of the project is running: a module
that has begun and not ended, **and** whose file is on the call's stack. A module whose top level threw
never ends; it is on no later stack, so it lets nothing through afterwards. What a
module runs of the leaf while it is loaded (a table it builds, a class it instantiates, a default it
computes), in the leaf's own file or in any other of the project, runs as written, so importing the
project still works and a test that never calls a function of the leaf still passes; called by a test,
a test's helper or anything else that is no module of the project, every function throws, the ones a
load ran too. The file that is the program's entry is not counted: its top level is the program's run
and no import. It is known as Node knows it for a CommonJS file (``require.main``), and else by the
name the program was started with: the file with or without its extension, or its directory where it
is the directory's index, read as the file a link leads to where Node can be asked for it and the
name leads to a file (a name that cannot be resolved is taken as it stands, and takes back nothing
that was recognised before; an ES
module that is a package's ``main`` and is started as ``node .`` from another directory than its own
is not recognised, nor is one started through a link on a Node before 20.16). A program that another
module loads (a launcher that imports it, as ``vite-node`` or a ``bin`` file does) is no entry: it is
a module that is being loaded, what its top level runs of the leaf runs as written, and a check that
runs the program so does not notice the leaf. A CommonJS file that ends with a ``return`` of its
top level says there that it has ended. The stack is read whole, and a path in it is read decoded (a
file URL writes a space as ``%20``). This is the rule of the guarded Python knockout
(leaf_test_validity._Knockout), kept by the files themselves instead of read from the stack.

What each form gets:

- a function, a method, a getter, a setter, an arrow with a block: throws when it is called;
- a constructor: throws when the class is instantiated; the call stands behind the constructor's
  ``super(...)`` where it has one (an older TypeScript refuses a statement in front of it);
- an ``async`` function: returns a promise that is rejected with the error;
- a generator: throws when its first value is asked for, as a Python generator does;
- a function inside a function: its own call, so what a loading module made and handed out throws too;
- a function without a name of its own, where the reader can place it as something a module defines:
  a member of an object literal (a method, a getter, and in a file without types a function that is a
  property's value), a member of a class with a computed name, a function assigned to something
  (``module.exports = function``), and a function that is the first argument of a call whose result
  is kept (``memo((props) => ...)``, ``wrap(function ...)``). Any other one that stands outside every
  replaced body (a callback a module registers while it loads) is named and not replaced. A
  JavaScript file that holds types, as a file of Flow does (es_modules.flow: it says ``@flow``, or
  the reader meets a type in it), is a file with types, as one of TypeScript's suffixes is;
- an overload signature, a declaration without a body (``declare``, an abstract method), and a place
  of the structure index at which no body is found: nothing is replaced;
- in a file the leaf shares with another capability (``only``): the functions of the exports a graph
  contract assigns to the leaf (the function an export is, the methods of a class it is, and what
  they define), and nothing else of the file;
- a file the reader could not read to its end (es_modules: not ``complete``), that is no UTF-8, or whose
  rewritten text the reader does not read as it read the original: no function of it is replaced.

Everything that is left is named (``unreplaced``), for the record of a check that passed.

No line is added before the end of a file, so the lines of the original are the lines of a stack trace,
and a file's first comments and directives stay first. The added code is JavaScript that a TypeScript
compiler accepts under ``strict`` without Node's types: a project that builds or type-checks before it
tests is not broken by it.

There is one way to knock an ES module out. Python has a second, plain one for the leaves its guard
fails on (the guard reads the interpreter's stack, which can be refused, and lets a test's own top
level through). Neither happens to a count the files keep, so where a leaf is knocked out once more
the plain way, its ES modules are as they were in the first run.

With a structure index the functions of a file are the index's and, beside them, the ones the reader
places and the index does not list; a callback is named as it is without an index. A place of the index
is taken only where the reader itself finds a function there: one that starts at the place, or whose
body is the body that is read from the place. Every other place is left and named, never read as a
function because the index says it is one (_indexed): a statement, the type of a parameter, a property
of a type.

Not reached, and what a reader of a record has to know:

- in a file with types, an arrow that is a property's value in an object the reader cannot tell from a
  type, where the index does not list it;
- a check whose assertions run while a module of the project is loaded (a program that a module starts
  when it is imported, a worker thread's entry), which passes;
- a test that only expects some error (``expect(run).toThrow()``, ``assert.throws(run)`` without a
  type or a message) passes with the leaf knocked out, since the knockout throws one: a check made of
  such cases alone is reported as one that does not notice the leaf;
- a constructor whose ``super(...)`` stands in two branches gets the call behind the first alone, and
  the other branch runs as written;
- compiled output: where a check runs what a build made of these files (a ``dist`` directory), the
  paths of the marks are the sources' and the stack's are the output's, so what a module runs of the
  leaf while it loads throws there, and such a check loses its import.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import re

from . import ecosystems, es_modules

KNOCKED = "nanolize knockout"  # what a knocked-out function throws (leaf_test_validity.KNOCKED)
NO_CASES = "no_cases"  # a killed pair's ``report``: the original's report held cases, the knocked run's held none
UNREAD, UNWRITTEN, UNDECIDED = "unread", "unwritten", "undecided"  # why a file, or a place, was left as it is
MAX_UNREPLACED = 12  # names, in a pair's record, of what a knockout left as it is in the leaf's ES modules
# The directives a block may start with: they must stay its first statements.
_DIRECTIVES = re.compile(r"""(?:\s*(?:"use [^"\\\n]*"|'use [^'\\\n]*')[ \t]*(?:;|(?=\r?\n|\})))+""")
# What stands before a file's first statement and stays there: a byte order mark, the line that names the
# program's interpreter, comments (a compiler's own among them) and directives.
_LEAD = re.compile(r"""﻿?(?:#![^\n]*)?(?:\s+|//[^\n]*|/\*.*?\*/|(?:"use [^"\\\n]*"|'use [^'\\\n]*')[ \t]*(?:;|(?=\r?\n)))*""",
                   re.S)
# The end of a marked file. The modules of the project whose top level has begun and not ended are kept by
# their paths in one object of the global scope; the program's entry is not among them. ``Object(globalThis)``
# is that scope as a value a TypeScript compiler does not check: a project without Node's types has no
# name ``process``.
_LOAD = (
    "\n;{load}(-1);\nfunction {load}(step = 1) {{ try {{ var all = Object(globalThis), state = all.__nanolize_knockout || "
    "(all.__nanolize_knockout = {{ open: {{}} }}); if (step < 0) {{ delete state.open[{name}]; return; }} var main = false; "
    "try {{ main = eval(\"typeof require === 'function' && typeof module === 'object' && require.main === module\") === true; }} "
    "catch (error) {{ main = false; }} var entry = all.process && all.process.argv ? all.process.argv[1] : null; "
    "try {{ if (typeof entry === \"string\" && all.process.getBuiltinModule) {{ entry = "
    "String(all.process.getBuiltinModule(\"fs\").realpathSync(entry)); }} }} catch (error) {{ entry = String(entry); }} "
    "if (!main && typeof entry === \"string\") {{ entry = entry.split(\"\\\\\").join(\"/\"); var named = {named}; "
    "for (var index = 0; index < named.length; index += 1) {{ if (entry.slice(-named[index].length) === named[index]) "
    "{{ main = true; }} }} if ({root} && entry === String(all.process.cwd()).split(\"\\\\\").join(\"/\")) {{ main = true; }} }} "
    "if (!main) {{ state.open[{name}] = true; }} }} catch (error) {{ return; }} }}\n")
# And of a knocked one: what a function of the leaf calls first. It returns where a module that has begun
# and not ended is on the stack, read whole and with the paths of its file URLs decoded, and throws otherwise.
_CALL = (
    "function {call}() {{ try {{ var all = Object(globalThis), state = all.__nanolize_knockout, open = state ? "
    "Object.keys(state.open) : []; if (open.length) {{ var limit = all.Error.stackTraceLimit; all.Error.stackTraceLimit "
    "= Infinity; var stack = String(new all.Error().stack).split(\"\\\\\").join(\"/\"); all.Error.stackTraceLimit = limit; "
    "try {{ stack += all.decodeURI(stack); }} catch (error) {{ limit = 0; }} "
    "for (var index = 0; index < open.length; index += 1) {{ if (stack.indexOf(open[index]) !== -1) {{ return; }} }} }} }} "
    "catch (error) {{ all = null; }} throw new Error({marker}); }}\n")
LINT_OFF = "/* eslint-disable */ "  # in front of the first added call: a linter reads nothing of the file from there on
# Words that stand where a member's name or a call's name could: no member, no call that keeps a function.
_WORDS = frozenset("if for while switch catch with do else return typeof function new delete void throw await yield super "
                   "import case in of instanceof extends keyof infer as is satisfies readonly unique asserts".split())
_KEEPS = ("=", ":", "default", "return", "(", ",", "=>")  # in front of a call whose result is kept
_STATEMENTS = ("if", "for", "while", "switch", "catch", "with", "await")  # a block behind their bracket is no function's
TYPED = (".ts", ".tsx", ".mts", ".cts")
_ORDER = {UNREAD: 0, UNWRITTEN: 0, UNDECIDED: 1, "member": 1}


def is_source(path):
    """Whether ``path`` is a file whose functions this module replaces: source of the Node ecosystem,
    and no declaration file."""
    return ecosystems.is_source(path, ecosystems.NODE)


def among(names):
    """Whether one of ``names`` (the files a knockout rewrites) is such a file."""
    return any(is_source(name) for name in names)


def _listed(record):
    return sorted((function["qualified"], function["body"]) for function in record["functions"])


def _names(path):
    mark = hashlib.sha256(path.encode()).hexdigest()[:8]  # two files of one scope share no name
    return "__nanolize_knocked_" + mark, "__nanolize_load_" + mark


def _marked(text, path, edits=(), call=None):
    """``text`` with ``edits`` ([(offset, what is put there)]) and the marks of a module of the project: the
    call in front of its first statement and what stands at its end, with the function ``call`` of a
    knocked file."""
    name, load = _names(path)
    pieces, last = [], 0
    for offset, added in sorted([(_LEAD.match(text).end(), LINT_OFF + load + "(); "), *edits], key=lambda edit: edit[0]):
        pieces += [text[last:offset], added]
        last = offset
    # How the program's entry may be named where this file is it: with its extension, without it, and by its
    # directory where it is the directory's index (the root's is the directory Node was started in).
    stem, _, base = path.rpartition("/")
    named = ["/" + path, "/" + path.rsplit(".", 1)[0], *(["/" + stem] if base.startswith("index.") and stem else [])]
    end = _LOAD.format(load=load, name=json.dumps("/" + path), named=json.dumps(named),
                       root="true" if base.startswith("index.") and not stem else "false")
    return "".join(pieces) + text[last:] + end + (_CALL.format(call=name, marker=json.dumps(KNOCKED)) if call else "")


_EARLY = re.compile(r"^(?:if\b[^\n]*\)\s*)?(?:\{\s*)?return\b", re.M)  # a line that may end a CommonJS module early
UNTYPED = (".js", ".cjs")  # where a module may end with a ``return`` of its own


def _named_return(module, j):
    """Whether the ``return`` at token j is a name and no statement: a member of an object, of a class or of
    a type that is called so (``return: value``, ``return?: Type``, ``return() {``, ``return(): Type``), as
    an iterator has one."""
    after = module.close.get(j + 1) if module.P(j + 1, "(") else None
    return module.P(j + 1, ":", "?", "=") or after is not None and module.P(after + 1, "{", ":")


def _returns(module, bodies, load):
    """[(offset, what is put there)] for the ``return`` statements of a CommonJS module's own top level
    (outside every function body of ``bodies``, [(start, end)]): each also says, by a call of ``load``,
    that the module has ended, so that a module that returns early is not left open."""
    edits = []
    for j in range(module.size):
        if module.N(j, "return") and not module.P(j - 1, ".", "?.") and not _named_return(module, j) and not any(
                start <= module.tokens[j][2] < end for start, end in bodies):
            value = j + 1 < module.size and not module.P(j + 1, ";", "}") and not module.tokens[j + 1][4]
            edits.append((module.tokens[j][3], " " + load + "(-1)" + ("," if value else "")))
    return edits


def _bodies(module, record):
    """(start, end) of every block that may be a function's body in the reader's ``module``, for _returns:
    by the reading of a file without types, whatever the file holds. The reading of a file with types
    leaves out an arrow that may be a type (one that is called where it stands, one of a list); such an
    arrow has a body all the same, and a ``return`` in it ends no module. So has a method that is called
    by a word of the language (``return() {``, ``delete(key) {``), which _unnamed does not place."""
    found = [(function["body_start"], function["body_end"]) for function in record["functions"] if function["body"] == "block"]
    for j, _ in _unnamed(module, False):
        body = _found(module, j)
        if body is not None and body["body"] == "block":
            found.append((body["body_start"], body["body_end"]))
    for j in range(1, module.size):
        block = module.close[j] + 1 if module.P(j, "(") and j in module.close else None
        if block in module.close and module.P(block, "{") and module.N(j - 1, *_WORDS) and not module.N(j - 1, *_STATEMENTS):
            found.append((module.tokens[block][2], module.tokens[module.close[block]][3]))
    return found


def mark(text, path):
    """The text of the ES module ``text`` (the file ``path`` of its tree) as a module of the project
    beside a knocked leaf: while its top level runs, the functions of the leaf run as written.
    The calls stand in front of its first statement and at its end, and in a CommonJS file that
    may return early (the only reason such a file is read) at its top level's ``return``."""
    edits = []
    if path.endswith(UNTYPED) and _EARLY.search(text):
        module = es_modules._Module(text, path)
        record = es_modules._Module(text, path).read()
        if record["complete"]:
            edits = _returns(module, _bodies(module, record), _names(path)[1])
    return _marked(text, path, edits)


def _found(module, j):
    """The body of the function or member that starts at token j of the reader's ``module``, as a function
    of es_modules.read has it ({body, body_start, body_end}), or None."""
    shape = module._shape(j)
    found = shape[2] if shape else module._member(j)
    if found is None:
        return None
    form, body, last = found
    return {"body": form, "body_start": None if body is None else module.tokens[body][2],
            "body_end": None if body is None else module.tokens[last][3]}


def _alias(module, j):
    """Whether the ``=`` at token j is a type alias's (``type Name<T = void> = ...``): what follows it is a
    type. A ``=`` inside the alias's own ``<...>`` is a default of a type parameter, and is passed over."""
    depth = 0
    for k in range(j - 1, max(j - 80, -1), -1):
        if module.P(k, ">"):
            depth += 1
        elif module.P(k, "<"):
            depth -= 1
        elif depth <= 0 and module.P(k, ";", "{", "}", "="):
            return False
        elif depth <= 0 and module.N(k, "type"):
            return True
    return False


def _unnamed(module, typed):
    """(token, what) of the places at which a function without a name of its own may start, in the
    order of the text: what = "member" (of an object literal; "value" where a function that is a
    property's value may be replaced there too), "kept" (a function assigned to something, or the
    first argument of a call whose result is kept), or "loose" (any other function expression or
    arrow: a callback). In a file with types (``typed``) an arrow may be a type, and a type is no
    function: one that is a property's value counts only in an object that is itself a value (after
    ``=`` of no type alias, ``(``, ``return`` or ``default``), and a callback counts only as the
    argument of a call, after ``return`` or after the ``=`` of no type alias (not in a parameter's
    type, a type alias, a union, a tuple or a list of type arguments)."""
    opened, parent, inside = {close: start for start, close in module.close.items()}, {}, []
    for j in range(module.size):
        while inside and module.close[inside[-1]] < j:
            inside.pop()
        parent[j] = inside[-1] if inside else None
        if j in module.close:
            inside.append(j)
        if module.P(j - 1, "{", ",") and not module.P(j, "{", "}", ",", "(", ")") and module.word(j) not in _WORDS:
            brace = parent[j]
            value = not typed or brace is not None and module.P(brace, "{") and (
                module.P(brace - 1, "(") or module.N(brace - 1, "return", "default")
                or module.P(brace - 1, "=") and not _alias(module, brace - 1))
            yield j, "value" if value else "member"
        if module.N(j, "function"):
            first = j - 1 if module.N(j - 1, "async") else j
        elif module.P(j, "=>"):
            first = j - 1 if module.kind(j - 1) == "name" else opened.get(j - 1) if module.P(j - 1, ")") else None
            if first is None:
                continue
            first -= bool(module.N(first - 1, "async"))
        else:
            continue
        before, plain = first - 1, module.N(j, "function") or not typed
        argument = module.P(before, "(") and module.kind(before - 1) == "name" and module.word(before - 1) not in _WORDS
        if argument and (module.P(before - 2, *_KEEPS) or module.N(before - 2, *_KEEPS)):
            yield first, "kept"
        elif module.P(before, "=") and plain:
            yield first, "kept"
        elif plain or module.N(before, "return") or module.P(before, "=") and not _alias(module, before):
            yield first, "loose"
        elif module.P(before, "(", ","):
            # In a file with types: an argument of a call, and no parameter's type. The bracket around it is a
            # call's (a name or a closing bracket stands before it, and no body, type or arrow behind it).
            around = parent[first]
            call = around is not None and module.P(around, "(") and (
                module.kind(around - 1) == "name" and module.word(around - 1) not in _WORDS or module.P(around - 1, ")", "]"))
            if call and (before == around or module.P(before, ",")) and not module.P(module.close[around] + 1, "{", ":", "=>"):
                yield first, "loose"


_STATEMENT = frozenset("export import const let var function class type interface enum declare return if for while "
                       "switch try throw do namespace module abstract async".split())  # a word a statement begins with


def _cut(module, k):
    """Whether the token k, at which the reader ended an arrow's expression body, is a comma inside the
    ``<...>`` of a type (``value as Record<A, B>`` read to its comma, the type arguments of a name that no
    call follows): behind it, before the statement ends, a ``>`` closes what nothing behind the comma
    opened, and no value follows that ``>`` (a separator, a closing bracket, the file's end, a statement's
    first word on a new line, or a template, which a tag's type arguments stand before). A comparison
    (``a, b > c``) has a value there."""
    if not module.P(k, ","):
        return False
    depth, j = 0, k + 1
    while j < module.size:
        kind, value = module.tokens[j][0], module.tokens[j][1]
        if kind == "punct" and value in ("(", "[", "{"):
            if j not in module.close:
                return False
            j = module.close[j] + 1
            continue
        if kind == "punct" and value in (";", ")", "]", "}"):
            return False
        if kind == "punct" and value == "<":
            depth += 1
        elif kind == "punct" and value and set(value) == {">"}:
            depth -= len(value)
            if depth < 0:
                return (j + 1 >= module.size or module.P(j + 1, ";", ",", ")", "]", "}") or module.kind(j + 1) == "template"
                        or module.tokens[j + 1][4] and module.kind(j + 1) == "name" and module.tokens[j + 1][1] in _STATEMENT)
        j += 1
    return False


MAX_BACK = 400  # tokens that are looked back over from an arrow's body for what it stands in (_stands_in)


def _stands_in(module, opened, body):
    """What the expression whose first token is ``body`` stands in that makes it a type and no value:
    "declare" for a statement that begins with ``declare`` (``declare export default (a: A) => B``: the
    arrow is the declared type), "angle" for a ``<...>`` that opens before it and closes behind where it
    begins (the bound of a type parameter, ``method<F: (a: A) => B>(...)``; a type argument), else None.
    Read backwards from the body over what is closed, to the bracket the statement stands in, its ``;``
    or its own first token: the first of a line that the line before does not go on to (as the reader
    ends an expression). Before, the reading went on over the statements above, and an arrow behind a
    ``declare global {...}`` block or a ``declare`` line without a semicolon was taken for a declared type."""
    k, least = body - 1, max(body - MAX_BACK, 0)
    while k >= least:
        kind, value = module.tokens[k][0], module.tokens[k][1]
        if kind == "punct" and value in (")", "]", "}"):
            if k not in opened:
                return None
            k = opened[k]
            kind, value = "group", None  # what was closed is one value of the statement
        elif kind == "punct" and value in ("(", "[", "{", ";"):
            return None
        if kind == "punct" and value == "<":
            after = module._angle(k)
            if after is not None and after > body:
                return "angle"
        if k == 0 or module.P(k - 1, ";") or module.tokens[k][4] and module._ends(k - 1) and not module._continues(k):
            return "declare" if kind == "name" and value == "declare" else None  # the statement begins here
        k -= 1
    return None


def _begins(module, opened, k):
    """The first token of the statement that the token k stands in, at k's own level of brackets: read
    backwards over what is closed, to the bracket the statement stands in, its ``;`` or the first token of
    a line that the line before does not go on to (as _stands_in reads)."""
    least = max(k - MAX_BACK, 0)
    while k > least:
        if module.P(k - 1, ";", "(", "[", "{") or module.tokens[k][4] and module._ends(k - 1) and not module._continues(k):
            return k
        k = opened.get(k - 1, k - 1) if module.P(k - 1, ")", "]", "}") else k - 1
    return k


def _in_type(module, opened, parent, j):
    """Whether the token j stands in a type: its own statement, or the statement of one of the brackets
    around it (``parent``: the bracket each token stands in), declares a type alias or an interface, or only
    declares (``declare``). No value stands there. (A member that is called ``type`` or ``declare`` has a
    colon behind it and begins no such statement.)"""
    around = j
    while around is not None:
        k = _begins(module, opened, around)
        k += module.N(k, "export")
        if module.N(k, "declare", "interface") and module.kind(k + 1) == "name":
            return True
        k += module.N(k, "opaque")
        if module.N(k, "type") and module.kind(k + 1) == "name" and module.P(k + 2, "=", "<"):
            return True
        around = parent[around]
    return False


def _indexed(module, places, reads, typed):
    """The functions of a file as its structure index places them, [(name, the function as _found has one,
    its first token or None)] in the order of the places: what ``knock`` takes for ``places``.

    The index says where a function or a method starts; what a function is, and where its body is, the
    reader says. A place is taken only where the reader itself finds a function (``reads``: {first token:
    its function}, every function the reader lists or places without an index): one that starts at the
    place, or one whose body is the body read from the place (an index may place a function at its name,
    behind ``export`` or ``async``). A place is never read as a function because the index lists it. What
    an index lists that is none, each of which left a file that no longer parsed or a program that no
    longer did what it did (measured with the indexes of two projects):

    - a member of a class that is written with its type (``name: (a: A) => void = (a) => {...}``) reads
      from its name as an arrow that begins in the type, whose expression is ``void = (a) => {...}``: the
      reader's own reading of the member is the body;
    - a property whose type is a function type (``release?: () => Promise<void>``), in a type alias, an
      interface, the type of a parameter (``subscribe: (() => void) => () => void,`` in a list of
      parameters), reads as an arrow whose expression is the type it returns;
    - a statement (``if (cond) {`` listed as a function called ``if``; ``for``, ``switch``) reads as a
      method of that name, and its block as the body.

    A place that is not taken is named and nothing is written at it: with what is read there where that has
    no body (an overload, a declaration), as a declaration where its own statement, or the statement of a
    bracket around it, declares a type alias or an interface or only declares (no code stands there), and
    else as UNDECIDED."""
    opened, parent, inside = {close: start for start, close in module.close.items()}, [None] * module.size, []
    for j in range(module.size if typed else 0):
        while inside and module.close[inside[-1]] < j:
            inside.pop()
        parent[j] = inside[-1] if inside else None
        if j in module.close:
            inside.append(j)
    own = {}  # the bodies the reader itself finds, by what they span: (the function, its first token)
    for first, function in reads.items():
        if function["body"] in ("block", "expression"):
            own.setdefault((function["body"], function["body_start"], function["body_end"]), (function, first))
    indexed = []
    for line, column, name in sorted({tuple(place) for place in places}):
        j = bisect.bisect_left(module.starts, module.lines[line - 1] + column) if 1 <= line <= len(module.lines) else None
        if j is not None and not (j < module.size and module.starts[j] == module.lines[line - 1] + column):
            j = None
        if j is not None and j in reads:
            found = reads[j]
        else:
            found = _found(module, j) if j is not None else None
            if found is not None and found["body"] in ("block", "expression"):
                # The reader's own function of that body, from where the reader has it start: what stands before
                # the index's place (``async``, a modifier) is part of it.
                found, j = own.get((found["body"], found["body_start"], found["body_end"])) or (
                    {"body": "declaration"} if typed and _in_type(module, opened, parent, j) else None, j)
            found = found or {"body": UNDECIDED}
        indexed.append((name, found, j))
    return indexed


def knock(text, path, places=None, only=None):
    """The text of the ES module ``text`` (the file ``path`` of its tree) with every function knocked out:
    {"text", "bodies": how many bodies were given the call, "unreplaced": what was left, as
    ``path:name (why)`` or ``path (why)``, "replaced": the names of the functions that were given the
    call, as ``path:name``}. A text of which no body was replaced is returned as it is. In a file with
    types (TypeScript's suffixes, or a JavaScript file of Flow) an arrow that is not placed as a value is
    neither replaced nor named in "unreplaced": it may be a type, and the reading cannot tell.

    ``only``: the exports of the file that are the leaf's, where the leaf shares the file (a graph
    contract's "Export name of path"). Then the functions are those of these exports alone: the
    function a name is exported for (by the name it has in the file), the methods of a class it is
    exported for, and the functions they define. An export that the file passes on from another
    module, or that is no function and no class, has nothing to replace here and is named.

    ``places``: where the structure index of the tree says the file's functions and methods start,
    [(line, column, name)], lines from one and columns from zero. The functions are then the ones the
    index names, each taken only where the reader itself finds a function (_indexed; every other place is
    named and left), and beside them the ones the reader places and the index does not list. None: the
    tree has no index, and the functions are the ones the reader lists (es_modules.read) and, of those
    without a name of their own, the ones it can place as something the module defines (the module's text
    says which)."""
    reader = es_modules._Module(text, path)  # one reading for the record, one for the places: read() marks what it took
    record, module = reader.read(), es_modules._Module(text, path)
    if not record["complete"]:
        return {"text": text, "bodies": 0, "unreplaced": [path + " (" + UNREAD + ")"], "replaced": [], "reader": 0}
    starts, loose = [token[2] for token in module.tokens], []

    def token(offset):
        j = bisect.bisect_left(starts, offset)
        return j if j < module.size and starts[j] == offset else None

    def placed(line, column):
        j = token(module.lines[line - 1] + column) if 1 <= line <= len(module.lines) else None
        return _found(module, j) if j is not None else None
    # A file of Flow holds types under JavaScript's suffix: an arrow that is a member's type or a type alias is
    # no function there either, and a call written into it would leave a file that no longer parses.
    typed = path.endswith(TYPED) or es_modules.flow(text, path)
    functions = [(function["qualified"], function) for function in record["functions"]]
    # What the reader itself reads as a function, by the token it starts at: for the places of an index (_indexed).
    reads = {token(function["start"]): function for function in record["functions"]}
    # A member of a class with a computed name, which the reader does not list.
    for item in record["undecided"]:
        if item["what"] == "member":
            found = placed(item["line"], item["column"]) or {"body": "member"}
            functions.append(("line %d" % item["line"], found))
            if 1 <= item["line"] <= len(module.lines):
                reads.setdefault(token(module.lines[item["line"] - 1] + item["column"]), found)
    bodies = [(function["body_start"], function["body_end"]) for _, function in functions if function["body"] == "block"]
    for j, what in _unnamed(module, typed):
        found = _found(module, j)
        line = module._place(starts[j])[0]
        if found is None or found["body"] not in ("block", "expression"):
            continue
        if found["body"] == "block":
            bodies.append((found["body_start"], found["body_end"]))
        if what == "member" and "=>" in text[starts[j]:found["body_start"]]:
            continue  # ``name: (value) => ...`` where the object may be a type: a property's value, or a member's type
        reads.setdefault(j, found)
        if only is not None:
            continue
        if what == "loose":
            loose.append((found, line, "function" if module.N(j, "function", "async") else "arrow"))
        else:
            functions.append(("line %d" % line, found))
    indexed = None
    if places is not None:
        # The index names the functions of the file, and each of its places is taken only where the reader itself
        # finds a function. What the reader places beside them (a function the index does not list) is replaced as
        # well, and an overload or a declaration of the reader's is the index's to name.
        reads.pop(None, None)
        indexed = [(name, function) for name, function, _ in _indexed(module, places, reads, typed)]
        known = {(function["body"], function.get("body_start"), function.get("body_end")) for _, function in indexed}
        functions = indexed + [(name, function) for name, function in functions if function["body"] in ("block", "expression")
                               and (function["body"], function["body_start"], function["body_end"]) not in known]
    call, load = _names(path)
    edits, seen, left, replaced, spans = [], set(), [], [], []
    if only is not None:
        # The names the leaf's exports have in this file, and the functions under each of them.
        local = {export["local"] or export["name"]: export["name"] for export in record["exports"]
                 if export["name"] in only and export["from"] is None}
        functions = [(name, function) for name, function in functions
                     if any(name == own or name.startswith(own + "::") for own in local)]
        reached = {own for own in local for name, _ in functions if name == own or name.startswith(own + "::")}
        left += [(1, path + ":" + name + " (no function)") for name in sorted(only)
                 if name not in {local[own] for own in reached}]
    beside = 0  # the bodies the reader placed beside the index's
    opened = {close: start for start, close in module.close.items()}
    for number, (name, function) in enumerate(functions):
        form, start, end = function["body"], function.get("body_start"), function.get("body_end")
        if (form, start, end) in seen and (start is not None or indexed is None or number >= len(indexed)):
            continue  # one body under two names; a place of the index that has no body is named for itself
        seen.add((form, start, end))
        beside += indexed is not None and number >= len(indexed) and form in ("block", "expression")
        if form == "block" and text[start:start + 1] == "{":
            directives = _DIRECTIVES.match(text, start + 1)
            at = directives.end() if directives else start + 1
            if name.endswith("::constructor"):
                # Behind the constructor's own super(...), where it has one: nothing may stand in front of it.
                first, last = token(start), bisect.bisect_left(starts, end)
                found = next((j for j in range(first or 0, last) if module.N(j, "super") and module.P(j + 1, "(")
                              and j + 1 in module.close), None) if first is not None else None
                if found is not None:
                    closing = module.close[found + 1]
                    ended = module.P(closing + 1, ";")
                    if not ended and closing + 1 < module.size and not module.P(closing + 1, "}") and not (
                            module.tokens[closing + 1][4] and not module._continues(closing + 1)):
                        # ``super(e), (this.title = e), ...``: the call goes on as an expression, and a statement
                        # written behind it would stand inside that expression. Left as it was, and named.
                        left.append((_ORDER[UNDECIDED], path + ":" + name + " (" + UNDECIDED + ")"))
                        continue
                    at = module.tokens[closing + 1][3] if ended else module.tokens[closing][3]
                    edits.append((at, (" " if ended else "; ") + call + "();"))
                    replaced.append(path + ":" + name)
                    spans.append((start, end))
                    continue
            edits.append((at, " " + call + "();"))
        elif form == "expression":
            stands = _stands_in(module, opened, token(start)) if typed and token(start) is not None else None
            if stands == "declare":
                left.append((_ORDER.get("declaration", 2), path + ":" + name + " (declaration)"))  # a declared type
                continue
            if stands == "angle" or _cut(module, bisect.bisect_left(starts, end)):
                # The arrow stands in the ``<...>`` of a type (the bound of a type parameter), or the reader
                # ended its expression at a comma of a type's ``<...>``: a call written around what it took
                # would leave a file that no longer parses, and every check of the leaf would lose its
                # import. The place is left as it was and named.
                left.append((_ORDER[UNDECIDED], path + ":" + name + " (" + UNDECIDED + ")"))
                continue
            edits += [(start, "(" + call + "(), ("), (end, "))")]
        else:
            left.append((_ORDER.get(form, 2), path + ":" + name + " (" + form + ")"))
            continue
        replaced.append(path + ":" + name)
        spans.append((start, end))
    # A function without a name that was not replaced and stands in no replaced body: a callback of the module's own.
    left += [(2, "%s:line %d (%s)" % (path, line, what)) for found, line, what in loose
             if (found["body"], found["body_start"], found["body_end"]) not in seen
             and not any(start <= found["body_start"] < end for start, end in spans)]
    unreplaced = list(dict.fromkeys(item for _, item in sorted(left)))
    if not edits:
        return {"text": text, "bodies": 0, "unreplaced": unreplaced, "replaced": [], "reader": 0}
    if path.endswith(UNTYPED):
        # ``bodies`` holds what was taken for a function; the ``return`` of an arrow that was left alone in a
        # file with types, or of a method no function was read from, is no more the module's own.
        edits += _returns(module, bodies + _bodies(module, record), load)
    written = _marked(text, path, edits, call)
    # Read once more: what was added must leave every function where the reader found it.
    again = es_modules.read(written, path)
    if not again["complete"] or _listed(again) != sorted([*_listed(record), (call, "block"), (load, "block")]):
        return {"text": text, "bodies": 0, "unreplaced": [path + " (" + UNWRITTEN + ")"], "replaced": [], "reader": 0}
    return {"text": written, "bodies": len(replaced), "unreplaced": unreplaced, "replaced": sorted(set(replaced)),
            "reader": beside}


def _text(target):
    """The text of the file at ``target``, or None for one that is no UTF-8."""
    try:
        return target.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def _rewrite(target, path, change, left, done, places, kept, only, taken, mixed):
    """What rewrite does here and in es_slowdown with the file at ``target``: ``change(text)`` is knock's or
    slow's answer for its text, whose key ``left`` holds what was left (added to ``kept``) and whose key
    ``done`` the functions that were changed (added to ``taken``). Returns the number of changed bodies."""
    text = _text(target)
    found = change(text) if text is not None else {"bodies": 0, left: [path + " (" + UNREAD + ")"], done: [], "reader": 0}
    if mixed is not None and places is not None and found["reader"]:
        mixed.append(path)  # the index's functions, and beside them some that the reader alone placed
    if kept is not None:
        kept.extend(found[left])
    if taken is not None and only is not None:
        taken.extend(found[done])
    if found["bodies"]:
        target.write_bytes(found["text"].encode("utf-8"))  # bytes: the file's line ends stay what they are
    return found["bodies"]


def rewrite(target, path, places=None, unreplaced=None, only=None, replaced=None, mixed=None):
    """Knock out the ES module at ``target`` (the file ``path`` of its tree) where it lies, and say how
    many bodies were replaced. What was left is added to ``unreplaced``, and for a file of which the
    leaf's exports alone are knocked out (``only``: knock) the functions that were replaced to
    ``replaced``. A file that is no UTF-8 is left as it is and said so; one that cannot be read or
    written raises as reading and writing do."""
    return _rewrite(target, path, lambda text: knock(text, path, places, only), "unreplaced", "replaced",
                    places, unreplaced, only, replaced, mixed)


def knock_out(tree, names, beside=(), placed=None, unreplaced=None, exports=None, replaced=None, mixed=None):
    """Knock out the ES modules ``names`` of a leaf in the export ``tree`` and mark the project's other ES
    modules ``beside`` (``mark``), with the leaf's own in which nothing was replaced: how many bodies
    were replaced. ``placed``: {file: its places in the structure index} (``knock``). ``exports``:
    {file: the exports of it that are the leaf's} for the files among them that the leaf shares, of
    which nothing else is knocked out; the functions replaced there are added to ``replaced``, and
    the files of ``placed`` in which the reader placed functions the index does not list to ``mixed``. Where
    no body was replaced, no file is changed. A file beside the leaf that the export does not hold as
    a regular file of UTF-8 is passed over: nothing is written through a link."""
    bodies, bare = 0, []
    for name in names:
        count = rewrite(tree / name, name, (placed or {}).get(name), unreplaced, (exports or {}).get(name), replaced, mixed)
        bodies += count
        bare += [] if count else [name]
    for name in (*bare, *beside) if bodies else ():
        target = tree / name
        text = _text(target) if target.is_file() and not target.is_symlink() else None
        if text is not None:
            target.write_bytes(mark(text, name).encode("utf-8"))
    return bodies


def index_places(database, files):
    """{file: [(line, column, name)]} of the functions and methods that the structure index at
    ``database`` (codegraph_tool's) places in ``files``: what ``knock`` takes as ``places``. A file
    the index holds and names no function of has an empty list: the index says that it has none. A
    file the index does not hold, or holds with an error of its own reading, is not in the answer,
    and is read by the reader alone."""
    from . import codegraph_tool
    wanted = set(files)
    connection = codegraph_tool.open_index(database)
    try:
        places = {path: [] for path, errors in connection.execute("SELECT path, errors FROM files")
                  if path in wanted and errors in (None, "", "[]")}
        for path, line, column, name in connection.execute(
                "SELECT file_path, start_line, start_column, qualified_name FROM nodes WHERE kind IN ('function', 'method')"):
            if path in places and isinstance(line, int) and isinstance(column, int):
                places[path].append((line, column, str(name)))
    finally:
        connection.close()
    return places


_COLORS = re.compile(r"\x1b\[[0-9;]*m")
_PROJECT = r"(?:\|[^|\n]+\|\s+)?"  # vitest with named projects: "FAIL |unit| file > test"
_NOT_LOADED = re.compile(r"FAIL\s+" + _PROJECT + r"(\S+)\s+\[\s*(\S+)\s*\]$")  # vitest: a test file that did not load
_CASE = re.compile(r"FAIL\s+" + _PROJECT + r"(\S+)\s+>\s+\S")                  # vitest: a case of a file
_FILE = re.compile(r"(?:FAIL|PASS)\s+(\S+)(?:\s+\([\d.]+ ?m?s\))?$")  # jest: the file whose entries follow
# What jest prints behind its bullet that is no test: its own headings (jest 25 to 29).
JEST_HEADINGS = ("Test suite failed to run", "Validation Warning", "Validation Error", "Deprecation Warning",
                 "Unrecognized CLI Parameter", "Multiple configurations found", "Console",
                 "Cannot log after tests are done", "process.exit called")
_ENTRY = re.compile(r"not ok \d+ - (.+)$|✖ (.+) \(\d+(?:\.\d+)?ms\)$")  # the Node test runner: TAP, and its list
_ENDS = re.compile(r"(?:not ok|ok) \d+ - |# Subtest: |[✖✔ℹ▶] ")        # where the lines of one entry end


def _node_entry(lines):
    """What a failed entry of the Node test runner is, by the runner's own marks in the lines that
    follow it: "file" (a test file that did not load: the exit status of the file's process in TAP,
    the runner's ``'test failed'`` in its list), "suite" (a ``describe`` whose own body failed: no
    case of it ran), "parent" (its cases failed, and are entries of their own) or "case"."""
    block = [line.strip() for line in lines]
    if any(line.startswith("exitCode:") for line in block) or next((line for line in block if line), "") == "'test failed'":
        return "file"
    if any(line.startswith("failureType: 'subtestsFailed'") for line in block):
        return "parent"
    if any(line == "type: 'suite'" or "SuiteContext.<anonymous>" in line or line.startswith(("at new Suite ", "new Suite "))
           for line in block):
        return "suite"
    return "case"


def _shown(text):
    """(whether ``text`` shows a failed case of a test file that loaded, whether it shows a test file
    that did not load), read from the lines that are a case's or a file's own in a runner's format:

    - vitest: "FAIL file > test" and "FAIL file [ file ]", with a project's name before the file;
    - jest, under a file's "FAIL file": "● suite › test", and "● test" for a test outside any
      ``describe``, unless the words are one of jest's own headings (JEST_HEADINGS); "● Test suite
      failed to run" is a file that did not load;
    - the Node test runner: "not ok N - name" and "✖ name (Nms)", each by the runner's marks in
      the lines that follow it (_node_entry), whatever the name looks like: a file that did not load
      and a ``describe`` whose body failed are no case.

    A warning, a summary's header ("✖ failing tests:") and a case of a file that did not load are
    none. mocha's lines are not read."""
    failed, unloaded, current = [], set(), None
    lines = _COLORS.sub("", text).splitlines()
    for index, raw in enumerate(lines):
        line = raw.strip()
        found = _NOT_LOADED.match(line)
        if found and found.group(1) == found.group(2):
            unloaded.add(found.group(1))
        elif _CASE.match(line):
            failed.append(_CASE.match(line).group(1))
        elif _FILE.match(line):
            current = _FILE.match(line).group(1)
        elif line.startswith("● "):
            words = line[2:]
            if words.startswith("Test suite failed to run"):
                unloaded.add(current)
            elif " › " in words or current is not None and words[:1] != " " and not words.startswith(JEST_HEADINGS):
                failed.append(current)
        elif _ENTRY.match(line):
            name = next(group for group in _ENTRY.match(line).groups() if group)
            block = []
            for later in lines[index + 1:]:
                if _ENDS.match(later.strip()):
                    break
                block.append(later)
            kind = _node_entry(block)
            if kind in ("file", "suite"):
                unloaded.add(name)
            elif kind == "case":
                failed.append(None)  # the runner names no file for a case: one that reported is one that loaded
    return any(name is None or name not in unloaded for name in failed), bool(unloaded)


# A word of a command that names a test runner, or a program an install left: no plain program of the project.
_RUNNER = re.compile(r"(?:^|[/\\])(?:vitest|jest|mocha|ava|tap|jasmine|uvu|playwright|c8|nyc)(?:\.[cm]?js)?$|node_modules[/\\]")


def plain_program(argv):
    """Whether the command ``argv`` runs a program of the project with the Node interpreter itself: no
    test runner (``--test``, a runner's own program), no launcher of a manifest's command."""
    return bool(argv) and ecosystems.interpreter_of(str(argv[0])) == ecosystems.NODE and not any(
        word == "--test" or word.startswith("--test=") or _RUNNER.search(word) for word in map(str, argv[1:]))


def kill_kind(text, reported, plain=False):
    """How a check was killed whose run in an export with knocked ES modules is not told by its cases,
    from what the run printed (``text``): import, behavior or unknown. Never behavior without a sign
    that something of the check ran and failed.

    ``reported``: the check reports its cases on the original. Then a run that reports none never
    came to a test: where it printed the knocked function's error, the knockout broke what loads the
    tests (an import failure, which proves nothing), and where it did not, nothing is known.

    A check without cases (no report, or one too large to read) that printed that error: behavior
    where the output shows a failed case of a test file that loaded, by a line that is a case's own
    in the runner's format (_shown); an import failure where it shows only test files that did not
    load (a test file that calls the leaf at its own top level, a ``describe`` body); behavior for a
    ``plain`` program (plain_program), whose own run called the leaf while no module of the project
    was being loaded; and unknown where none of these can be told (a runner whose output is not
    known here, a launcher's command, a warning or a summary that only looks like a case)."""
    if KNOCKED not in text:
        return "unknown"
    if reported:
        return "import"
    failed, unloaded = _shown(text)
    if failed:
        return "behavior"
    if unloaded:
        return "import"
    return "behavior" if plain else "unknown"
