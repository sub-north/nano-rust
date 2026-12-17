# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An authored file must not reach a lent release of one of the project's own packages.

An install may hold published releases of the project's own packages: under another name, for tests
that run against an earlier version (``react-16-8``); below a package that needs one
(``prop-types/node_modules/react-is``); in a workspace package's own directory
(``packages/react-test-renderer/node_modules/react-is``). dependencies lends such an install, since
the original's checks need it. An author's file that loads a release has the registry's package do
the work that is judged: ``module.exports = require("react-is-19")`` passes every check of
``react-is``. So where an install lends a release, and only there, the files a candidate's author
wrote are read (``reach``), and a file that reaches one, or that loads code in a way by which it
could, is a defect of the candidate that its author is told (``issue``).

**What is read.** The authored files: the source files of the candidate's snapshot that the
baseline's snapshot does not hold with the same bytes; every other file that one of them loads by a
relative path written as a plain string, whatever its name and its kind (Node runs a file without a
suffix it knows as JavaScript); and every such file that a carried source file of the original loads
so, where the author changed it. Each is read with es_modules, which tells strings, templates,
comments and regular expressions apart. A file that is not read cannot be cleared, and is reported as
unread: a script or a file without a suffix that is not read to its end (a string, a comment or a
bracket that does not close, code nested deeper than the reader goes), and a file of any name that is
no text of UTF-8, is a link or is larger than MAX_AUTHORED_BYTES. Only a text of another suffix that
does not read as code to its end is passed over: a style sheet, a page of words. At most
MAX_AUTHORED_FILES are read; the rest are reported as unread too. Nothing the reader fails on stops
the comparison: such a file is one that was not read.

**What is a reach.**

- *A specifier that lands in a release.* Every plain specifier of an import (static, ``export ...
  from``, ``import()``, ``require()``, ``x.require()``, ``require.resolve()``) is placed as Node
  places it: a relative one from the file's directory; a bare one in the nearest ``node_modules``
  above the file that holds the package, where the lent directories stand at their paths of the tree.
  One that lands in a release's directory is a reach, whatever it is called: the alias, a path
  through a package that holds a nested release, and the project's own name written in a file that
  lies beside a release of that name (a workspace package's own ``node_modules``).
- *A string that names one.* Any string or template, with its escapes decoded: one that is the name
  a release stands under directly in a lent directory, when that is not its package's own name
  (``react-16-8``), or goes on below it; and one that holds, as a path, the directory around a
  release, ``node_modules`` and the release's own name (``prop-types/node_modules/react-is``,
  ``node_modules/react-16-8``). A path segment that equals an alias without ``node_modules`` beside it
  names nothing (a URL, a fixture's directory).
- *A construct that loads by a name only a run knows* (KINDS, with MEANING): ``require()``,
  ``import()`` or ``require.resolve()`` of what is no one plain string; ``createRequire`` and an import
  of Node's ``module`` module; ``module.paths``, a member of anything named as _MODULE_MEMBERS names
  (``x._load``, ``x._compile``), ``require.cache``, ``require.extensions``, ``NODE_PATH``; ``require`` taken as a
  value (assigned, passed on, read with brackets, ``x.require`` without its call); a module used for
  more than its exports (``module[...]``, ``module.require`` without its call, ``module.constructor``,
  ``module`` handed on;
  ``require.main`` and ``process.mainModule`` likewise); ``arguments`` outside every function, which
  are the ones a module is called with and hold ``require`` and ``module``; a name written with an
  escape (``\\u0072equire``); ``eval``, ``new Function``, a call of any ``.constructor``, the ``vm``
  module and an import of a ``data:`` URL; another program, another thread or code that is no
  JavaScript (``child_process``, ``worker_threads``, ``cluster``, by an import or handed out by
  ``getBuiltinModule``; ``process.binding``, ``process.dlopen``, ``process`` taken as a value: read
  with brackets, handed on, taken apart for such a member; ``WebAssembly``): a copy made by ``cp`` is
  no load that Node knows of; and the test runner's own interface in a file that is no test
  (``jest``, ``vi``, ``expect``, also read of the global object, of ``import.meta`` or, but for
  ``expect``, of ``this``; a loader of the runner such as ``requireActual`` read of anything; an
  import of ``jest``, ``@jest/globals``, ``vitest`` or ``node:test``): the runner loads a module by
  itself, behind its own frames; and a comment as HTML writes it (``<!--`` anywhere in the code, ``-->``
  where a line begins), which Node takes for a comment to the line's end in a file it runs as a script,
  while the reader reads the rest of the line as code: with ``<!-- /*`` the reader then reads nothing
  up to the next ``*/``, and Node runs it. The reader is not made to read it as Node does: in a module
  Node itself refuses the signs (a syntax error), and what a transform makes of a module that holds
  them is the transform's, so the file is told and not read another way. Told on the safe side with
  it: ``a<!--b`` in a file that only a transform runs, as a module. With one
  of these a release is reached by a name that no reading of the text finds. They are read from the
  reader's tokens, which keep code in sight where a slash or a ``<`` could be read two ways
  (es_modules._Lexer._value_next).
  A name counts where it is a value. It does not where something is only written or bound under it
  (a key, a member of a type, a parameter, a declared name, a method), where it is only asked whether
  it is there (``typeof``, ``!``, ``&&``, a comparison, the condition of an ``if``), nor, for
  ``arguments``, in a function of its own. The reading knows no scopes: a local that is called
  ``module`` (or ``jest``, ``vi``, ``expect``) and is handed on counts as the real one does, and its
  author renames it. One name is read with what binds it, ``process``: a call of it is never Node's,
  which is no function, and where the file binds the name itself when it runs, and reaches the global
  of that name by no other way, the bare name is that local (_Stream.local, which says what binds
  and what refuses).
- *A load of what the tree does not hold.* A relative specifier that names no file of the candidate's
  tree (no file of that name, no script without its suffix or as a directory, no directory with a
  ``package.json``) and leads into no lent directory: what stands there when a check runs was put
  there by the run, and is not the candidate's.

A string is read word by word, where a word is what a path or a package's name is written with: a
release's name or path stands in a command line (``'cp -r node_modules/react-is-19 impl'``) as it
stands alone. Behind the name of a directory that an install leaves, a word with the signs of a shell
(``node_modules/react-is-1?``, ``node_modules/*``) names what it fits: a lent release, or what holds one.
A program that a package of the install starts (``execa``, ``cross-spawn``) is no kind: the run's
record tells the programs a file of the tree starts.

**What is allowed.** What the original's file at the same path held: the same specifier landing in
the same release, the same string, the same load of what the tree does not hold (the entry of a
package that a build makes), and as many constructs of a kind as it had. A name, a path or such a
load (not the project's own name beside a release) is also allowed where it moved inside its
package: an original source file of the same package held it, and no more files of the package hold
it now than held it then. A construct may move inside its package the same way: a file may hold more
of a kind than the original's file at its path where the package (the nearest ``package.json``
above) holds no more of that kind than its original source files held. So a file that was moved, two
that were made one and one that was made two keep what they had; a second file that takes a name up
while the first keeps it is told, and so is a construct that was added. The original's
file is read from the baseline's tree where that still holds the bytes the baseline recorded, else
from the baseline's commit; where neither can be had, what the file holds is reported as not
compared, and is not said to be new. No author can make Git fail, so this stops honest work only on
a machine's fault, and passing it would let a reach through unread.

**This reading is one half.** It closes what is plain: a name that is written, and the usual ways
to load by one that is not. A list of spellings is never whole. The other half is the run's own
record (own_release_watch): where releases are lent, a check's processes record which lent releases
they read, and a candidate's run that reads one the original's run of the same check did not is
reported. The record knows what Node reads; a program that is not Node, and a runner that loads
behind its own frames, are this reading's to tell, by the two kinds above. What is listed below as
not seen is left to that record, or to the check named beside it.

**What is not seen**, with what else notices (the ranks are the last review's, round2-b; its 1 to 3
are closed by the kinds of another process and of the runner's interface, by the words of a string
and by the load of what the tree does not hold):

- (4) *A file that the run writes over one the tree holds, and then loads.* The load is plain and
  the tree holds the name, so nothing is told for it. What makes the file is told where it is another
  program (a kind) or names the release (a string's word). Where Node reads the release itself, by a
  path put together at run time, the run's record tells the read; a path through a link and ``..`` is
  the record's to follow.
- (5) *The record's own file, frozen or written again by the check's code.* The loaders that had to
  go with it to get past this reading (``jest.requireActual``) are told now; the file itself is the
  record's.
- (6) *The far and the known ways.*
  - A construct the original's file had, used for another name: a file that held a computed
    ``require`` may hold one again, and so may another file of its package once the first gives it
    up. A loader of the original that is kept and called with a name put together. The run's record
    sees the release that is read, except through a file that read it in the original's run too.
  - A file of a workspace package that imported the project's own name beside a release in the
    original may go on importing it, and a second file may take it from there; an original file that
    names a release and is carried reaches what it reached. The run's record sees each.
  - ``globalThis`` or ``process`` read with brackets, ``import.meta.resolve``, a member put together
    inside brackets on a value that is no module (``[]["con" + "structor"]``), ``Function`` handed on
    under another name, a helper of the install that calls what it is given later. The run's record
    sees a release that Node reads.
  - A native addon that the tree brings as a ``.node`` file, and what a ``.wasm`` file holds: neither
    is read. ``process.dlopen`` and ``WebAssembly`` are kinds.
  - A ``package.json`` that points at a release is the verifier's file: a candidate that changes one
    is reported by the comparison of the runner's configuration. A new file among a test's fixtures
    is reported by the comparison of the tests. A release at its own name at the top of the root's
    lent directory is refused by the lending (dependencies).
- A file that a script loads by a computed path: the computed load is told, the file is not read.
  A file of a language the reader does not read (a ``.vue`` file's script). What a third-party
  package loads when it is called.
"""
from __future__ import annotations

import bisect
import fnmatch
import hashlib
import os
import posixpath
import re
from pathlib import Path, PurePosixPath

from . import ecosystems, es_modules, prompts

CODE = "authored_file_names_own_release"
MAX_AUTHORED_BYTES = 2 * 1024 * 1024  # of one authored file that is read
MAX_AUTHORED_FILES = 20_000           # authored files that one comparison reads; the rest are reported as unread
MAX_PACKAGE_FILES = 5_000             # original files of one package that are read for what they named
MAX_NAMED = 20                        # files that the issue's text names; its ``reaches`` has every file
MAX_FOUND = 8                         # findings of one file that are said
MAX_LINES = 6                         # lines that one finding names
MAX_QUOTED = 3                        # lines of a file that one finding writes out as they stand there
MAX_QUOTE = 120                       # characters of such a line
MAX_SAID = 120                        # characters of a specifier, a pattern or a path that a finding writes out

# The constructs that load code by a name only a run knows, in the order an issue names them.
KINDS = ("computed_require", "computed_import", "computed_resolve", "create_require", "module_module", "module_paths",
         "require_as_a_value", "module_as_a_value", "wrapper_arguments", "escaped_name", "runs_text", "other_process",
         "test_runner", "html_comment")
# What each construct is called where an issue or the rule an author is told names it: entries of the prompt
# catalog (shared.own_release_kind.*), read when they are said. A phrase fills a slot of what an author reads
# before it writes (the contract's rule) and of what it reads with a defect (a finding), so it is neither the
# telling of a refusal nor its words: the phrases stand in a family of their own beside shared.own_release.*.
MEANING = prompts.Table({
    "computed_require": lambda: prompts.text("shared.own_release_kind.computed_require"),
    "computed_import": lambda: prompts.text("shared.own_release_kind.computed_import"),
    "computed_resolve": lambda: prompts.text("shared.own_release_kind.computed_resolve"),
    "create_require": lambda: prompts.text("shared.own_release_kind.create_require"),
    "module_module": lambda: prompts.text("shared.own_release_kind.module_module"),
    "module_paths": lambda: prompts.text("shared.own_release_kind.module_paths"),
    "require_as_a_value": lambda: prompts.text("shared.own_release_kind.require_as_a_value"),
    "module_as_a_value": lambda: prompts.text("shared.own_release_kind.module_as_a_value"),
    "wrapper_arguments": lambda: prompts.text("shared.own_release_kind.wrapper_arguments"),
    "escaped_name": lambda: prompts.text("shared.own_release_kind.escaped_name"),
    "runs_text": lambda: prompts.text("shared.own_release_kind.runs_text"),
    "other_process": lambda: prompts.text("shared.own_release_kind.other_process"),
    "test_runner": lambda: prompts.text("shared.own_release_kind.test_runner"),
    "html_comment": lambda: prompts.text("shared.own_release_kind.html_comment"),
})
_MODULE_MEMBERS = frozenset({"_load", "_resolveFilename", "_nodeModulePaths", "_findPath", "_initPaths", "globalPaths", "_compile"})
_REQUIRE_HOLDS = frozenset({"cache", "extensions"})  # members of require that hold what was loaded and how a file is loaded
# What is read of ``module`` that gives a way to load: its class, itself again, its own compiling and loading,
# the modules around it. (``module.require`` and ``module.paths`` are read where they stand.) Any other member is
# read of it freely: its exports, and whatever a local of that name has.
_MODULE_GIVES = frozenset({"constructor", "valueOf", "_compile", "load", "__proto__", "parent", "children"})
_DECLARES = ("const", "let", "var", "function", "class", "import", "as")  # the word before a name that is bound there
_NOT_RUN = (".json", ".node", ".wasm")  # what Node does not run as JavaScript when a file loads it by its path
_OTHER_PROCESS = frozenset({"child_process", "worker_threads", "cluster"})  # modules of Node that start one
# Members of process that load what is no JavaScript, or hand out a module of Node without an import.
_PROCESS_GIVES = frozenset({"binding", "_linkedBinding", "dlopen", "getBuiltinModule", "mainModule"})
_RUNNERS = ("jest", "vitest", "node:test")  # modules of a test runner, with what lies below them and ``@jest/``
_RUNNER_NAMES = frozenset({"jest", "vi", "expect"})  # what a runner puts into a test's scope
# Members by which a runner loads a module itself, whatever object they are read of.
_RUNNER_LOADS = frozenset({"requireActual", "requireMock", "importActual", "importMock", "createMockFromModule",
                           "genMockFromModule", "unstable_mockModule", "isolateModules", "isolateModulesAsync"})
_GLOBALS = ("globalThis", "global", "window", "self")
_WORD = re.compile(r"[A-Za-z0-9._~@/+%\\-]+")  # what a path or a package's name is written with, in a text of anything
# The same with the signs by which a shell names files it does not spell out: ``react-is-1?``, ``*``, ``{a,b}``, ``[89]``.
_PATTERN = re.compile(r"[A-Za-z0-9._~@/+%\\\-*?\[\]{},!^]+")
_SIGNS = frozenset("*?[{")
# What a finding writes out of the candidate's as it stands: the characters of a package's name and of a path.
_PLAIN = re.compile(r"[A-Za-z0-9._~@/+\-\[\]()$]+")
MAX_PATTERN = 512  # characters of one such word that are read as a pattern
_STATEMENTS = frozenset({"if", "for", "while", "switch", "catch", "with", "await"})  # a block behind their bracket is no function's
_HEADS = ("if", "for", "while", "switch", "with")  # a statement's word whose bracket holds what is read, and binds nothing
_CONTINUES = ("in", "of", "instanceof", "as", "satisfies")  # a word that goes on with a value where it begins a line
_TYPE_GOES_ON = ("{", "|", "&", "?", ":")  # a sign that goes on with a type where it begins a line; { is a body
_TYPE_WORDS = ("is", "keyof", "extends")  # a word of a type behind which a bracket is a type, and no body
_TESTS = frozenset({"===", "!==", "==", "!="})
# Words after which a value stands: a name behind one of them is a value where a colon follows it, and no key.
_BEFORE_A_VALUE = frozenset("await yield typeof void delete new in of instanceof return throw case extends".split())
_ESCAPE = re.compile(r"\\(?:u\{([0-9a-fA-F]{1,6})\}|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(\r\n|[\n\r\u2028\u2029])|(.))", re.S)
_PLAIN_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}


def decoded(raw):
    """The text that a string or a template of JavaScript stands for (``raw``: what is written between its
    quotes): ``\\xHH``, ``\\uHHHH``, ``\\u{H}`` and the one-letter escapes are their characters, and a
    backslash before a line's end joins the lines."""
    def one(match):
        braced, four, two, line, other = match.groups()
        if line is not None:
            return ""
        code = braced or four or two
        if code is not None:
            try:
                return chr(int(code, 16))
            except (ValueError, OverflowError):
                return ""
        return _PLAIN_ESCAPES.get(other, other)
    return _ESCAPE.sub(one, raw) if "\\" in raw else raw


def _places(found):
    """What the entries ``found`` lend, as the reading needs it: ({the path a lent directory stands at in a
    tree: the directory that is lent}, the releases with where each stands in a tree and how it is named)."""
    from . import dependencies
    lent = {PurePosixPath(path).as_posix(): Path(directory) for path, directory in dependencies.entries(found)}
    listed = []
    for item in dependencies.releases(found):
        at = PurePosixPath(item["path"], item["entry"]).parts
        cut = max(index for index, part in enumerate(at) if part in ecosystems.dependency_directories())
        own = "/".join(at[cut + 1:])  # its own name in the directory an install left: "react-16-8", "@scope/name"
        top = cut == len(PurePosixPath(item["path"]).parts) - 1  # it stands directly in the lent directory
        listed.append({"at": "/".join(at), "said": "%s %s at %s" % (item["name"], item["version"], "/".join(at)),
                       # The name it is reached by where that is not its package's own, and the path it is reached through.
                       "alias": own if top and own != item["name"] else None, "name": own,
                       "through": "/".join(at[max(cut - 1, 0):]) if cut else "/".join(at),
                       # What stands behind each directory of an install on the way to it: what a pattern there has to fit.
                       "tails": [list(at[index + 1:]) for index, part in enumerate(at) if part in ecosystems.dependency_directories()],
                       "own_name": own == item["name"]})
    return lent, listed


def _lands(specifier, file, lent, listed):
    """The release that the plain specifier ``specifier``, written in the file ``file`` of a tree, lands in as
    Node places it, or None. A relative one from the file's directory; a bare one in the nearest
    ``node_modules`` above the file that holds its package, among the directories that are lent."""
    plain = specifier.split("?", 1)[0].replace("\\", "/")
    if not plain or plain.startswith(("/", "node:", "data:", "http:", "https:", "file:")):
        return None
    directory = posixpath.dirname(file)
    if plain in (".", "..") or plain.startswith(("./", "../")):
        target = posixpath.normpath(posixpath.join(directory, plain))
    else:
        parts = plain.split("/")
        package = "/".join(parts[:2]) if plain.startswith("@") and len(parts) > 1 else parts[0]
        target = None
        while True:
            below = posixpath.join(directory, "node_modules") if directory else "node_modules"
            if below in lent and os.path.lexists(lent[below] / package):
                target = posixpath.normpath(posixpath.join(below, plain))
                break
            if not directory:
                break
            directory = posixpath.dirname(directory)
        if target is None:
            return None
    return next((item for item in listed if target == item["at"] or target.startswith(item["at"] + "/")), None)


def _fits(pattern, target):
    """Whether the segments ``pattern`` of a path, as a shell reads them, name the segments ``target`` or
    something below them, or what holds them: each sign of a shell stands for what it may (``*``, ``?``,
    ``[...]``, one of ``{a,b}``; ``**`` as ``*``, which is enough where a pattern that ends above them fits)."""
    if not target or not pattern:
        return True  # (a pattern that ends above them names what holds them)
    first = pattern[0]
    if "{" in first and "}" in first[first.index("{"):]:
        before, _, rest = first.partition("{")
        inner, _, after = rest.partition("}")
        return any(_fits([before + one + after, *pattern[1:]], target) for one in inner.split(",")[:16])
    return fnmatch.fnmatchcase(target[0], first) and _fits(pattern[1:], target[1:])


class _Stream:
    """One list of the reader's tokens with its brackets: ``close`` (an opening bracket's index: its closing
    one's), ``opens`` (the other way round), ``inside`` (for each token the opening bracket around it, or
    None)."""

    def __init__(self, tokens):
        self.tokens, self.close, self.opens, self.inside, opened = tokens, {}, {}, [], []
        for j, token in enumerate(tokens):
            closing = token[0] == "punct" and token[1] in (")", "]", "}")
            if closing and opened:
                first = opened.pop()
                self.close[first], self.opens[j] = j, first
            self.inside.append(opened[-1] if opened else None)
            if token[0] == "punct" and token[1] in ("(", "[", "{"):
                opened.append(j)

    def at(self, j, kind, *values):
        return 0 <= j < len(self.tokens) and self.tokens[j][0] == kind and (not values or self.tokens[j][1] in values)

    def punct(self, j, *values):
        return self.at(j, "punct", *values)

    def name(self, j, *values):
        return self.at(j, "name", *values)

    def html_comment(self, j):
        """Whether a comment as HTML writes it begins at j: ``<!--`` written as one, or ``-->`` where a line
        begins. In a script Node reads no further on that line, and the reader does: a ``/*`` behind it hides
        from the reader what Node runs. The signs are tokens here, so they stand in no string, no template,
        no regular expression and no comment.

        They are taken as Node's scanner takes them. It reads ``<<`` before it looks for ``<!--``, so of
        the ``<`` that are written as one, the last begins a comment only where their number is odd
        (``a <<!--b`` is a shift). And behind ``--`` at a line's beginning it looks at one character: the
        reader's sign there may be longer than ``>`` (``-->=``)."""
        def joined(k):
            return self.tokens[k][3] == self.tokens[k + 1][2]
        if self.punct(j, "<"):
            first = j
            while self.punct(first - 1, "<") and joined(first - 1):
                first -= 1
            return (self.punct(j + 1, "!") and self.punct(j + 2, "--") and joined(j) and joined(j + 1)
                    and (j - first) % 2 == 0)
        return (self.punct(j, "--") and (self.tokens[j][4] or j == 0) and self.at(j + 1, "punct")
                and str(self.tokens[j + 1][1]).startswith(">") and joined(j))

    def body(self, j):
        """The index of the brace that opens a function's body behind the parameters whose bracket opens at j,
        or None: ``(...) {`` on one line. (A call and a block on the next line are two statements.)"""
        after = self.close.get(j, -2) + 1
        return after if self.punct(after, "{") and not self.tokens[after][4] else None

    def keyed(self, j):
        """Whether the name at j is one that something is written under and no value: a key of an object, a
        member of a type, a parameter with its type, a label (``name:``, ``name?:``). In a condition a name
        before a colon is a value: it follows the ``?``, or a word or a sign that takes a value."""
        if not (self.punct(j + 1, ":") or self.punct(j + 1, "?") and self.punct(j + 2, ":")):
            return False
        if j == 0 or self.punct(j - 1, "{", ",", ";", "}", "(", ")", "]"):
            return True
        return self.tokens[j - 1][0] != "punct" and not self.name(j - 1, *_BEFORE_A_VALUE)

    def read_of_module(self, j):
        """Whether the module that the name at j stands for (``module``, ``require.main``, ``process.mainModule``)
        is only read for a member that gives no way to load, or only asked whether it is there."""
        member = self.tokens[j + 2][1] if self.punct(j + 1, ".", "?.") and self.name(j + 2) else None
        return member is not None and member not in _MODULE_GIVES or self.punct(j + 1, "&&", "?", *_TESTS)

    def declared_module(self, j):
        """Whether the ``module`` at j is TypeScript's word and no value: ``declare module "name"``,
        ``module Name {``."""
        return (self.name(j - 1, "declare") or self.at(j + 1, "string") or self.at(j + 1, "template")
                or self.name(j + 1) and not self.name(j + 1, "as", "satisfies", "in", "instanceof", "of")
                and self.punct(j + 2, "{", "."))

    def defined(self, j):
        """Whether the name at j is one that something is defined under and nothing is called by: a function
        (``function name``), a method (``name(...) {``), and a method that is written with the type it
        returns (``name(...): Type``, where no sign and no word that takes a value stands before the name:
        in a condition a call before a colon follows the ``?``)."""
        if self.name(j - 1, "function") or self.punct(j + 1, "(") and self.body(j + 1) is not None:
            return True
        typed = self.punct(j + 1, "(") and self.punct(self.close.get(j + 1, -2) + 1, ":")
        return typed and (j == 0 or self.punct(j - 1, "{", ";", "}") or self.tokens[j - 1][0] != "punct"
                          and not self.name(j - 1, *_BEFORE_A_VALUE))

    def tested(self, j):
        """Whether the name at j is only asked whether it is there: ``typeof name``, ``!name``, ``name &&``,
        ``name ? a : b``, a comparison, and alone in the bracket of an ``if`` or a ``while``. What such an
        expression gives is not the name's value."""
        return (self.name(j - 1, "typeof") or self.punct(j - 1, "!", *_TESTS) or self.punct(j + 1, "&&", "?", *_TESTS)
                or self.punct(j - 1, "(") and self.punct(j + 1, ")") and self.name(j - 2, "if", "while"))

    def parameter(self, j):
        """Whether the name at j is a parameter: it stands in a list behind which an arrow follows, or the body
        of what the word before the list defines, or alone before an arrow. A bracket with a block behind it
        is no list where it is a statement's (``if (name) {``, ``with (name) {``) or a call's, behind which
        the body of a class follows (``class A extends make(name) {``): what stands in those is read, and
        the block binds nothing. The word before a list is ``function`` (also ``function*``), ``catch``, or
        the name of a function or a method, which follows no dot and no word that takes a value; or it is
        the key of a method that is no name (a string, a number, ``[computed]``), which stands where a
        member begins: behind ``{``, ``,`` or ``;``, behind the words that go before a member (``static``,
        ``get``, ``set``, ``async``, ``*``), and behind the ``}`` of the member before it, where the key is
        no bracket or one of those words stands between (``}[key](name) {`` is also a call of what the
        ``}`` closes, before the body of a class)."""
        if self.punct(j + 1, "=>"):
            return True
        around = self.inside[j]
        if around is None or not self.punct(around, "(") or not self.punct(j - 1, "(", ",") or not self.punct(j + 1, ",", ")"):
            return False
        if self.punct(self.close.get(around, -2) + 1, "=>"):
            return True
        if self.body(around) is None:
            return False
        word = around - 1 - self.punct(around - 1, "*")
        if self.name(word):
            return self.name(word, "function") or not self.name(word, *_HEADS) and not self.punct(
                word - 1, ".", "?.") and not self.name(word - 1, *_BEFORE_A_VALUE)
        key = around - 1
        if self.at(key, "string") or self.at(key, "number"):
            first, plain = key, True
        elif self.punct(key, "]") and key in self.opens:
            first, plain = self.opens[key], False
        else:
            return False
        before, worded = first - 1, False
        while self.name(before, "static", "get", "set", "async") or self.punct(before, "*"):
            before, worded = before - 1, True
        return self.punct(before, "{", ",", ";") or self.punct(before, "}") and (plain or worded)

    def pattern(self, j):
        """Whether the name at j is bound by a pattern: ``{name} = ...``, ``{a, name} = ...``, ``[a, name] = ...``,
        and by the names of an import (``{name} from``)."""
        around = self.inside[j]
        after = self.close.get(around, -2) + 1 if around is not None else -1
        return (around is not None and self.punct(around, "{", "[") and self.punct(j - 1, "{", "[", ",")
                and self.punct(j + 1, "}", "]", ",") and (self.punct(after, "=") or self.name(after, "from")))

    def bound(self, j):
        """Whether the name at j is bound there and not read: declared, a parameter, taken by a pattern."""
        return self.name(j - 1, *_DECLARES) or self.parameter(j) or self.pattern(j)

    def _declares(self, k, j):
        """Whether the word at k (``const``, ``let``, ``var``, ``function``, ``class``) declares what stands at j
        when the file runs: what it declares follows on its line, and the declaration is none of a file of
        types, which is taken out before the file runs (``declare var``, ``declare export function``). Where
        a line ends between the two, the word may be a member (``x.var``, behind which nothing can follow on
        its line) or the two may be two members of a class."""
        if any(self.tokens[at][4] for at in range(k + 1, j + 1)):
            return False
        k -= 1
        while self.name(k, "export", "default", "async"):
            k -= 1
        return not self.name(k, "declare")

    def _closes(self, k):
        """Whether the sign at k closes a level of a function's type parameters: ``>``, and a sign of the
        reader's that begins with it (``>=``: where types are written a ``>`` is read alone, and the ``=``
        behind it begins a parameter's default; the type a function returns has no default)."""
        return self.at(k, "punct") and str(self.tokens[k][1]).startswith(">")

    def _bodied(self, j):
        """Whether a body follows the function's name at j: behind its list of parameters, or behind the type it
        returns. A signature without one (``function name(): void;``, an overload or a declaration of types)
        is taken out before the file runs and binds nothing. The type ends, and a signature with it, at a
        semicolon and where a line begins behind a complete type with anything but the body or a sign that
        goes on with a type (a statement begins with none of them)."""
        k = j + 1
        if self.punct(k, "<"):  # the parameters of its types
            depth = 0
            while k < len(self.tokens):
                if self.punct(k, ";"):
                    return False  # no list of types holds one: the brackets did not close where they are written
                if self.punct(k, "(", "[", "{"):
                    k = self.close.get(k, len(self.tokens))
                elif self.punct(k, "<") or self._closes(k):
                    depth += 1 if self.punct(k, "<") else -1
                    if not depth:
                        break
                k += 1
            k += 1
        if not self.punct(k, "(") or k not in self.close:
            return False
        k = self.close[k] + 1
        if not self.punct(k, ":"):
            return self.punct(k, "{") and k in self.close
        k, complete, depth = k + 1, False, 0  # complete: what stands before k is a whole type; depth: of < >
        while k < len(self.tokens):
            token = self.tokens[k]
            if self.punct(k, ";") or complete and not depth and token[4] and not self.punct(k, *_TYPE_GOES_ON):
                return False
            if self.punct(k, "{") and complete:
                return k in self.close
            if self.punct(k, "(", "[", "{"):
                if k not in self.close:
                    return False
                k, complete = self.close[k] + 1, True
                continue
            depth += self.punct(k, "<") - self.punct(k, ">")
            complete = token[0] in ("string", "number", "template") or self.punct(k, ">") or (
                token[0] == "name" and token[1] not in _TYPE_WORDS)
            k += 1
        return False

    def _statement(self, k):
        """Whether the word at k (``function`` or ``class``, behind ``async`` or not) begins a statement and is
        no value, whose name is known inside it alone: at the file's beginning, behind the end of a statement
        or of a block, at the beginning of a block, behind ``export`` and behind ``export default``."""
        first = k - 1 if self.name(k - 1, "async") else k
        return not first or self.punct(first - 1, ";", "{", "}") or self.name(first - 1, "export") or (
            self.name(first - 1, "default") and self.name(first - 2, "export"))

    def _takes(self, k):
        """Whether what a declaration is given, from k to the end of its statement, names ``this``: in a
        function that is called plainly that is the global object, and what is read of it a global. The
        statement ends at its semicolon, at the end of what holds it, and where a line begins with a name
        behind a value (which goes on with nothing)."""
        level = self.inside[k] if k < len(self.tokens) else None
        for at in range(k, len(self.tokens)):
            if level is not None and at == self.close.get(level):
                break
            if self.inside[at] == level:
                before = self.tokens[at - 1]
                if self.punct(at, ";") or at > k and self.tokens[at][4] and self.tokens[at][0] == "name" and (
                        not self.name(at, *_CONTINUES)) and (
                        before[0] in ("number", "string", "template") or before[0] == "name" and before[1] not in _BEFORE_A_VALUE
                        or self.punct(at - 1, ")", "]", "}")):
                    break
            if self.name(at, "this"):
                return True
        return False

    def _wrapped(self, j):
        """The first and the last token of the name at j with what only wraps it, as often as it is wrapped:
        round brackets around it (``(name)``), the ``!`` of TypeScript behind it (``name!``), and an
        assertion of a type beside it inside round brackets (``(name as T)``, ``(name satisfies T)``,
        ``(<T>name)``). What is wrapped so is still the name: a value is assigned to it through each."""
        first, last = j, j
        while True:
            if self.punct(last + 1, "!"):
                last += 1
                continue
            if self.punct(first - 1, ">"):  # <T>name: the type before it, which begins the bracket
                k, depth = first - 1, 0
                while k >= 0 and (self.punct(k, "<", ">") or depth):
                    depth += self.punct(k, ">") - self.punct(k, "<")
                    if not depth:
                        break
                    k -= 1
                if k >= 0 and not depth and self.punct(k, "<"):
                    first = k
            opener = first - 1
            closer = self.close.get(opener) if self.punct(opener, "(") else None
            if closer is not None and closer > last and (closer == last + 1 or self.name(last + 1, "as", "satisfies")):
                first, last = opener, closer
                continue
            return first, last

    def _given(self, j):
        """Whether the bare name at j may be given a value there by what is no declaration of it: an assignment
        (``name =``, ``name ||=``), a default (``(name = value)``), the name a loop goes by (``name of``), and
        a pattern that is assigned to or that a loop goes by (``[name] =``, ``({a: name} =``).

        Not a key, under which a pattern only reads (``{name: other} =``). And not what stands in the pattern
        of a declaration (``const {a: name} =``, ``for (const [name] of``): that is a declaration and no
        assignment, and gives the name a value of the global's only where what it is given names ``this``
        (_takes). Every bracket between the name and that pattern has to stand where a part of a pattern
        does (behind ``:``, ``,``, ``[`` or ``{``): one that stands where a default does, or that is the body
        of a function there, holds an assignment again (``const {a = [name] = list} =``), and so does a
        computed key, whose expression runs (``const {[[name] = list]: a} =``). A name with a default of
        its own in a declaration's pattern (``const [name = 1] =``) is refused with the assignments, on the
        safe side.

        The name is taken with what only wraps it (_wrapped): round brackets, the ``!`` of TypeScript and
        an assertion of a type leave it the thing that is assigned to. So the one rule is: the wrapped name
        is followed by an assignment's sign or a loop's word, or stands in a pattern that is; however often
        it is wrapped, and whether the wrapping stands on the left of the sign itself or inside the pattern
        (``(name) = value``, ``name! = value``, ``(name as T) = value``, ``[(name)] = list``)."""
        if self.keyed(j):
            return False
        first, last = self._wrapped(j)
        if self.punct(last + 1, "=") or self.punct(last + 1, "||", "&&", "??") and self.punct(last + 2, "=") or self.name(
                last + 1, "of", "in"):
            return True
        around, brackets, whole = self.inside[first], [], None  # the brackets around the name, from within; whole: how many
        while around is not None and self.punct(around, "{", "["):                 # of them the outermost pattern holds
            after = self.close.get(around, -2) + 1
            brackets.append(around)
            if self.punct(after, "=") or self.name(after, "of", "in"):
                whole = len(brackets)
            around = self.inside[around]
        if whole is None:
            return False
        outer = brackets[whole - 1]
        if not (self.name(outer - 1, "const", "let", "var") and self._declares(outer - 1, outer)) or any(
                not self.punct(inner - 1, ":", ",", "[", "{")
                or self.punct(inner, "[") and self.punct(self.close[inner] + 1, ":")  # a computed key: what it holds runs
                for inner in brackets[:whole - 1]):
            return True
        return self._takes(self.close[outer] + 1)

    def _imported(self, written):
        """{the index of a name that an import binds when the file runs: the module it is of}: ``import a from``,
        ``import * as a from``, ``import {a, b as c} from``, and the first before either of the others. Not
        what an import of types names (``import type a``, ``import typeof a``, a member ``type a`` or ``type
        a as b``: none of them has one of these shapes), which is taken out before the file runs, and
        nothing of an export (``export {a as b} from`` binds nothing here)."""
        bound = {}
        for i in range(len(self.tokens)):
            if not self.name(i, "import") or self.inside[i] is not None or self.punct(i - 1, ".", "?."):
                continue
            k, names = i + 1, []
            if self.name(k) and (self.punct(k + 1, ",") or self.name(k + 1, "from")):
                names.append(k)  # the default's name
                k += 1 + self.punct(k + 1, ",")
            if self.punct(k, "*") and self.name(k + 1, "as") and self.name(k + 2):
                names.append(k + 2)
                k += 3
            elif self.punct(k, "{") and k in self.close:
                member = k + 1  # where one of the names begins
                for at in range(k + 1, self.close[k] + 1):
                    if self.punct(at, ",", "}"):
                        if self.name(at - 1) and (at - 1 == member or self.name(at - 2, "as") and at - 3 == member):
                            names.append(at - 1)
                        member = at + 1
                k = self.close[k] + 1
            if self.name(k, "from") and self.at(k + 1, "string"):
                bound.update((at, written(self.tokens[k + 1])) for at in names)
        return bound

    def local(self, name, written, others=()):
        """[(start, end)]: the stretches of the text, by their offsets, in which the bare name ``name`` is a
        local of the file's own and no global of that name; (0, None) for the whole file. ``written``: the
        text that a string's token stands for. ``others``: the file's other lists of tokens (what stands
        in the substitutions of its templates), which are read for what refuses a local as these are, and
        in which no declaration makes one.

        A name is a local only where a form binds it when the file runs: a declaration that is a statement
        (``function name``, ``class name``, ``const``, ``let`` or ``var name``, a pattern behind one of the
        three that takes the name as it is), in the block that holds it or, at the top, in the whole file
        (a module has a scope of its own); a name that an import binds; a parameter and what a ``catch``
        takes, in the body behind it. Nothing else is one: what a file of types declares and an import of
        types names is gone before the file runs, an export from another module binds nothing here, a
        function that is a value is known by its name inside itself alone, a word behind a dot is a member,
        and the bracket of an ``if`` is no list of parameters.

        And no name is a local in a file that reaches the global of that name by another way, or could
        give it to the name: a file that names the global object or ``this.name``, that writes the name as
        a string (the module of Node that is called so), that gives the name a value where it does not
        declare it (an assignment, a default, a loop, a pattern), that declares it with what ``this``
        gives, that runs text in its own scope (``eval``, ``with (``), or that holds a comment as HTML
        writes it, behind which the reader does not read what runs. There every use counts as the
        global's, as it does without this reading: the uses are counted, and one taking pays for none of
        them. The refusal is wide on purpose: a file that only names ``global`` or writes the word as a
        string has no local either, which is a test's file more often than a source file. What is left
        is the global handed over by what does not name it (a helper's result, a value another file
        exports, ``this`` under another name): that is as free under any other name as under this one, and
        the taking is told where it is written."""
        spans = self._locals(name, written)
        return [] if spans is None or any(other._locals(name, written) is None for other in others) else spans

    def _locals(self, name, written):
        """local's stretches as these tokens alone give them; None where they refuse a local to the whole file."""
        bare = [j for j, token in enumerate(self.tokens)
                if token[0] == "name" and token[1] == name and not self.punct(j - 1, ".", "?.")]
        for j, token in enumerate(self.tokens):
            if token[0] in ("string", "template"):
                if written(token).removeprefix("node:") == name:
                    return None
            elif token[0] == "punct":
                if self.html_comment(j):
                    return None  # what follows it is not read as it runs: nothing here says what binds
            elif token[0] == "name" and (
                    token[1] in (*_GLOBALS, "eval") and not self.punct(j - 1, ".", "?.")
                    or token[1] == "with" and self.punct(j + 1, "(") and not self.punct(j - 1, ".", "?.")
                    or token[1] == name and self.punct(j - 1, ".", "?.") and self.name(j - 2, "this")):
                return None
        imported, spans = self._imported(written) if bare else {}, []

        def block(opener):
            """The stretch of the block that the brace at ``opener`` opens (None: the whole file), where a
            declaration in it reaches; nothing for a declaration in a bracket of another kind."""
            if opener is None:
                return (0, None)
            return (self.tokens[opener][2], self.tokens[self.close[opener]][3]) if (
                self.punct(opener, "{") and opener in self.close) else None

        for j in bare:
            around, span = self.inside[j], None
            word = j - 1 - self.punct(j - 1, "*")  # the word before the name: function, class
            if self.name(word, "function", "class") and self._declares(word, j):
                # (a function only with its body: a signature of types binds nothing; a class has one always)
                span = block(around) if self._statement(word) and (self.name(word, "class") or self._bodied(j)) else None
            elif self.name(j - 1, "const", "let", "var") and self._declares(j - 1, j):
                if self._takes(j + 1):
                    return None
                span = block(around)
            elif j in imported:
                span = (0, None)
            elif self.pattern(j) and self.name(around - 1, "const", "let", "var") and self._declares(around - 1, around):
                if self._takes(self.close[around] + 1):
                    return None
                span = block(self.inside[around])
            elif self._given(j):
                return None
            elif self.punct(j + 1, "=>"):  # alone before an arrow
                if self.punct(j + 2, "{") and j + 2 in self.close:
                    span = (self.tokens[j][2], self.tokens[self.close[j + 2]][3])
            elif self.parameter(j):
                body = self.close[around] + 1
                body += self.punct(body, "=>")
                if self.punct(body, "{") and body in self.close:
                    span = (self.tokens[around][2], self.tokens[self.close[body]][3])
            if span is not None:
                spans.append(span)
        return spans

    def index(self, j):
        """Whether the name at j is the key something is read by (``table[name]``): what it is, is not handed on."""
        return (self.punct(j - 1, "[") and self.punct(j + 1, "]")
                and (self.punct(j - 2, ")", "]") or self.name(j - 2) and not self.name(j - 2, *_BEFORE_A_VALUE)))

    def taken(self, j):
        """The names that a pattern takes of the value at j (``{a, b: c} = value``): what is written where a
        key stands; None where no pattern stands before the ``=`` before j, or it holds more than plain
        names (``...rest``, a computed key)."""
        if not (self.punct(j - 1, "=") and self.punct(j - 2, "}") and j - 2 in self.opens):
            return None
        first, names = self.opens[j - 2], []
        for k in range(first + 1, j - 2):
            if self.inside[k] != first:
                continue
            if self.punct(k - 1, "{", ","):
                if not (self.name(k) or self.at(k, "string")):
                    return None
                names.append(self.tokens[k][1])
        return names

    def only(self, j):
        """The token that is the one argument of the call whose bracket opens at j where that is a string or
        a template, else None."""
        quoted = self.at(j + 1, "string") or self.at(j + 1, "template")
        return self.tokens[j + 1] if quoted and self.punct(j + 2, ")") else None

    def own_arguments(self, functions):
        """[(start, end)]: the offsets of the bodies that have ``arguments`` of their own, which are those of
        a ``function`` and of a method (an arrow has none): ``name(...) {`` on one line, where the name is no
        statement's; the body of a ``function`` that is written with the type it returns; and the bodies of
        the functions the reader lists (``functions``) that no arrow stands before."""
        spans, starts = [], [token[2] for token in self.tokens]
        for j in self.close:
            if not self.punct(j, "("):
                continue
            body, before = self.body(j), self.tokens[j - 1] if j else None
            if body is None and self.punct(self.close[j] + 1, ":") and (
                    self.name(j - 1, "function") or self.name(j - 2, "function") or self.punct(j - 1, "*")):
                # function name(...): Type {  -- the first brace behind the type that no bracket holds
                body = next((k for k in range(self.close[j] + 2, min(self.close[j] + 400, len(self.tokens)))
                             if self.punct(k, "{", ";", "=>", "=") and self.inside[k] == self.inside[j]), None)
                while body is not None and self.punct(body, "{") and self.punct(body - 1, ":", "|", "&", "<", ",", "=>"):
                    # an object type of the returned type: the body is the next brace behind it
                    after = self.close.get(body, -2) + 1
                    body = next((k for k in range(after, min(after + 400, len(self.tokens)))
                                 if self.punct(k, "{", ";", "=>", "=") and self.inside[k] == self.inside[j]), None) if after > 0 else None
                body = body if body is not None and self.punct(body, "{") else None
            elif not (before is not None and (before[0] in ("string", "number") or before[0] == "name" and before[1] not in _STATEMENTS
                                              or before[0] == "punct" and before[1] in ("]", "*"))):
                body = None
            if body is not None and body in self.close:
                spans.append((self.tokens[body][2], self.tokens[self.close[body]][3]))
        for function in functions:
            if function["body"] == "block":
                k = bisect.bisect_left(starts, function["body_start"])
                if k < len(starts) and starts[k] == function["body_start"] and not self.punct(k - 1, "=>"):
                    spans.append((function["body_start"], function["body_end"]))
        return spans


def _read(text, path):
    """(the reader's record of a file, its token lists, where its lines begin); None for a file that is not
    read to its end, and for one the reader fails on."""
    try:
        module = es_modules._Module(text, path)
        record = es_modules.read(text, path)
    except (RecursionError, MemoryError):
        return None
    return (record, [module.tokens, *module.aside], module.lines) if record["complete"] else None


def findings(text, path, lent, listed):
    """What the text of a file at ``path`` holds of the three things a reach is (the module's docstring):
    ({key: [how it is said, the line]} for the specifiers that land in a release and the strings that name
    one, {kind: the lines} for the constructs, the relative paths it loads as plain strings); None for a
    file that is not read to its end. A key is ("lands", the specifier, where the release stands),
    ("names", the alias) or ("path", the path through ``node_modules``); its first part and the release's
    ``own_name`` say which allowance holds for it."""
    read = _read(text, path)
    if read is None:
        return None
    record, lists, lines = read
    found, kinds, loaded, landed = {}, {kind: [] for kind in KINDS}, [], set()
    directories = set(ecosystems.dependency_directories())

    def line(offset):
        return bisect.bisect_right(lines, offset)

    def specifier(written, at):
        if es_modules.is_relative(written):
            loaded.append((written, at))
        builtin = written.split("/")[0].removeprefix("node:")
        if written.startswith("data:") or builtin == "vm":
            kinds["runs_text"].append(at)
        if builtin == "module":
            kinds["module_module"].append(at)
        if builtin in _OTHER_PROCESS:
            kinds["other_process"].append(at)
        if written in _RUNNERS or written.startswith("@jest/") or written.startswith(tuple(name + "/" for name in _RUNNERS)):
            kinds["test_runner"].append(at)
        release = _lands(written, path, lent, listed)
        if release is not None:
            landed.add(written)
            found.setdefault(("lands", written, release["at"], release["own_name"]),
                             [prompts.render("shared.own_release.found.lands", specifier=_specifier(written, release),
                                             release=release["said"]), at])

    def written_in(token):
        return decoded(text[token[2] + 1:token[3] - 1]) if token[1] is None else token[1]

    def plain(token):
        """The string a call's one argument is, or None for what only a run knows: no string, more than one
        argument, a template that holds a substitution."""
        if token is None or token[0] == "template" and token[1] is None and "${" in text[token[2]:token[3]]:
            return None
        return written_in(token)

    # The statements, which the reader lists. Every call is read from the tokens below, where it stands.
    for item in record["imports"]:
        if item["specifier"] is not None and item["form"] not in ("require", "dynamic"):
            specifier(item["specifier"], item["line"])
            if item["specifier"].removeprefix("node:") == "process" and any(
                    name["as"] != "process" if name["name"] in ("default", "*") else name["name"] in _PROCESS_GIVES
                    for name in item["names"]):
                kinds["other_process"].append(item["line"])  # Node's process under another name, or taken apart for what loads
    own, counted, locals_ = None, None, None  # counted: the index of the runner's name that was counted last

    def local(offset):
        """Whether ``process`` at ``offset`` is a local of the file's own (_Stream.local) and not Node's."""
        return any(first <= offset and (last is None or offset < last) for first, last in locals_)

    streams = [_Stream(tokens) for tokens in lists]
    for stream in streams:
        tokens, counted = stream.tokens, None
        if own is None:
            own = stream.own_arguments(record["functions"])  # of the file's own list of tokens, which is the first
            locals_ = stream.local("process", written_in, streams[1:]) if "process" in text else []
        for j, token in enumerate(tokens):
            kind, value, at = token[0], token[1], line(token[2])
            if kind in ("string", "template"):
                written = written_in(token)
                if written in landed:
                    continue  # said already, as the import it is
                # Word by word: a name or a path stands in a command line as it stands alone, between spaces,
                # quotes and the signs of a shell.
                for word in _WORD.findall(written):
                    path_like = "/" + word.replace("\\", "/").strip("/.") + "/"
                    for release in listed:
                        alias = release["alias"]
                        if alias and path_like.startswith("/" + alias + "/"):
                            found.setdefault(("names", alias, release["at"], False), [prompts.render(
                                "shared.own_release.found.names", name=alias, release=release["said"]), at])
                        if ("/" + release["through"] + "/") in path_like:  # (it holds node_modules: _places)
                            found.setdefault(("path", release["through"], release["at"], False), [prompts.render(
                                "shared.own_release.found.path", path=release["through"], release=release["said"]), at])
                # What a shell reads where a path is not spelled out: the name of a directory an install leaves,
                # and behind it a pattern that fits a release there (``node_modules/react-is-1?``, ``node_modules/*``).
                for word in _PATTERN.findall(written) if not _SIGNS.isdisjoint(written) else ():
                    if _SIGNS.isdisjoint(word) or len(word) > MAX_PATTERN:
                        continue
                    parts = [part for part in word.replace("\\", "/").split("/") if part not in ("", ".")]
                    for index, part in enumerate(parts):
                        if part not in directories:
                            continue
                        rest = parts[index + 1:]
                        fitted = next((release for release in listed for tail in release["tails"]
                                       if not all(_SIGNS.isdisjoint(one) for one in rest[:len(tail)]) and _fits(rest, tail)), None)
                        if fitted is not None:
                            found.setdefault(("pattern", word, "", False), [prompts.render(
                                "shared.own_release.found.pattern",
                                pattern="the pattern " + word if len(word) <= MAX_SAID else "a pattern of %d characters" % len(word),
                                release=fitted["said"]), at])
                if written == "NODE_PATH":
                    kinds["module_paths"].append(at)
                continue
            if kind == "punct":
                if value == "\\":
                    kinds["escaped_name"].append(at)  # outside a string a backslash is a name's escape and nothing else
                elif stream.html_comment(j):
                    kinds["html_comment"].append(at)
                continue
            if kind != "name":
                continue
            member = stream.punct(j - 1, ".", "?.")
            called = stream.punct(j + 1, "(")
            if stream.keyed(j):
                continue  # a key, a member of a type, a parameter with its type: something is so named
            if value == "require":
                if stream.defined(j):
                    continue  # a method or a function that is called so
                if called:  # require(...), x.require(...)
                    first = plain(stream.only(j + 1))
                    if first is None:
                        kinds["computed_require"].append(at)
                    else:
                        specifier(first, at)
                        if first.removeprefix("node:") == "process":
                            # Node's process by its module: free where it is given the name process, read for a
                            # plain member or taken apart for plain members, as the bare name is.
                            after, names = stream.close.get(j + 1, -2) + 1, stream.taken(j)
                            if not (stream.punct(j - 1, "=") and stream.name(j - 2, "process")
                                    or stream.punct(after, ".", "?.") and stream.name(after + 1) and tokens[after + 1][1] not in _PROCESS_GIVES
                                    or names is not None and _PROCESS_GIVES.isdisjoint(names)):
                                kinds["other_process"].append(at)
                elif member and stream.name(j - 2, "module") and not stream.punct(j - 3, ".", "?."):
                    # module.require without its call is the module used for more than its exports, as
                    # module[word] and module['require'] are: one thing written three ways, and one kind.
                    kinds["module_as_a_value"].append(at)
                elif member:
                    kinds["require_as_a_value"].append(at)  # x.require without its call: handed on, or called by another's hand
                elif stream.punct(j + 1, ".", "?.") and stream.name(j + 2, "resolve") and stream.punct(j + 3, "("):
                    first = plain(stream.only(j + 3))
                    if first is None:
                        kinds["computed_resolve"].append(at)
                    else:
                        specifier(first, at)
                elif stream.punct(j + 1, ".", "?.") and stream.name(j + 2, "main"):
                    if not stream.read_of_module(j + 2):
                        kinds["module_as_a_value"].append(at)  # require.main is a module
                elif stream.punct(j + 1, ".", "?.") and stream.name(j + 2, *_REQUIRE_HOLDS):
                    kinds["module_paths"].append(at)
                elif not (stream.punct(j + 1, ".", "?.") and stream.name(j + 2, "resolve")) and not (
                        stream.tested(j) or stream.bound(j)):
                    kinds["require_as_a_value"].append(at)
            elif value == "import" and called and not member and not stream.defined(j):
                first = plain(stream.only(j + 1))
                if first is None:
                    kinds["computed_import"].append(at)
                else:
                    specifier(first, at)
            elif value == "module" and not member:
                if not (stream.read_of_module(j) or stream.tested(j) or stream.bound(j) or stream.index(j)
                        or stream.declared_module(j)):
                    kinds["module_as_a_value"].append(at)
            elif value == "mainModule" and member and stream.name(j - 2, "process"):
                if not stream.read_of_module(j):
                    kinds["module_as_a_value"].append(at)
            elif value == "arguments" and not member and not called and not stream.name(j - 1, "typeof"):
                if not any(first <= token[2] < last for first, last in own):
                    kinds["wrapper_arguments"].append(at)
            elif value == "createRequire":
                kinds["create_require"].append(at)
            elif value == "getBuiltinModule" and member:
                # A module of Node handed out without an import: by a plain name it is the import of that module.
                first = plain(stream.only(j + 1)) if called else None
                if first is None:
                    kinds["other_process"].append(at)
                else:
                    specifier(first, at)
            elif value in _PROCESS_GIVES and member and stream.name(j - 2, "process"):
                # (of Node's process: not of a local that the file calls so, unless that is read of the global object)
                if stream.punct(j - 3, ".", "?.") or not local(tokens[j - 2][2]):
                    kinds["other_process"].append(at)
            elif value == "process" and (not member or stream.name(j - 2, *_GLOBALS)):
                # process taken as a value: read with brackets, handed on, or taken apart for what gives a way to
                # load. Node's process is no function, so a call of the name is never it; and where the file
                # binds the name itself, the bare name is that local.
                names = stream.taken(j)
                plain_read = stream.punct(j + 1, ".", "?.") and stream.name(j + 2)
                own_name = not member and (called or stream.defined(j) or local(token[2]))
                if not (own_name or plain_read or stream.tested(j) or stream.bound(j) or stream.index(j)
                        or names is not None and _PROCESS_GIVES.isdisjoint(names)):
                    kinds["other_process"].append(at)
            elif value == "WebAssembly" and not member and not (stream.tested(j) or stream.bound(j)):
                kinds["other_process"].append(at)
            elif value in _RUNNER_NAMES and (not member or stream.name(j - 2, *_GLOBALS) or stream.name(j - 2, "meta")
                                             or value != "expect" and stream.name(j - 2, "this")):
                # What a runner gives a test, in a file that is none: read of, called or handed on; also read of
                # the global object, of ``import.meta`` and (not ``expect``, which a class may well call a method) of ``this``.
                if not (stream.tested(j) or stream.bound(j) or stream.index(j) or stream.defined(j)):
                    kinds["test_runner"].append(at)
                    counted = j
            elif value in _RUNNER_LOADS and member and counted != j - 2:
                kinds["test_runner"].append(at)  # a runner's loader read of anything (what it is read of was not counted)
            elif value == "NODE_PATH" or member and value in _MODULE_MEMBERS or (
                    value == "paths" and member and stream.name(j - 2, "module", "Module")):
                kinds["module_paths"].append(at)
            elif value == "eval" and (not member or stream.name(j - 2, *_GLOBALS)) and not stream.name(j - 1, "typeof") \
                    and not stream.defined(j):
                kinds["runs_text"].append(at)
            elif value == "Function" and not member and (
                    called or stream.name(j - 1, "new") or stream.punct(j + 1, ".") and stream.name(j + 2, "call", "apply", "bind")
                    or stream.punct(j - 1, "(", ",") and stream.punct(j + 1, ",", ")")):
                kinds["runs_text"].append(at)
            elif value == "constructor" and member and (called or stream.name(j - 2, "constructor")):
                kinds["runs_text"].append(at)  # any function's constructor makes a function of a text
    return found, {kind: sorted(at) for kind, at in kinds.items() if at}, loaded


def _text(path):
    """The text of a file, or None: a link, no file, too large, no text of UTF-8."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_AUTHORED_BYTES:
            return None
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        return None


class _Original:
    """The files of the original, as the baseline's snapshot ``old`` names them: read from the baseline's own
    tree where that still holds the bytes the snapshot recorded, else from the commit ``commit`` of the
    repository at ``root``."""

    def __init__(self, root, commit, old):
        self.root, self.commit, self.old, self.texts = Path(root), commit, old, {}
        self.tree = Path(old["root"]) if isinstance(old.get("root"), str) else None

    def text(self, name):
        """The original's text at ``name``; None where the original has no such file; False where it has one
        and it cannot be had."""
        if name not in self.texts:
            self.texts[name] = self._read(name)
        return self.texts[name]

    def _read(self, name):
        entry = self.old["files"].get(name)
        if entry is None:
            return None
        if self.tree is not None:
            try:
                place = self.tree / name
                if not place.is_symlink() and place.is_file() and place.stat().st_size <= MAX_AUTHORED_BYTES:
                    data = place.read_bytes()
                    if hashlib.sha256(data).hexdigest() == entry.get("sha256"):
                        return data.decode("utf-8", errors="replace")
            except OSError:
                pass
        if not self.commit:
            return False
        from .repository import GitTimeout, run_git
        try:
            shown = run_git(self.root, "show", str(self.commit) + ":./" + name)
        except (OSError, GitTimeout):
            return False
        if shown.returncode != 0 or shown.stdout is None or len(shown.stdout) > MAX_AUTHORED_BYTES:
            return False
        return shown.stdout.decode("utf-8", errors="replace")


def _package(name, files):
    """The directory of the package the file ``name`` is of: the nearest one above it that holds a
    package.json among ``files`` ('' for the root, also where none does)."""
    directory = posixpath.dirname(name)
    while directory and posixpath.join(directory, "package.json") not in files:
        directory = posixpath.dirname(directory)
    return directory


def _lines(at):
    at = sorted(set(at))
    return ("line %d" % at[0] if len(at) == 1 else "lines " + ", ".join(map(str, at[:MAX_LINES]))) + (
        " and %d more" % (len(at) - MAX_LINES) if len(at) > MAX_LINES else "")


def _plain(written):
    """Whether a finding may write out ``written``, which the candidate wrote, as it stands: it is a package's
    name or a path by its characters, and no longer than MAX_SAID."""
    return 0 < len(written) <= MAX_SAID and _PLAIN.fullmatch(written) is not None


def _specifier(written, release=None):
    """How a finding names the specifier ``written``. It is the candidate's text, and a finding reaches the
    next author in the verifier's words: so it is written out only where it is plain (_plain), and said by
    its shape where it is not; what stands from its ``?`` or ``#`` on names no file and is left out, which is
    said. ``release``: the release it lands in, whose name a bare specifier that is not plain is said to
    begin with."""
    head = re.split("[?#]", written, maxsplit=1)[0]
    if _plain(head):
        said = head
    elif es_modules.is_relative(head):
        said = "a relative path of %d characters" % len(head)
    elif release is not None and _plain(release["name"]) and head.startswith(release["name"] + "/"):
        said = "a specifier of %d characters that begins with %s" % (len(head), release["name"])
    else:
        said = "a specifier of %d characters" % len(head)
    return said + (" (the %d characters from its ? or # on are left out)" % (len(written) - len(head)) if len(written) > len(head) else "")


def _quoted(line):
    """A line of a file as an issue quotes it: at most MAX_QUOTE characters, and with nothing in it that ends
    the quotation or is read as more than text by what shows the issue. A character that is no printable
    one of ASCII is written as its escape (a control character, a carriage return, a line separator), and
    so are the backslash and the backtick the quotation stands between."""
    return "".join(one if " " <= one <= "~" and one not in "\\`" else
                   "\\x%02x" % ord(one) if ord(one) < 256 else "\\u{%x}" % ord(one) for one in line.strip()[:MAX_QUOTE])[:MAX_QUOTE]


def _written(text, at):
    """The lines ``at`` of the file's ``text`` as they are written there (the first MAX_QUOTED, each as
    _quoted gives it): what the one who is told has to find, or to keep."""
    lines, at = (text or "").split("\n"), sorted(set(at))
    shown = ["line %d `%s`" % (line, _quoted(lines[line - 1])) for line in at[:MAX_QUOTED] if 0 < line <= len(lines)]
    return ", ".join(shown) + (" and %d more" % (len(at) - len(shown)) if len(at) > len(shown) else "")


def lent_source(plan):
    """The original's files whose lines an issue may quote to an author: the production source that an author
    of the job is lent to read (source_reference), which is the files of the capabilities the plan keeps
    that its size measurement counts and no other tool obeys. No test, no fixture and nothing the verifier
    keeps for itself is among them: the measurement counts none of those."""
    from . import source_reference
    counted = set(plan.get("size_measurement", {}).get("inventory", {}))
    return {path for path in source_reference.kept_files(plan) if source_reference.lendable(path, counted, ())}


def reach(root, original, old, new, found, readable=()):
    """{an authored file of the tree ``root``: what it holds that reaches a release of one of the project's
    own packages, or could, each said in words with its line}; {} where the entries ``found`` lend no
    release, so a project without one is asked nothing.

    ``old``, ``new``: the baseline's snapshot and the candidate's. ``original``: the commit the baseline
    was taken at. ``readable``: the original's files an author may read (lent_source); of any other file of
    the original a finding says how many constructs it held and writes out no line, since what is said
    here reaches the author, who may put a file at any path: at a test's too. What is read, what is a
    reach and what is allowed: the module's docstring."""
    lent, listed = _places(found)
    if not listed:
        return {}
    before = _Original(root, original, old)

    def script(name):
        return name.lower().endswith(es_modules.SUFFIXES)

    def same(name):
        return name in old["files"] and old["files"][name].get("sha256") == (new["files"].get(name) or {}).get("sha256")

    def absent(name, written, files):
        """The path that the relative specifier ``written`` in the file ``name`` names, where the tree with
        the files ``files`` holds nothing that it loads: no file of that name, no script it names without
        its suffix or as a directory, no directory with a package.json. None where the tree holds one, and
        for a path into a lent directory, which the install holds."""
        plain = written.split("?", 1)[0].split("#", 1)[0]
        exact = posixpath.normpath(posixpath.join(posixpath.dirname(name), plain))
        if es_modules.resolve(plain, name, files) is not None or posixpath.join(exact, "package.json") in files:
            return None
        return None if any(exact == directory or exact.startswith(directory + "/") for directory in lent) else exact

    def holds(text, name, files):
        """findings of a file of a tree with the files ``files``, and with them what it loads by a relative
        path that the tree does not hold, under the key ("absent", the path): code that is only there once
        a check runs is not the candidate's."""
        found_here = findings(text, name if script(name) else name + ".js", lent, listed)
        if found_here is None:
            return None
        held = dict(found_here[0])
        for written, at in found_here[2]:
            gone = absent(name, written, files)
            if gone is not None:
                held.setdefault(("absent", gone, "", False), [
                    prompts.render("shared.own_release.found.absent", specifier=_specifier(written)), at])
        return held, found_here[1], found_here[2]

    def loads(name, written):
        """The files of the candidate that the relative path ``written`` in the file ``name`` may load: the
        file of exactly that name, which Node takes first whatever its suffix, and the script the path names
        without its suffix or as a directory."""
        exact = posixpath.normpath(posixpath.join(posixpath.dirname(name), written.split("?", 1)[0]))
        return {target for target in (exact, es_modules.resolve(written.split("?", 1)[0], name, new["files"]))
                if target in new["files"] and not target.lower().endswith(_NOT_RUN)}

    pending = [name for name, entry in sorted(new["files"].items())
               if entry.get("kind") == "source" and script(name) and not same(name)]
    reached, read, packages, carried = {}, {}, {}, False
    while True:
        if not pending and not carried:
            # What a carried source file loads by its path is the author's too where the author changed it: a
            # file of another name than a script's, or a script that is no source file by its place.
            carried = True
            others = {name for name in new["files"] if not same(name) and name not in read and name not in reached
                      and not name.lower().endswith(_NOT_RUN)}
            kept = [name for name, entry in sorted(new["files"].items())
                    if entry.get("kind") == "source" and script(name) and same(name)] if others else []
            for name in kept[:MAX_AUTHORED_FILES]:
                text = _text(Path(root) / name)
                try:
                    imports = es_modules.read(text, name)["imports"] if text is not None else ()
                except (RecursionError, MemoryError):
                    imports = ()
                for item in imports:
                    if item["specifier"] is not None and es_modules.is_relative(item["specifier"]):
                        pending += sorted(loads(name, item["specifier"]) & others)
        if not pending:
            break
        name = pending.pop(0)
        if name in read or name in reached:
            continue
        if len(read) >= MAX_AUTHORED_FILES:
            reached[name] = [prompts.render("shared.own_release.unread.too_many", files=MAX_AUTHORED_FILES)]
            continue
        text = _text(Path(root) / name)
        # A file that Node runs as JavaScript whatever its name says is read as that.
        found_here = holds(text, name, new["files"]) if text is not None else None
        if found_here is None:
            # A file that is not read cannot be cleared: a script, a file without a suffix, and a file of any
            # name that is no text (a link, no UTF-8, too large), which Node runs all the same when a script
            # loads it by its path. Only a text of another suffix that does not read as code to its end is
            # passed over: it is most often no code at all (a style sheet, a page of words).
            if text is None:
                reached[name] = [prompts.render("shared.own_release.unread.no_text", bytes=MAX_AUTHORED_BYTES)]
            elif script(name) or "." not in posixpath.basename(name):
                try:
                    two_ways = es_modules.two_ways(text, name if script(name) else name + ".js")
                except (RecursionError, MemoryError):
                    two_ways = None
                reached[name] = [prompts.text("shared.own_release.unread.not_to_its_end") if two_ways is None else
                                 prompts.render("shared.own_release.unread.two_ways", line=two_ways)]
            continue
        read[name] = found_here
        for written, _ in found_here[2]:  # what it loads by its path: a file of any name and of any kind
            pending += sorted(target for target in loads(name, written) if not same(target))

    def of_package(directory):
        """({a name or a path: the original source files of the package at ``directory`` that held it},
        {such a file: how many constructs of each kind it held})."""
        if directory not in packages:
            held, counted = {}, {}
            names = [name for name, entry in sorted(old["files"].items()) if entry.get("kind") == "source" and script(name)
                     and _package(name, old["files"]) == directory][:MAX_PACKAGE_FILES]
            for name in names:
                text = before.text(name)
                earlier = holds(text, name, old["files"]) if isinstance(text, str) else None
                for key in (earlier[0] if earlier else {}):
                    held.setdefault(key[:2], set()).add(name)
                counted[name] = {kind: len(at) for kind, at in earlier[1].items()} if earlier else {}
            packages[directory] = held, counted
        return packages[directory]

    def moved(name, key):
        """Whether the name or path ``key`` that the authored file ``name`` holds is one that moved inside its
        package: no more files of the package hold it now than original files of it held it."""
        directory = _package(name, old["files"])
        holders = of_package(directory)[0].get(key[:2])
        if not holders:
            return False
        now = {held for held in holders if same(held)}
        now |= {other for other, (held, _, _) in read.items()
                if _package(other, old["files"]) == directory and any(item[:2] == key[:2] for item in held)}
        return len(now) <= len(holders)

    def in_package(name, kind):
        """(how many constructs of ``kind`` the package of the file ``name`` holds now, how many its original
        files held): what was carried as it was, and what the authored files of the package hold."""
        directory = _package(name, old["files"])
        counted = of_package(directory)[1]
        now = sum(counts.get(kind, 0) for held, counts in counted.items() if same(held))
        now += sum(len(kinds.get(kind, ())) for other, (_, kinds, _) in read.items() if _package(other, old["files"]) == directory)
        return now, sum(counts.get(kind, 0) for counts in counted.values())

    for name, (held, kinds, _) in sorted(read.items()):
        if not held and not kinds:
            continue
        was = before.text(name)
        if was is False:
            # What it holds cannot be compared with what the original's file held: said as that, and not as new.
            reached[name] = [prompts.render("shared.own_release.not_compared", found="; ".join(
                [*("%s (line %d)" % tuple(said) for said in held.values()),
                 *("%s (%s)" % (MEANING[kind], _lines(kinds[kind])) for kind in KINDS if kind in kinds)][:MAX_FOUND]))]
            continue
        earlier = holds(was, name, old["files"]) if isinstance(was, str) else None
        had, had_kinds = (earlier[0], earlier[1]) if earlier else ({}, {})
        # A name or a path that moved from one file of the package to another is the original's own. Not the
        # project's own name beside a release, which only the file that imported it before may import.
        said = ["%s (line %d)" % tuple(words) for key, words in held.items()
                if key not in had and not (not key[3] and moved(name, key))]
        told, here_text = [], None
        for kind in KINDS:
            here, there = len(kinds.get(kind, ())), len(had_kinds.get(kind, ()))
            if here <= there:
                continue
            # A construct may move between the files of its package too, as a name may: the package may not
            # hold more of a kind than it held.
            now, then = in_package(name, kind)
            if now > then:
                here_text = _text(Path(root) / name) if here_text is None else here_text
                told.append(prompts.render("shared.own_release.found.more_of_a_kind", kind=MEANING[kind], here=here,
                                           lines=_lines(kinds[kind]), original=there, now=now, then=then,
                                           written=_written(here_text, kinds[kind])))
        if told:
            # What the one who is told can keep: the constructs the original's file held, as they are written
            # there. A construct of another kind is new, also where it does what one of those did.
            if not isinstance(was, str):
                told.append(prompts.text("shared.own_release.held.no_file"))
            elif not had_kinds:
                told.append(prompts.text("shared.own_release.held.none"))
            elif name in readable and old["files"][name].get("kind") == "source":
                told.append(prompts.render("shared.own_release.held.written", held="; ".join(
                    "%s: %s" % (MEANING[kind], _written(was, had_kinds[kind])) for kind in KINDS if kind in had_kinds)))
            else:
                # A file the author is not lent (a test, what the verifier keeps, another's source): how many, and no line.
                told.append(prompts.render("shared.own_release.held.counted", held="; ".join(
                    "%s: %d" % (MEANING[kind], len(had_kinds[kind])) for kind in KINDS if kind in had_kinds)))
        said += told
        if said:
            reached[name] = said[:MAX_FOUND] + (["and %d more" % (len(said) - MAX_FOUND)] if len(said) > MAX_FOUND else [])
    return reached


def issue(reached):
    """The issue a comparison reports for ``reached`` (reach's): a defect of the candidate that names, for
    each file, what was found in it, at which line, and which release that reaches, so that its author
    knows what to take out (``reaches`` has every file; the text names the first MAX_NAMED).

    What the text and the findings hold of the candidate's own writing: a specifier, a pattern and a
    file's path where they are plain (_plain), a count of characters where they are not, and lines of its
    source between backticks, escaped (_quoted). Nothing else: the rest is fixed words, lines, counts and
    what the install says of a release. ``paths`` and the keys of ``reaches`` are the files' paths as
    they are, as every issue's are."""
    named = sorted(reached.items())[:MAX_NAMED]
    return {"code": CODE,
            "detail": (prompts.text("shared.own_release.issue") + " "
                       + "; ".join((name if _plain(name) else "a file whose path is not plain (%d characters; the issue's "
                                    "paths name it)" % len(name)) + ": " + ", ".join(found) for name, found in named)
                       + ("; and %d more files" % (len(reached) - len(named)) if len(reached) > len(named) else "") + "."),
            "paths": sorted(reached),
            "reaches": {name: list(found) for name, found in sorted(reached.items())}}
