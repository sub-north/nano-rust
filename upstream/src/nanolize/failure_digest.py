# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed check's own report says went wrong, reduced to a closed vocabulary.

A check's private output names the failing cases and their errors. An author may learn where
its own code failed, never what a test wrote, and the channel must stay narrow: the candidate
runs inside the check process, so anything it can put into an exception could otherwise carry
verifier files back to the author. An error is therefore reported without free text:

    {"type": <builtin exception name or "Exception">, "origin": ..., "where": "<candidate file>:<line> in <function>"}

- ``type`` may also be ``Failed`` (a test failed itself with pytest.fail) or ``Timeout`` (a test
  ran out of the time pytest-timeout gave it; a check that ran out of the harness's own limit is
  the repair policy's ``timed_out_beyond_baseline`` instead). Both are pytest's own: an exception
  class of the project that happens to be called Timeout or Failed is an ``Exception``, as any
  class of a module is whatever its name ends in.
- ``type`` is ``DependencyUnresolved`` where a check's output holds pip's own lines for
  requirements it could not resolve (no distribution satisfies one, or they conflict). That is no
  exception, and nothing of pip's wording is kept: ``requirement`` is what the tree's own
  pyproject.toml declares under the name pip gives, read as the candidate's commit held the
  file, with ``declared`` (``build-system`` or ``project``) and, where pip says it, how many
  ``versions`` it found. A name the tree does not declare leaves the error without one. Two
  fields more say what the whole requirement is, for the comparison with the original's
  (COMPARED): no author sees them.
- ``origin`` is the owner of the frame that raised: ``candidate``; ``library`` (other code, called
  from a candidate frame); ``verifier`` (a test or another verifier-owned file); ``other``. For
  an unresolved requirement that the tree's pyproject.toml declares, repair_policy says whose
  it is, by the requirement and not by the file (in a rewrite job the candidate's file is its
  author's, never the original's). The baseline records what the original's pyproject.toml
  declares, table by table, and only the tables that state their requirements completely
  (declared_requirements). ``environment``: the original declares the same requirement in the
  same table (the same once both are in one normal form, _normal), so that the place where the
  check ran cannot provide what the original itself requires, which is nothing a candidate
  did. ``candidate``: the record holds that table, and in it no requirement of that name, or
  only ones that certainly allow other versions (_releases). It stays ``other`` wherever
  nothing certain is known: no record, an original that states its requirements elsewhere
  (setup.py, setup.cfg, ``dynamic``, a tool's own table) or whose file does not parse, and a
  requirement of that name that is written otherwise and may mean the same.
- ``where`` is the innermost frame in a candidate file, when the traceback has one. The candidate
  writes the text this is read from, so each part is held to what a real frame can be: the path
  is a regular Python file of plain name segments, inside the tree and no larger than a source
  file may be, that was there before the check started (one the check created is not the
  candidate's source) and, where the tree is a Git checkout, that its index tracks (a candidate
  is a commit: a file a check of an earlier comparison left in the tree is none of it, however
  old it has become); the line is a line of that file; the function is a name that file
  defines (or one of the interpreter's labels), else it is left out. A file is examined only
  after it is known to be a regular file: what a frame names is never opened otherwise (a pipe
  would block, a link would lead out of the tree). Without the tree the check ran in, no place
  is reported at all. An absolute frame path may spell that tree as given or as resolved (a
  process's working directory is the resolved path, so on macOS a tree under /var runs as
  /private/var).
- ``missing`` is what an ImportError or ModuleNotFoundError says could not be imported, or what an
  AttributeError says a module does not have: a dotted module name, or ``module.name``. It is read
  from the message, so the candidate can write it; an author sees it only when the failed check
  itself names it. For a behavior check that is its static import evidence (repair_policy keeps
  the names it lists and drops the rest). A check the owner wrote for the candidate to satisfy
  (an installation or delivery check) is its command, so there it is the names the command's own
  program imports or reads from what it imports (repair_policy.owner_check_errors): the
  candidate, which runs inside the check and writes the message, can then only choose one of
  those few names, or a package above one.
- ``missing_member`` is what an AttributeError says an object of a class, or the class itself,
  does not have: ``Class.name``, the class by its bare name (missing_member). Only for an
  error that no frame of the candidate's raised, itself or through other code it called (OWN):
  there the check read the member. An AttributeError that the candidate's code raises on its
  own object is a bug of the candidate and is told as one, by its type and its place. It is
  read from the message, so the candidate can write it, and no author sees the field. For a behavior check
  it becomes a ``missing`` name, ``module.Class.name``, only where the frozen scope evidence
  shows two things: that the failed check itself imports a class of that name, and that the
  original's class binds that member (static_imports.class_members, recorded when the baseline
  is captured). So the candidate can only choose among the members of the classes the check
  imports, which a repair reads in the original files it is lent. A check the owner wrote keeps
  none: nothing says what the original binds there.
- ``coupling`` is ``private_structure`` for a behavior check's error whose ``missing`` name has a
  private part that the job's external contract does not state, by the one rule a conversion and
  the freeze audit judge a test's names by (graph_contract.unstated_private: a leading
  underscore, other than a ``__name__``, an Enum's ``_name_``, ``_`` alone and a namedtuple's
  method; a member that a listed module stands for and a name stated for a kept check are
  none): the check reads a name of the original
  that no contract states, a module's or a class's. Not for an error that came out of the
  candidate's own code (OWN): the check did not read the name then. Such a failure says
  that the candidate lacks that name, not that a behavior it kept the name for has changed.
  repair_policy sets it, for the module form and the class form alike.
- ``phase`` is ``setup`` or ``teardown`` for an error a fixture raised before the test or after it,
  and absent for an error of the test itself. pytest's case report words such an error as
  ``failed on setup with "<the exception's line>"``: the type, what is missing and the optional
  message are read from that line, by the rules of every other error. A closed field, like the
  others: only pytest's own wrapping at the start of the message sets it. A test that asks for a
  fixture nobody defines states no exception, and has no error. A check's plain output is not read
  for such errors (from_output): only a case report says them. Where a test failed and its teardown
  then raised, the case keeps the error the test itself showed (leaf_test_validity.parse_junit).
- ``missing_file`` is the file that a FileNotFoundError, NotADirectoryError or IsADirectoryError
  raised outside the candidate's own code says could not be opened, as a path from the top of the
  tree the check ran in (missing_file). It is read from the message, so the candidate can write
  it, and is held to what the name of a data or configuration file can be (data_file): inside
  the tree, name segments, no Python file, no test, nothing below a directory no inspection
  enters (Git's, nanolize's own state, environments, build outputs). A name may start with a
  dot (a project keeps templates in ``.meta``), but then the path is none that other tools run
  or obey (rewrite.acted_on: a workflow under ``.github``, an editor's or an agent's settings),
  which no candidate holds, and none of Git's own (``.gitignore``). An author sees it only on evidence of the comparison
  (repair_policy.told_missing_file). A path of plain names: where the candidate's files differ
  from the original's there (the comparison's changed files); for a file that is missing, that
  is a file the original has. A path with a hidden name: only where the original holds the
  file and the candidate does not. So the candidate can only choose among the names of the
  original's data and configuration files, which the owner allows a repair to be told, and
  its own.
- ``missing_tail`` stands in its place for a path that lies outside the tree (a test that runs
  the project in a temporary copy): digests of what that path ends with, one for each end of
  two names or more (missing_tail), and no name of it: such a path holds the names of a
  user's own directories, and a result is a saved record. No author sees the field, and
  nothing of it is ever told: where exactly one file below a directory that the original
  holds and the candidate lacks has the digest of its whole path among them, repair_policy
  names that file, by the original's own path, as ``missing_file``.
- ``operation``, ``value`` and ``other_value`` say what the interpreter's own message says of a
  value of the wrong kind (shape): the operation that failed, from a closed list (OPERATIONS:
  ``len`` for ``object of type 'NoneType' has no len()``), the built-in type of the value it
  was applied to and, where the message names two types (two operands, a container and its
  index), the second. A type is told only by a name of a closed table (VALUES), as the
  interpreter spells it; any other name leaves the field out (a class of the project that is
  called ``list`` is told as one: the message has the name alone). The message must be one of
  the interpreter's fixed sentences and nothing else, one line, of a TypeError (for
  ``attribute``, of an AttributeError), on Python 3.11 to 3.14. The candidate can raise an
  error with such a message, so the fields are no proof; they can say nothing but those few
  words. They tell apart errors that were one error before, so where a check has more distinct
  errors than it reports, the errors are counted and ranked without them, and an error of the
  list keeps each of them that every error counted under it had with the same value
  (summarize).
- A check of an installed copy runs files outside the tree (site-packages). A frame there is the
  candidate's when the installed file has the bytes of the tree's file at the same path (or
  below ``src``): the line is then that file's line (``installed``).
- A check runs the candidate's code with the tree and its Git index in reach: it can make a file,
  rename a directory (the files in it keep their change time) and stage either. What is in the
  tree or in the index after the check therefore does not say what the candidate is. A caller
  that listed the tree's files before the check ran passes that listing (``tracked``: the names,
  or each name with the digest of its bytes); a frame's file must then be one of them, with
  those bytes. An installation check always does (the copy as it was made, with every file's
  digest), and takes its start once, before the first step.
- A test file or conftest that no longer imports has no failing case of its own: pytest reports
  the file ("collection failure" in a case report, "ERROR collecting" or "ImportError while
  loading conftest" in its output). There, and only there, the error is read from the last ``E``
  line of pytest's report, which is the exception the import raised, under the same rules.
- A failure of a Node test runner (vitest, the Node test runner, any program that prints a Node stack)
  is read into the same record by the same rules, and adds nothing to what an author can learn.
  A frame is a line of a Node stack (``at name (file:line:column)``) or of vitest's own
  (``❯ name file:line:column``); such a stack names the raising frame first, so it is read from its
  end. A frame's file is the candidate's under every rule above, with a suffix of Node source in
  place of ``.py`` (ecosystems) and without the declaration files; a test file and a test runner's
  configuration are the verifier's. The line is a line of that file and the column is dropped; the
  function is the frame's last name, where the file declares a function, a method or a class of
  that name (es_modules), else it is left out. ``type`` is one of the names above or one of
  JavaScript's own built-in errors (JS_ERRORS), and ``Exception`` for anything else, ``Error``
  itself included. Node writes an error's code after its name (``TypeError [ERR_X]:``) and its
  test runner wraps what a test raised (``cause:``): the name is read there, and only where the
  text holds a Node frame and no Python one. ``missing``, ``missing_file`` and the fields of a
  wrongly shaped value are read from Python's own sentences and are never set for such a failure.
  A Python traceback is read exactly as before: the Node rules apply only to a text that has none.
- Messages are not reported. An owner who trusts the author runner can ask for the message of an
  error the candidate itself raised (``messages=True``): one bounded line that passes the same
  text filter knowledge does.
- What a failed assertion compared is no part of an error and is never read here. Where the owner
  lets a repair read the original, the repair's feedback states it for a few failing cases, by
  other code and under limits of its own (assertion_feedback).
"""
from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import os
import re
import stat
import subprocess
import tomllib
from pathlib import Path, PurePosixPath

from .check_scope import MAX_SOURCE_BYTES
from .repository import classify, is_private_state, is_skipped_dir, recovered_test

MAX_ERRORS = 5       # distinct errors reported per failed check
MAX_MESSAGE = 200    # characters of a message, when messages are asked for
MAX_PATH = 200
MAX_FUNCTION = 80
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ABSOLUTE_PATH = re.compile(r"(?<![\w.~<>-])(?:[A-Za-z]:[\\/]|~[\\/]|/)[^\s'\"<>|,;:()\[\]{}]+")
# pytest: "path.py:12: in function" (short entries), "path.py:12: " and "path.py:12: SomeError" (long entries).
# A line number has at most seven digits: a longer run of digits is text, not a place.
_PYTEST_FRAME = re.compile(r"^([^\s:][^:\n]*\.py):(\d{1,7}):(?: in (\S+)| [A-Za-z_][\w.]*| ?)$", re.M)
_PYTHON_FRAME = re.compile(r'^\s*File "([^"\n]+)", line (\d{1,7}), in (\S+)', re.M)
# A frame of a Node stack and of vitest's report: the raising frame first. The name before the place is the
# function's (``Module.div``, ``new Stack``, ``async load``, ``Object.<anonymous>``), where there is one.
_NODE_FRAME = re.compile(r"^[ \t]*at (?:async )?(?:([^\n()]{1,200}?) \()?((?:file://)?[^\s()]{1,%d}?):(\d{1,7}):\d{1,7}\)?[ \t]*$"
                         % (2 * 200), re.M)
_VITEST_FRAME = re.compile(r"^[ \t]*❯ (?:([^\n]{1,200}?) )?([^\s:][^\s:]{0,%d}\.[cm]?[jt]sx?):(\d{1,7}):\d{1,7}[ \t]*$" % (2 * 200), re.M)
_JS_NAME = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]{0,79}\Z")
# JavaScript's built-in errors that are no Python built-in of the same name; the others (TypeError,
# SyntaxError, ReferenceError, AssertionError) are told by that name already.
JS_ERRORS = frozenset({"RangeError", "EvalError", "URIError", "AggregateError"})
# Where a Node failure states the type of what was raised: the line of the error, with the code Node writes
# after the name, also as the cause its test runner wraps.
_JS_RAISED = re.compile(r"^[ \t]*(?:cause: |Uncaught |\[cause\]: )?((?:[A-Za-z_$][\w$]{0,79}\.)*[A-Za-z_$][\w$]{0,79})"
                        r"(?: \[[A-Z][A-Z0-9_]{0,60}\])?(?::|$)", re.M)
MAX_JS_BLOCK = 60  # lines after an error's line of a plain output in which its stack is looked for
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,99}\Z")  # one name of a candidate file's path
_TYPE = re.compile(r"^(?:[A-Za-z_]\w{0,79}\.)*([A-Za-z_]\w{0,79})(?::|$)")
# What a frame calls its function: a name, a dotted name, or one of the interpreter's own labels. ASCII only.
_IDENTIFIER = re.compile(r"(?:<(?:module|lambda|listcomp|dictcomp|setcomp|genexpr)>"
                         r"|[A-Za-z_][A-Za-z0-9_]*(?:\.(?:<locals>|[A-Za-z_][A-Za-z0-9_]*)){0,6})\Z")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_NO_MODULE = re.compile(r"No module named '([^'\n]{1,%d})'" % MAX_PATH)
_NO_NAME = re.compile(r"cannot import name '([^'\n]{1,%d})' from '([^'\n]{1,%d})'" % (MAX_FUNCTION, MAX_PATH))
_NO_ATTRIBUTE = re.compile(r"module '([^'\n]{1,%d})' has no attribute '([^'\n]{1,%d})'" % (MAX_PATH, MAX_FUNCTION))
# How the interpreter words an AttributeError for an object of a class, and for the class itself.
_NO_MEMBER = re.compile(r"(?:'([^'\n]{1,%d})' object|type object '([^'\n]{1,%d})') has no attribute '([^'\n]{1,%d})'"
                        % (MAX_FUNCTION, MAX_FUNCTION, MAX_FUNCTION))
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_IMPORT_ERRORS = frozenset({"ImportError", "ModuleNotFoundError"})
OWN = frozenset({"candidate", "library"})  # the origins of an error that came out of the candidate's own code
# pip's own lines for requirements it could not resolve: no distribution satisfies one (with the
# versions it found), or they conflict. Each stands on a line of its own; pip indents what a build's
# own pip printed.
DEPENDENCY = "DependencyUnresolved"  # the type of that error: no exception, pip's verdict
# The first of them lists every version pip found, however many: the line is read whole, and of the
# list only how many there are.
_PIP_NO_VERSION = re.compile(r"^[ \t]*ERROR: Could not find a version that satisfies the requirement ([^\n]*)$", re.M)
_PIP_NO_DISTRIBUTION = re.compile(r"^[ \t]*ERROR: No matching distribution found for ([^\n]*)$", re.M)
_PIP_IMPOSSIBLE = re.compile(r"^[ \t]*ERROR: ResolutionImpossible\b", re.M)
_PIP_VERSIONS = re.compile(r"\(from versions: ([^()\n]*)\)")
_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?)(?![A-Za-z0-9._-])")
MAX_REQUIREMENT = 120  # characters of a requirement as an error and the baseline's record show it
MAX_DECLARED = 500     # names under which one table of the baseline's record holds requirements
MAX_SAME_NAME = 8      # requirements under one name in one table of it (one for each marker)
MAX_VERSIONS = 99      # the most versions an error says pip found
MAX_PRINTED = 4000     # characters of a requirement as pip printed it that are compared with what is declared
PYPROJECT = "pyproject.toml"
TABLES = ("build-system", "project")  # where a pyproject.toml declares requirements, as an error's ``declared`` names them
# What an error of an unresolved requirement holds for the comparison with the original's and no
# author sees: the digest of the whole requirement in its normal form, and the releases it allows.
COMPARED = ("requirement_sha256", "requirement_releases")
_EXTRAS = re.compile(r"\s*\[([^\]\n]*)\]")
_MARKER_PART = re.compile(r"""'[^'\n]*'|"[^"\n]*"|[<>=!~]=?=?|[()]|[^\s'"<>=!~()]+""")
# One version clause whose releases are plain to say: an operator and a release of numbers, each of
# a version's length and no more of them than a version has (the file is its author's to write, and
# a run of thousands of digits is no number the interpreter converts).
_CLAUSE = re.compile(r"(~=|==|>=|<=|>|<)(\d{1,9}(?:\.\d{1,9}){0,9})(\.\*)?\Z")
MAX_RELEASES = 80  # characters of the releases a requirement allows, as they are recorded
# One name of a data file's path: as _SEGMENT, and it may start with a dot (never "." or "..").
_FILE_SEGMENT = re.compile(r"(?!\.{1,2}\Z)[A-Za-z0-9_.][A-Za-z0-9_.+-]{0,99}\Z")
_FILE_ERRORS = frozenset({"FileNotFoundError", "NotADirectoryError", "IsADirectoryError"})
_NO_FILE = re.compile(r"\[Errno \d{1,3}\] [^:\n]{1,80}: '([^'\n]{1,4096})'")  # how the interpreter words an OSError with a path
_PYTHON_SOURCE = frozenset({".py", ".pyi", ".pyw", ".pyx", ".pxd"})
# pytest's own failure, as a case report (Failed) or a traceback's last line (_pytest.outcomes.Failed) states
# it, and pytest-timeout's in its old and its new wording. A class of another module with that name is neither.
_FAILED = re.compile(r"(?:(?:_pytest\.outcomes|pytest)\.)?Failed(?::|$)")
_TIMEOUT = re.compile(r"(?:(?:_pytest\.outcomes|pytest)\.)?Failed: Timeout \(?>\d")
_COLLECTION = "collection failure"  # the message of pytest's case report for a file it could not collect
# How pytest's case report words an error a fixture raised before the test or after it: the exception's
# own line inside this wrapping (pytest 7 and later).
_PHASE = re.compile(r'failed on (setup|teardown) with "')
_COLLECTING = re.compile(r"^(?:_+ ERROR collecting [^\n]* _+|ImportError while loading conftest '[^'\n]*'\.)$", re.M)
_SECTION = re.compile(r"^(?:=+ [^\n]* =+|_+ [^\n]* _+|!+ [^\n]* !+)$", re.M)  # where a section of pytest's output ends
# pytest-timeout before it ends the process; the first banner follows pytest's progress text on its line.
_TIMEOUT_BANNER = re.compile(r"^[^\n+]*\+{5,} Timeout \+{5,}$", re.M)
_STACK = re.compile(r"^~{5,} Stack of ([^\n]*?) ~{5,}$", re.M)
_BUILTIN_ERRORS = frozenset(name for name, value in vars(builtins).items()
                            if isinstance(value, type) and issubclass(value, BaseException))
# The built-in types an error's ``value`` and ``other_value`` may name, each as the interpreter spells it in a
# message, and the operations its ``operation`` may name (shape). Closed: nothing else is ever told.
VALUES = frozenset({
    "NoneType", "bool", "int", "float", "complex", "str", "bytes", "bytearray", "list", "tuple", "dict", "set", "frozenset",
    "range", "dict_keys", "dict_values", "dict_items", "map", "filter", "zip", "generator", "coroutine",
    "function", "method", "builtin_function_or_method", "module", "type"})
OPERATIONS = ("len", "subscript", "iterate", "call", "attribute", "operand", "compare", "unpack", "contains", "context",
              "await", "hash", "format", "integer", "number", "string", "path")
SHAPE = ("operation", "value", "other_value")  # the fields of an error that shape reads
_QUOTED, _BARE = r"'(?P<%s>[^'\n]{1,80})'", r"(?P<%s>[^\s'\"()]{1,80})"  # a type's name in a message: quoted, bare
# How the interpreter, and the standard library where it refuses an argument's type, word an operation
# on a value that does not support it (Python 3.11 to 3.14), each the whole of a TypeError's message.
# ``value`` is the type the operation was applied to, ``other`` (``bare`` where the sentence does not
# quote it) the type of the other value the sentence names (an error's ``other_value``),
# ``container`` a sequence named by the word the sentence has for it (_CONTAINERS).
_SHAPES = tuple((operation, re.compile(form)) for operation, form in (
    ("len", r"object of type %s has no len\(\)" % (_QUOTED % "value")),
    ("subscript", r"%s object is not subscriptable" % (_QUOTED % "value")),
    ("subscript", r"%s object (?:does not|doesn't) support item (?:assignment|deletion)" % (_QUOTED % "value")),
    ("subscript", r"(?P<container>list|tuple|string|byte|bytearray|range) indices must be integers(?: or slices)?, "
                  r"not (?:%s|%s)" % (_QUOTED % "other", _BARE % "bare")),
    ("iterate", r"%s object is not (?:iterable|an iterator|reversible)" % (_QUOTED % "value")),
    ("iterate", r"Value after \* must be an iterable, not %s" % (_BARE % "value")),
    # The same of a call's starred argument: the sentence starts with the function's name, which is not read.
    ("iterate", r"[^\s()]{1,%d}\(\) argument after \* must be an iterable, not %s" % (MAX_PATH, _BARE % "value")),
    # Since Python 3.12 a module that holds a callable of its own name is followed by a suggestion.
    ("call", r"%s object is not callable(?:\. Did you mean: '[^'\n]{1,%d}'\?)?" % (_QUOTED % "value", MAX_PATH)),
    ("operand", r"unsupported operand type\(s\) for [^:'\n]{1,20}: %s and %s" % (_QUOTED % "value", _QUOTED % "other")),
    ("operand", r"bad operand type for (?:unary [-+~]|abs\(\)): %s" % (_QUOTED % "value")),
    ("operand", r'can only concatenate (?P<container>str|list|tuple) \(not "(?P<other>[^"\n]{1,80})"\) to '
                r"(?:str|list|tuple)"),
    ("operand", r"can't concat %s to (?P<container>bytes|bytearray)" % (_BARE % "bare")),
    ("operand", r"can't multiply sequence by non-int of type %s" % (_QUOTED % "other")),
    ("compare", r"'[^'\n]{1,3}' not supported between instances of %s and %s" % (_QUOTED % "value", _QUOTED % "other")),
    ("unpack", r"cannot unpack non-iterable %s object" % (_BARE % "value")),
    ("contains", r"argument of type %s is not (?:a container or )?iterable" % (_QUOTED % "value")),
    ("contains", r"'in <(?P<container>string)>' requires string as left operand, not %s" % (_BARE % "bare")),
    ("context", r"%s object does not support the (?:asynchronous )?context manager protocol"
                r"(?: \(missed __a?(?:enter|exit)__ method\))?"
                r"(?: but it supports the (?:asynchronous )?context manager protocol\. Did you mean to use '(?:async )?with'\?)?"
                % (_QUOTED % "value")),
    ("await", r"object %s can't be used in 'await' expression" % (_BARE % "value")),
    ("await", r"%s object can't be awaited" % (_QUOTED % "value")),
    ("hash", r"unhashable type: %s" % (_QUOTED % "value")),
    ("hash", r"cannot use %s as a (?:dict key|set element) \(unhashable type: '(?P=value)'\)" % (_QUOTED % "value")),
    ("format", r"unsupported format string passed to %s\.__format__" % (_BARE % "value")),
    ("integer", r"%s object cannot be interpreted as an integer" % (_QUOTED % "value")),
    ("number", r"must be real number, not %s" % (_BARE % "value")),
    ("number", r"int\(\) argument must be a string, a bytes-like object or a real number, not %s" % (_QUOTED % "value")),
    ("number", r"float\(\) argument must be a string or a real number, not %s" % (_QUOTED % "value")),
    ("string", r"expected string or bytes-like object, got %s" % (_QUOTED % "value")),
    ("string", r"the JSON object must be str, bytes or bytearray, not %s" % (_BARE % "value")),
    ("path", r"expected str, bytes or os\.PathLike object, not %s" % (_BARE % "value")),
    ("path", r"[a-z_0-9]{1,30}: path should be string, bytes(?:, os\.PathLike)?(?:, integer)? or (?:os\.PathLike|integer|None), "
             r"not %s" % (_BARE % "value")),
    ("path", r"join\(\) argument must be str, bytes, or os\.PathLike object, not %s" % (_QUOTED % "value")),
    ("path", r"argument should be a str or an os\.PathLike object where __fspath__ returns a str, not %s" % (_QUOTED % "value")),
))
_CONTAINERS = {"string": "str", "byte": "bytes"}  # the words a message has for a sequence that are not its type's name
# An AttributeError's whole message for an object of a class: with what Python 3.13 adds where an attribute
# was set, and with the name the interpreter may suggest.
_ATTRIBUTE_SHAPE = re.compile(r"%s object has no attribute '[^'\n]{1,%d}'(?: and no __dict__ for setting new attributes)?"
                              r"(?:\. Did you mean: '[^'\n]{1,%d}'\?)?" % (_QUOTED % "value", MAX_FUNCTION, MAX_FUNCTION))
# The standard library's exception classes whose names neither end as an error's does nor start with a
# capital, each as a traceback prints it (module and qualified name; curses.error is _curses.error
# there). socket.timeout is printed so before Python 3.10 and sre_constants.error before 3.7. A closed
# list, not a rule on the name: "log.error: ..." is a line a test may print, and no class.
_STDLIB_ERRORS = frozenset({
    "re.error", "sre_constants.error", "socket.gaierror", "socket.herror", "socket.timeout", "struct.error", "zlib.error",
    "signal.itimer_error", "termios.error", "_curses.error", "_curses_panel.error", "_dbm.error", "_gdbm.error",
    "audioop.error", "nis.error", "ftplib.error_reply", "ftplib.error_temp", "ftplib.error_perm", "ftplib.error_proto",
    "poplib.error_proto", "imaplib.IMAP4.error", "imaplib.IMAP4.abort", "imaplib.IMAP4.readonly"})


def sanitize(text, limit=MAX_MESSAGE):
    """One bounded line without control characters or absolute paths."""
    text = _ABSOLUTE_PATH.sub("<path>", _CONTROL.sub(" ", str(text or "")))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def error_type(message, declared=None):
    """A builtin exception name, "Exception" for any other error type, "Failed" or "Timeout" for
    pytest's own (_FAILED, _TIMEOUT), None when none is stated.

    Only the report's own first message line (or its declared type) is read: an ``E`` line further
    down a failure can quote text a test wrote. A name is an error type when it ends as one
    (KeyError, MyFailure), is a class of a module (requests.exceptions.Timeout, queue.Empty) or is
    one of the standard library's lower-case exception classes (re.error, socket.gaierror:
    _STDLIB_ERRORS); a bare word before a colon (Note: ...) is not, nor is any other dotted name
    in lower case (pkg.value: 3).
    """
    first = str(message or "").strip().splitlines()[:1]
    if declared:
        match = _TYPE.match(str(declared).strip())
    elif first and first[0].startswith(("assert ", "assert(")):
        return "AssertionError"
    elif first and _TIMEOUT.match(first[0]):
        return "Timeout"
    elif first and _FAILED.match(first[0]):
        return "Failed"
    else:
        match = _TYPE.match(first[0]) if first else None
    if not match:
        return None
    name = match.group(1)
    if re.search(r"(Error|Exception|Exit|Interrupt|Warning|Failure)$", name):
        return name if name in _BUILTIN_ERRORS else "Exception"
    if match.start(1) and name[:1].isupper() or match.group().rstrip(":") in _STDLIB_ERRORS:
        return "Exception"
    return None


def _roots(root):
    """``root`` as given and, where that differs, as resolved: the two ways a traceback spells the tree."""
    if root is None:
        return ()
    given = PurePosixPath(str(root).replace("\\", "/"))
    try:
        real = PurePosixPath(os.path.realpath(root).replace("\\", "/"))
    except (OSError, ValueError):
        return (given,)
    return (given,) if real == given else (given, real)


_LABELS = frozenset({"<module>", "<lambda>", "<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>", "<locals>"})


def _facts(root, relative, cache):
    """What the file ``relative`` of ``root`` is, read once: None unless it is a regular file inside
    the tree (reached through no link, no larger than MAX_SOURCE_BYTES); else its change time, its
    number of lines, the names it defines (None when it does not parse) and the modules it imports."""
    if relative in cache:
        return cache[relative]
    cache[relative] = found = None
    target = Path(root) / relative
    try:
        status = os.lstat(target)
        inside = os.path.realpath(target) == os.path.join(os.path.realpath(root), *PurePosixPath(relative).parts)
        if not stat.S_ISREG(status.st_mode) or not inside or status.st_size > MAX_SOURCE_BYTES:
            return None
        data = target.read_bytes()
    except (OSError, ValueError):
        return None
    found = {"changed": status.st_ctime, "lines": data.count(b"\n") + (not data.endswith(b"\n")), "names": None, "imports": None,
             "sha256": hashlib.sha256(data).hexdigest()}
    if _node_source(relative):
        found["names"] = _declared_names(data, relative)
        cache[relative] = found
        return found
    try:
        tree = ast.parse(data.decode("utf-8"))
    except (UnicodeError, SyntaxError, ValueError, RecursionError):
        pass
    else:
        found["names"] = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        found["imports"] = ({alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
                            | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)})
    cache[relative] = found
    return found


def _node_source(relative):
    """Whether ``relative`` is a source file of the Node ecosystem by its name: one of its suffixes,
    and no declaration file (types alone: nothing of it runs)."""
    from . import ecosystems
    return ecosystems.of_path(relative) == "node" and not ecosystems.is_declaration(relative)


def _declared_names(data, relative):
    """The names of the functions, methods and classes a Node source file declares (es_modules), or
    None where the file was not read to its end: nothing is then known of what it declares."""
    from . import es_modules
    try:
        record = es_modules.read(data.decode("utf-8"), relative)
    except Exception:  # a reader without a parser: whatever it cannot take is a file whose names are unknown
        return None
    if not record.get("complete"):
        return None
    return {part for function in record.get("functions", [])
            for part in str(function.get("qualified") or function.get("name") or "").split("::") if part}


_TRACKED = "\0tracked"  # in a digest's cache: the paths the tree's Git index tracks
_BYTES = "\0bytes"      # there too: {path: sha256 its file had before the check ran}, where the caller knows that


def _tracked(root, cache):
    """The paths the Git index of the tree ``root`` tracks, read once; None when ``root`` is not the
    top of a Git checkout (a private copy without its repository, an export) or Git does not answer:
    nothing is known of what was committed then, and the other rules alone decide."""
    if _TRACKED in cache:
        return cache[_TRACKED]
    from .repository import committed, run_git
    # A plain export nanolize committed itself holds its repository in the tree, where the checks
    # write: what it tracks was read when it was committed, and Git is not asked there again.
    cache[_TRACKED] = found = committed(root)
    if found is not None:
        return found
    # Git fetches nothing for this: where it is left to find the repository (a tree no repository lists), that
    # can be one a check made of the tree, and one that calls itself a partial clone names the program to fetch with.
    try:
        top = run_git(Path(root), "rev-parse", "--show-toplevel", timeout=30, fetches=False)
        if top.returncode == 0 and os.path.realpath(os.fsdecode(top.stdout).strip()) == os.path.realpath(root):
            listed = run_git(Path(root), "ls-files", "-z", timeout=60, fetches=False)
            if listed.returncode == 0:
                found = {name.decode("utf-8", "surrogateescape") for name in listed.stdout.split(b"\0") if name}
    except (OSError, subprocess.SubprocessError):
        found = None
    cache[_TRACKED] = found
    return found


def tracked(root):
    """The paths the Git index of the tree ``root`` tracks now, or None (see _tracked): for a caller
    to read before it runs a check there and to pass on as ``tracked`` afterwards."""
    return _tracked(root, {})


_TEST_FILES = "\0collection"  # in a digest's cache: what the tree's pytest configuration collects
_NAMING = "\0naming"  # and how it names a test (repository.pytest_naming)


def _collected_test(root, relative, cache):
    """Whether the pytest configuration of the tree ``root`` collects ``relative`` as a test file
    though its name does not say so: it defines a test as that configuration names one. The
    configuration is read once; the file only when it could match."""
    from .repository import collected_as_test, pytest_collection, pytest_naming
    if _TEST_FILES not in cache:
        cache[_TEST_FILES], cache[_NAMING] = pytest_collection(root), pytest_naming(root)
    patterns, files = cache[_TEST_FILES]
    if not patterns and not files or _facts(root, relative, cache) is None:
        return False
    try:
        return collected_as_test(relative, (Path(root) / relative).read_bytes(), cache[_TEST_FILES], cache.get(_NAMING))
    except OSError:
        return False


def _is_test(root, relative, cache=None):
    """Whether ``relative`` is a test, by the rule the inventory uses (capabilities._test_file) read
    from the file itself: a nested module that is merely named test_*.py is production unless it
    imports pytest or unittest, and a file that is no test by its name is one where the project's
    own pytest configuration collects it (repository.collected_as_test). A file a conversion wrote
    for the tests it recovered is a test wherever it lies (repository.recovered_test).
    Unreadable: a test (nothing of it is then reported as a place)."""
    path = PurePosixPath(relative)
    if recovered_test(relative):
        return True
    if classify(relative) != "test":
        return root is not None and _collected_test(root, relative, {} if cache is None else cache)
    if len(path.parts) > 1 and path.name.startswith("test_") and classify(str(path.parent / path.name[5:])) != "test":
        facts = None if root is None else _facts(root, relative, {} if cache is None else cache)
        if facts is None or facts["imports"] is None:
            return True
        return any(name.split(".")[0] in {"pytest", "unittest"} for name in facts["imports"])
    return classify(relative) == "test"


def _installed_source(path, root, installed, cache):
    """The tree's file an installed file is a copy of, as a relative path, else None: the same path
    below ``root`` or below its ``src`` directory, with the same bytes. ``installed`` are the
    directories a build installs into; the installed file is opened only as a regular file that
    lies inside one of them and is no larger than a source file may be."""
    for base in installed:
        try:
            relative = path.relative_to(base)
        except ValueError:
            continue
        if ".." in relative.parts or not relative.parts or root is None:
            return None
        try:
            status = os.lstat(str(path))
            inside = os.path.realpath(str(path)) == os.path.join(os.path.realpath(str(base)), *relative.parts)
            if not stat.S_ISREG(status.st_mode) or not inside or status.st_size > MAX_SOURCE_BYTES:
                return None
            data = Path(str(path)).read_bytes()
            for source in (relative, PurePosixPath("src") / relative):
                if _facts(root, source.as_posix(), cache) is not None and (Path(root) / source).read_bytes() == data:
                    return source
        except (OSError, ValueError):
            return None
        return None
    return None


def _owner(raw, root, roots=None, started=None, cache=None, installed=()):
    """``(owner, relative path)`` of a frame's file. Candidate only for a regular Python file of
    ``root`` with plain name segments that is no test and was there before ``started`` (the check's
    start, an epoch time): a file made during the check is the check's doing, not a place in the
    candidate. A file below ``installed`` stands for the tree's file it is a copy of."""
    cache = {} if cache is None else cache
    path = PurePosixPath(str(raw).replace("\\", "/"))
    if path.is_absolute() and any(path.is_relative_to(base) for base in installed):
        path = _installed_source(path, root, installed, cache)  # also an environment inside the tree
        if path is None:
            return "other", None
    elif path.is_absolute():
        for base in _roots(root) if roots is None else roots:
            try:
                path = path.relative_to(base)
                break
            except ValueError:
                continue
        else:
            return "other", None
    if ".." in path.parts or not path.parts or len(path.as_posix()) > MAX_PATH:
        return "other", None
    relative = path.as_posix()
    if any(is_skipped_dir(part) or is_private_state(part) for part in path.parts[:-1]):
        return "other", None  # environments, build outputs and the harness's own state
    if root is None:  # nothing to check the path against: at most whose kind of file it names
        return ("verifier" if classify(relative) == "test" else "other"), None
    if _is_test(root, relative, cache):
        return "verifier", relative
    node = _node_source(relative)
    if node:
        from . import ecosystems
        if ecosystems.verifier_owner(relative) is not None or ecosystems.is_test_name(relative):
            return "verifier", relative  # a test runner's configuration, a test by its name
    if not (relative.endswith(".py") or node) or not all(_SEGMENT.match(part) for part in path.parts):
        return "other", None
    facts = _facts(root, relative, cache)
    if facts is None or (started is not None and facts["changed"] >= started):
        return "other", None
    tracked = _tracked(root, cache)
    if tracked is not None and relative not in tracked:
        return "other", None  # in the tree, but no part of the commit that is the candidate
    if cache.get(_BYTES) is not None and cache[_BYTES].get(relative) != facts["sha256"]:
        return "other", None  # written while the checks ran: its lines and names are the check's doing
    return "candidate", relative


def whose(path, root, started=None, tracked=None):
    """``(owner, relative path)`` of a file that a runner's own sentence names (the file that asked
    for a module that could not be found), as a frame's file is placed (_owner): ``candidate`` for
    a source file of the tree ``root`` that is no test by its name, was there before ``started``
    and is among ``tracked`` (what the caller listed of the tree before the check ran; the Git
    index without it), ``verifier`` for a test of the tree, else ``other`` and no path."""
    cache = {}
    if tracked is not None:
        cache[_TRACKED] = set(tracked)
        cache[_BYTES] = tracked if isinstance(tracked, dict) else None
    return _owner(path, root, _roots(root), started, cache)


def raising_file(stack, root, started=None, tracked=None):
    """The file of the frame that raised, from the stack a JavaScript runner reports for an error
    (``stack``: what follows the end of its message, assertion_feedback.raising_frame), where that
    first frame is a source file of the tree ``root`` that is no test by its name, was there
    before ``started`` and is among ``tracked``; None for any other first frame and for a stack
    without one. Whether the job knows that file as the candidate's is the comparison's to say
    (repair_policy._known)."""
    frames = _frames(stack, root, started, tracked=tracked) if stack and root is not None else []
    return frames[-1][1] if frames and frames[-1][0] == "candidate" else None  # the frames stand outermost first


def _frames(text, root, started=None, installed=(), tracked=None):
    """``(owner, relative path, line, function)`` of each traceback frame, outermost first. A
    candidate frame's line is a line of its file, and its function a name the file defines (left
    out otherwise): a frame that names a line the file does not have is no frame of that file.
    ``tracked`` are the tree's files as the caller listed them before the check ran (names, or
    {name: sha256 of its bytes}); without it the Git index is read now (_tracked)."""
    found, roots, cache = [], _roots(root), {}
    if tracked is not None:
        cache[_TRACKED] = set(tracked)
        cache[_BYTES] = tracked if isinstance(tracked, dict) else None
    installed = [spelling for directory in installed for spelling in _roots(directory)]
    for pattern in (_PYTEST_FRAME, _PYTHON_FRAME):
        for match in pattern.finditer(text or ""):
            raw, line, function = match.group(1), int(match.group(2)), match.group(3)
            if raw.startswith("<"):
                continue  # exec'd text is no file
            owner, relative = _owner(raw, root, roots, started, cache, installed)
            named = function and len(function) <= MAX_FUNCTION and _IDENTIFIER.match(function)
            if owner == "candidate":
                facts = cache[relative]
                if not 1 <= line <= facts["lines"]:
                    owner, relative = "other", None
                elif named and (facts["names"] is None
                                or not all(part in _LABELS or part in facts["names"] for part in function.split("."))):
                    named = None
            found.append((match.start(), owner, relative, line, function if named else None))
    if not found:
        return _node_frames(text, root, roots, started, cache, installed)
    return [frame[1:] for frame in sorted(found, key=lambda frame: frame[0])]


def _node_frames(text, root, roots, started, cache, installed):
    """The frames of a Node stack in ``text`` (_NODE_FRAME, _VITEST_FRAME), as _frames gives them:
    outermost first, which is the reverse of how such a stack is written. A candidate frame is held
    to what a Python one is: a line of its file, and a function the file declares."""
    found = []
    for pattern in (_NODE_FRAME, _VITEST_FRAME):
        for match in pattern.finditer(text or ""):
            raw, line = match.group(2).removeprefix("file://"), int(match.group(3))
            if raw.startswith(("node:", "<")):
                found.append((match.start(), "other", None, line, None))  # the runtime's own code
                continue
            owner, relative = _owner(raw, root, roots, started, cache, installed)
            words = (match.group(1) or "").replace("async ", "").replace("new ", "").split()
            function = words[-1].rpartition(".")[2] if words else ""
            named = bool(function) and bool(_JS_NAME.match(function))
            if owner == "candidate":
                facts = cache[relative]
                if not 1 <= line <= facts["lines"]:
                    owner, relative = "other", None
                elif named and (facts["names"] is None or function not in facts["names"]):
                    named = False
            found.append((match.start(), owner, relative, line, function if named else None))
    return [frame[1:] for frame in sorted(found, key=lambda frame: -frame[0])]


def _node_text(text):
    """Whether ``text`` holds a frame of a Node stack and none of a Python traceback."""
    text = text or ""
    return (not _PYTEST_FRAME.search(text) and not _PYTHON_FRAME.search(text)
            and bool(_NODE_FRAME.search(text) or _VITEST_FRAME.search(text)))


def _node_type(message, text, declared):
    """The type of what a Node failure raised, in the closed words of an error's ``type``: read from
    the failure's declared type, its message's first line, and the lines of ``text`` that state an
    error (the first that names a cause, else the first), Node's code after the name left out. A
    built-in of Python or of JavaScript (JS_ERRORS) by its name, ``Exception`` for any other error,
    None where none is stated."""
    stated = [str(declared or "").strip(), *str(message or "").strip().splitlines()[:1]]
    lines = list(_JS_RAISED.finditer(text or ""))[:200]
    stated += [match.group() for match in lines if match.group().lstrip().startswith(("cause:", "[cause]:"))][:1]
    stated += [match.group() for match in lines][:1]
    for line in stated:
        found = _JS_RAISED.match(line)
        name = found.group(1).rpartition(".")[2] if found else ""
        if name in JS_ERRORS or name in _BUILTIN_ERRORS and name.endswith(("Error", "Exception")):
            return name
    for line in stated:
        found = _JS_RAISED.match(line)
        if found and re.search(r"(Error|Exception|Failure)$", found.group(1)):
            return "Exception"
    return None


def _collected(text):
    """What pytest's report of a file it could not collect says the import raised, and a frame to
    read with it. pytest marks the exception's lines with ``E``; a message may run over several
    lines and may write an ``E`` line of its own, so the error is the first line of the last such
    block when that states a type. A file that does not parse is reported with its place first
    (``File "...", line N``) and the type last: then the type is the block's last line, and the
    place is a frame like any other (held to what _owner allows)."""
    lines = str(text or "").splitlines()
    marked = [index for index, line in enumerate(lines) if line == "E" or line.startswith("E ")]
    if not marked:
        return "", ""
    first = last = marked[-1]
    while first - 1 in marked:
        first -= 1
    block = [line[1:].strip() for line in lines[first:last + 1]]
    if error_type(block[0]) is not None:
        return block[0], ""
    place = re.fullmatch(r'File "([^"\n]+)", line (\d{1,7})', block[0])
    return (block[-1], f'\n  File "{place.group(1)}", line {place.group(2)}, in <module>\n') if place else ("", "")


def _phase(message):
    """``(phase, message)`` of a case report's message: "setup" or "teardown" and the exception's own
    line where pytest wrapped it as the error of a fixture (_PHASE), else None and the message as it is.

    Only the wrapping at the very start counts, and it is taken off once: a test's own failure that
    quotes these words, or a fixture that wrote them into its message, is read as before. The
    closing quote is the message's last character; pytest cuts a long reason and then writes none."""
    text = str(message or "").strip()
    found = _PHASE.match(text)
    if found is None:
        return None, message
    inner = text[found.end():]
    return found.group(1), inner[:-1] if inner.endswith('"') else inner


def describe(message, text, root=None, declared_type=None, *, messages=False, started=None, kind=None,
             installed=(), tracked=None):
    """One error from a failure's message line and traceback text; None when no error type is stated.
    ``root`` is the tree the check ran in and ``started`` when it started (see _owner); ``installed``
    are the directories a build installed the tree's files into. For pytest's report of a file it
    could not collect, the message is read from ``text`` (_collected). ``kind`` is a type the
    digest established itself (a timeout banner), which no report can declare. An error a fixture
    raised is read from the exception's line inside pytest's wrapping and says which side of the
    test it was on (``phase``)."""
    phase, message = _phase(message)
    kind = kind or error_type(message, declared_type)
    if kind is None and phase is None and str(message or "").strip() == _COLLECTION:
        message, place = _collected(text)
        kind, text = error_type(message), str(text or "") + place
    node = phase is None and _node_text(text)
    if node and kind in (None, "Exception"):
        kind = _node_type(message, text, declared_type) or kind
    if kind is None:
        return None
    frames = _frames(text, root, started, installed, tracked)
    raised = frames[-1][0] if frames else "other"
    inner = next((frame for frame in reversed(frames) if frame[0] == "candidate"), None)
    origin = raised if raised != "other" or inner is None else "library"
    error = {"type": kind, "origin": origin}
    if node:
        # Python's sentences are not read out of a Node failure: the type, whose it is and where.
        if inner is not None:
            _, path, line, function = inner
            error["where"] = f"{path}:{line}" + (f" in {function}" if function else "")
        return error
    absent = (missing_import(message) if kind in _IMPORT_ERRORS
              else missing_attribute(message) if kind == "AttributeError" else None)
    if absent:
        error["missing"] = absent
    # A member only where the check read it: not for an error that the candidate's own code raised, or
    # other code it called. That one is a bug of the candidate, and reads as any other error of its code.
    member = missing_member(message) if kind == "AttributeError" and not absent and origin not in OWN else None
    if member:
        error["missing_member"] = member
    error.update(shape(message, kind))
    lacking = missing_file(message, root) if kind in _FILE_ERRORS and origin != "candidate" else None
    if lacking:
        error["missing_file"] = lacking
    elif kind in _FILE_ERRORS and origin != "candidate":
        tail = missing_tail(message, root)
        if tail:
            error["missing_tail"] = tail
    if inner is not None:
        _, path, line, function = inner
        error["where"] = f"{path}:{line}" + (f" in {function}" if function else "")
    if phase:
        error["phase"] = phase
    if messages and origin == "candidate" and kind != "AssertionError":
        detail = str(message or "").strip().splitlines()[0].partition(":")[2] if str(message or "").strip() else ""
        detail = sanitize(detail)
        if detail and _plain(detail):
            error["message"] = detail
    return error


def missing_import(message):
    """The dotted module, or module.name, an import error's first line says is missing; None when it names none."""
    first = str(message or "").strip().splitlines()[:1]
    if not first:
        return None
    found = _NO_NAME.search(first[0])
    name = found.group(2) + "." + found.group(1) if found else None
    if name is None:
        found = _NO_MODULE.search(first[0])
        name = found.group(1) if found else None
    return name if name and len(name) <= MAX_PATH and _DOTTED.match(name) else None


def missing_attribute(message):
    """``module.name`` when an AttributeError's first line says the module has no such attribute
    (one name, not a dotted one); else None."""
    first = str(message or "").strip().splitlines()[:1]
    found = _NO_ATTRIBUTE.search(first[0]) if first else None
    if not found or "." in found.group(2):
        return None
    name = found.group(1) + "." + found.group(2)
    return name if len(name) <= MAX_PATH and _DOTTED.match(name) else None


def missing_member(message):
    """``Class.name`` when an AttributeError's first line says that an object of the class ``Class``,
    or that class itself, has no attribute ``name`` (``'Class' object has no attribute 'name'``,
    ``type object 'Class' has no attribute 'name'``); else None. The class is named as the
    interpreter names it, by its bare name: which class of which module that is, the message
    does not say (repair_policy._errors decides it by what the check imports)."""
    first = str(message or "").strip().splitlines()[:1]
    found = _NO_MEMBER.search(first[0]) if first else None
    if not found:
        return None
    owner, name = found.group(1) or found.group(2), found.group(3)
    return owner + "." + name if _NAME.match(owner) and _NAME.match(name) else None


def shape(message, kind):
    """What the interpreter's own message says of a value of the wrong kind, as closed fields:
    ``operation`` (one of OPERATIONS), ``value`` (the built-in type the operation was applied to)
    and ``other_value`` (the type of the other value the sentence names: the other operand, a
    container's index); {} for any other message.

    Only an error of the type ``kind`` that the interpreter raises with such a sentence is read
    (TypeError; AttributeError for ``attribute``), and only where ``message`` is one line that,
    with or without that type before it, is one of the fixed sentences and nothing else (_SHAPES,
    _ATTRIBUTE_SHAPE): a message of several lines, or one that names another type first, is
    none. A type is named only when its name is one of VALUES: a class of the project, or of any
    library, leaves its field out. For an AttributeError nothing is said without that type: that
    an attribute was read, the error's type says already. The name of the attribute is never
    told."""
    text = str(message or "").strip()
    if kind not in {"TypeError", "AttributeError"} or len(text.splitlines()) != 1:
        return {}
    text = text[len(kind) + 1:].strip() if text.startswith(kind + ":") else text
    for operation, form in ((("attribute", _ATTRIBUTE_SHAPE),) if kind == "AttributeError" else _SHAPES):
        found = form.fullmatch(text)
        if not found:
            continue
        named = found.groupdict()
        types = {"value": _CONTAINERS.get(named["container"], named["container"]) if named.get("container")
                 else named.get("value"), "other_value": named.get("other") or named.get("bare")}
        told = {key: name for key, name in types.items() if name in VALUES}
        if kind == "AttributeError" and "value" not in told:
            return {}
        return {"operation": operation, **told}
    return {}


def hidden(relative):
    """Whether a name of the relative path ``relative`` starts with a dot: a hidden file, or a file
    below a hidden directory."""
    return any(part.startswith(".") for part in PurePosixPath(relative).parts)


def data_file(relative):
    """Whether the relative path ``relative`` can be the name of a data or configuration file of a
    tree, as an error may name one: at most MAX_PATH characters of name segments (one may start
    with a dot), no Python file, no test, nothing below a directory no inspection enters (Git's,
    nanolize's state, an environment, a build output) and, where a name starts with a dot,
    none of Git's own (``.gitignore``, ``.gitattributes``: any name that starts with ``.git``)
    and no file that other tools run or obey (rewrite.acted_on), which no candidate holds."""
    path = PurePosixPath(relative)
    if (not path.parts or path.is_absolute() or len(relative) > MAX_PATH
            or not all(_FILE_SEGMENT.match(part) for part in path.parts)
            or path.suffix.lower() in _PYTHON_SOURCE or classify(relative) == "test"
            or any(is_skipped_dir(part) or is_private_state(part) for part in path.parts)):
        return False
    if not hidden(relative):
        return True
    from .rewrite import acted_on
    return not acted_on(relative) and not any(part.lower().startswith(".git") for part in path.parts)


def _unopened(message):
    """The path that an error's first line says could not be opened (``[Errno 2] No such file or
    directory: 'path'``), with ``/`` between its names; None when the line names none."""
    first = str(message or "").strip().splitlines()[:1]
    found = _NO_FILE.search(first[0]) if first else None
    return PurePosixPath(found.group(1).replace("\\", "/")) if found else None


def _inside(path, root):
    """``path`` from the top of the tree ``root``: itself where it is not absolute (a check runs
    at the top of the tree), what follows the tree's own path (as given or as resolved) where
    it lies in the tree, else None."""
    if not path.is_absolute():
        return path
    for base in _roots(root):
        try:
            return path.relative_to(base)
        except ValueError:
            continue
    return None


def missing_file(message, root):
    """The file that an error's first line says could not be opened (``[Errno 2] No such file or
    directory: 'path'``), as a path from the top of the tree ``root`` the check ran in; None when it
    names none, or one that is no data or configuration file of that tree by its name (data_file):
    a path outside the tree or of more than MAX_PATH characters, a segment that is no name, a
    Python file, a test, anything below a directory no inspection enters, or a hidden path that
    other tools obey. A path that is not absolute is read from the top of the tree, where a check
    runs. Without the tree, nothing."""
    path = _unopened(message)
    if path is None or root is None:
        return None
    path = _inside(path, root)
    if path is None:
        return None
    relative = path.as_posix()
    return relative if data_file(relative) else None


MAX_ENDS = 16  # the ends of a path outside the tree that missing_tail keeps digests of: the last 17 names


@functools.lru_cache(maxsize=1 << 15)
def path_digest(relative):
    """A short digest of the relative path ``relative`` (its names joined with ``/``): what
    missing_tail keeps of each end of a path outside the tree, and what repair_policy looks a
    file of the original up by among them."""
    return hashlib.sha256(relative.encode("utf-8", "surrogateescape")).hexdigest()[:16]


def missing_tail(message, root):
    """What the absolute path outside the tree ``root`` that an error's first line says could not
    be opened ends with, as digests (path_digest) with a blank between them: one for each end
    of two names or more, of at most MAX_ENDS + 1 names, as far back as each is a name a file's
    path can have (_FILE_SEGMENT) and together they are no longer than MAX_PATH. None for a path
    in the tree (missing_file reads that one), one that is not absolute, a Python file, a path
    that ends with fewer than two such names, and without the tree.

    A test may run the project in a copy it made elsewhere, and the file it could not open is then
    named by a path of that copy. What the path ends with can be a file of the project; which
    one, only the comparison's record of the original's files says (repair_policy.told_missing_file
    looks the digest of each such file up here). No name of the path is kept: it holds a user's
    own directories, and a result is a saved record. Nothing of the field is told to anyone."""
    path = _unopened(message)
    if path is None or root is None or not path.is_absolute() or _inside(path, root) is not None:
        return None
    if path.suffix.lower() in _PYTHON_SOURCE:
        return None
    kept = []
    for part in reversed(path.parts[1:]):
        if (not _FILE_SEGMENT.match(part) or len(kept) > MAX_ENDS
                or sum(map(len, kept)) + len(kept) + len(part) > MAX_PATH):
            break
        kept.append(part)
    names = kept[::-1]
    return " ".join(path_digest("/".join(names[index:])) for index in range(len(names) - 1)) or None


def imported_by(names, missing):
    """Whether ``missing`` is one of ``names`` (what a check statically imports) or a package above one."""
    return any(name == missing or name.startswith(missing + ".") for name in names)


def _plain(text):
    """Whether knowledge's text filter accepts ``text`` (no code-like lines, traces or paths)."""
    from . import knowledge
    try:
        knowledge._text(text, "error message", MAX_MESSAGE)
    except ValueError:
        return False
    return True


def summarize(errors, limit=MAX_ERRORS):
    """Distinct errors with how many cases showed each, most frequent first, bounded.

    What the interpreter's message says of a value (SHAPE) tells errors apart that are one error
    without it. Where there are more distinct errors than ``limit``, they are counted and ranked
    without those fields: the list then holds the errors it held before the fields were read, in
    that order (an error with the author's own frame is not the one that a few differently
    worded errors of a test push out), and an error of it keeps each of the fields that every
    error counted under it had with the same value (five things done to one None are one
    error that still says ``value``: NoneType)."""
    def plain(error):
        return {key: value for key, value in error.items() if key not in SHAPE}

    def tally(errors):
        counted = {}
        for error in errors:
            key = tuple(sorted(error.items()))
            counted[key] = counted.get(key, 0) + 1
        return sorted(counted.items(), key=lambda item: (-item[1], item[0]))
    found, shapes = [error for error in errors if error], {}
    ranked = tally(found)
    if len(ranked) > limit:
        ranked = tally([plain(error) for error in found])
        for error in found:  # the fields of the errors counted under each: one is kept where they all have it alike
            shapes.setdefault(tuple(sorted(plain(error).items())), []).append(error)

    def shared(key):
        merged = shapes.get(key) or [{}]
        return {field: merged[0][field] for field in SHAPE
                if field in merged[0] and all(error.get(field) == merged[0][field] for error in merged)}
    listed = [{**dict(key), **shared(key), "cases": count} for key, count in ranked[:limit]]
    omitted = sum(count for _, count in ranked[limit:])
    return listed, omitted


def _requirement_name(text):
    """The name a requirement starts with, as an index compares names (lower case, runs of ``-_.``
    as one ``-``); None where the text starts with none."""
    found = _REQUIREMENT_NAME.match(str(text or ""))
    return re.sub(r"[-_.]+", "-", found.group(1)).lower() if found else None


def _normal(text):
    """A requirement in the form in which two are compared (PEP 508): its name as an index
    compares names, its extras as a sorted set of such names, its version clauses as a sorted
    set without white space and without the parentheses an old form puts around them (or None
    for one that names a URL), that URL, and its marker with one space between its parts and
    its strings in one kind of quote. Two requirements with the same normal form say the same;
    two with different ones may still mean the same (``>=1.20`` and ``>=1.20.0``). None for text
    that starts with no name."""
    text = str(text or "")
    found = _REQUIREMENT_NAME.match(text)
    if not found:
        return None
    rest = text[found.end():]
    extras = _EXTRAS.match(rest)
    names = sorted({_requirement_name(item) or item.strip() for item in extras.group(1).split(",") if item.strip()}) if extras else []
    rest = rest[extras.end():].strip() if extras else rest.strip()
    if rest.startswith("@"):  # a marker after a URL starts with white space before its ";"
        url, marker = (re.split(r"\s+;", rest[1:], maxsplit=1) + [""])[:2]
        clauses, url = None, url.strip()
    else:
        clauses, _, marker = rest.partition(";")
        clauses = "".join(clauses.split())
        clauses = clauses[1:-1] if clauses.startswith("(") and clauses.endswith(")") else clauses
        clauses, url = tuple(sorted(set(filter(None, clauses.split(","))))), None
    marker = " ".join('"%s"' % part[1:-1] if part[0] in "'\"" else part for part in _MARKER_PART.findall(marker))
    return _requirement_name(text), tuple(names), clauses, url, marker


def _releases(clauses):
    """The final releases that a requirement's version clauses allow (_normal's), as one range in
    one way of writing it (``>=1.20,<2``, "" for every release, ``none``), or None where that is
    not plain to say: a URL, or a clause that is no operator and release of numbers (``!=``,
    ``===``, a pre-release, a local version). Two requirements whose ranges differ certainly
    allow different versions; ``~=1.4`` is ``>=1.4,<2`` and ``==1.4.*`` is ``>=1.4,<1.5``."""
    if clauses is None:
        return None
    low = high = None  # each a release without its closing zeros, and whether the range holds it
    for clause in clauses:
        found = _CLAUSE.match(clause)
        if not found or (found.group(3) and found.group(1) != "==") or (found.group(1) == "~=" and "." not in found.group(2)):
            return None
        operator, numbers = found.group(1), [int(part) for part in found.group(2).split(".")]
        if operator == "~=" or found.group(3):
            start = numbers[:-1] if operator == "~=" else numbers
            bounds = ((">=", numbers), ("<", start[:-1] + [start[-1] + 1]))
        else:
            bounds = ((">=", numbers), ("<=", numbers)) if operator == "==" else ((operator, numbers),)
        for sign, numbers in bounds:
            while numbers and numbers[-1] == 0:
                numbers = numbers[:-1]
            bound = (tuple(numbers), sign.endswith("="))
            if sign[0] == ">" and (low is None or bound[0] > low[0] or (bound[0] == low[0] and not bound[1])):
                low = bound
            if sign[0] == "<" and (high is None or bound[0] < high[0] or (bound[0] == high[0] and not bound[1])):
                high = bound
    if low and high and (low[0] > high[0] or (low[0] == high[0] and not (low[1] and high[1]))):
        return "none"
    low = None if low == ((), True) else low  # every release is at least 0
    said = ",".join(sign + ("=" if bound[1] else "") + (".".join(map(str, bound[0])) or "0")
                    for sign, bound in ((">", low), ("<", high)) if bound)
    return said if len(said) <= MAX_RELEASES else None


def _digest(form):
    return hashlib.sha256(repr(form).encode("utf-8")).hexdigest()


def _declared(root, started=None, tracked=None, held=True):
    """What the pyproject.toml of the tree ``root`` declares to require: ({table: [requirement,
    ...]}, the tables that state their requirements completely). ``build-system`` is what its
    build requires, complete where the file holds that list; ``project`` is what the project
    depends on, with its optional dependencies and dependency groups, complete where the file
    has a ``project`` table that leaves neither kind of dependency ``dynamic`` (what a file
    that gives no such table requires is stated elsewhere, if anywhere: setup.py, setup.cfg, a
    tool's own table). ({}, ()) for a tree without the file or with one that does not parse.

    With ``held`` (a tree a check ran in) the file is read only as the candidate's commit held
    it, by the rules a frame's file is held to: a regular file of the tree that was there
    before the check started, that the index tracks and, where the caller listed the tree's
    bytes, that still has them. A check runs the candidate's code with the tree in reach, so a
    file it wrote meanwhile declares nothing here."""
    if root is None:
        return {}, ()
    cache = {}
    if tracked is not None:
        cache[_TRACKED], cache[_BYTES] = set(tracked), tracked if isinstance(tracked, dict) else None
    facts = _facts(root, PYPROJECT, cache)
    listed = _tracked(root, cache) if held and facts is not None else None
    if facts is None or held and ((started is not None and facts["changed"] >= started)
                                  or (listed is not None and PYPROJECT not in listed)
                                  or (cache.get(_BYTES) is not None and cache[_BYTES].get(PYPROJECT) != facts["sha256"])):
        return {}, ()
    try:
        data = (Path(root) / PYPROJECT).read_bytes()
        document = tomllib.loads(data.decode("utf-8")) if hashlib.sha256(data).hexdigest() == facts["sha256"] else None
    except (OSError, UnicodeError, ValueError, RecursionError):
        return {}, ()
    if not isinstance(document, dict):
        return {}, ()

    def table(name):
        value = document.get(name)
        return value if isinstance(value, dict) else {}

    def listed_in(value):
        groups = value.values() if isinstance(value, dict) else [value]
        return [item for group in groups if isinstance(group, list) for item in group if isinstance(item, str)]
    project, dynamic = document.get("project"), table("project").get("dynamic")
    found = {"build-system": listed_in(table("build-system").get("requires")),
             "project": listed_in(table("project").get("dependencies")) + listed_in(table("project").get("optional-dependencies"))
             + listed_in(table("dependency-groups"))}
    complete = [name for name, stated in (
        ("build-system", isinstance(table("build-system").get("requires"), list)),
        ("project", isinstance(project, dict) and not (isinstance(dynamic, list) and {"dependencies", "optional-dependencies"}
                                                       & {item for item in dynamic if isinstance(item, str)}))) if stated]
    return found, complete


def _entry(requirement):
    """What is kept of one declared requirement: how it is shown (one bounded line, its paths
    masked), and for the comparison the digest of all of it in its normal form (_normal: what is
    shown may be cut and masked, so it cannot say that two are the same) and the releases it
    allows where that is plain (_releases)."""
    form = _normal(requirement)
    allowed = _releases(form[2])
    return {"requirement": sanitize(requirement, MAX_REQUIREMENT), "sha256": _digest(form),
            **({"releases": allowed} if allowed is not None else {})}


def declared_requirements(root):
    """What the pyproject.toml of the tree ``root`` declares to require, for the baseline, where
    ``root`` is the original: {table: {name: [{"requirement", "sha256", "releases"}, ...]}}
    (_entry), a name as an index compares names. By it repair_policy tells an unresolved
    requirement that the original declares too from one that only a candidate declares.

    Only a table that states its requirements completely is recorded (_declared), so that a
    name the record does not hold in a table is one the original does not require there. A
    table is left out, like one the file does not hold, where it has a requirement that starts
    with no name, more than MAX_DECLARED names or more than MAX_SAME_NAME requirements under
    one name: nothing is then said of whose a requirement of that table is. A tree without
    the file, or with one that cannot be read, has no table."""
    found, complete = _declared(root, held=False)
    recorded = {}
    for table in complete:
        names = {}
        for requirement in found[table]:
            names.setdefault(_requirement_name(requirement), []).append(_entry(requirement) if _requirement_name(requirement) else None)
        if None not in names and len(names) <= MAX_DECLARED and all(len(items) <= MAX_SAME_NAME for items in names.values()):
            recorded[table] = names
    return recorded


def _unresolved(text, root=None, started=None, tracked=None):
    """The requirements pip says it could not resolve in a check's output, one error each
    (DEPENDENCY): ``versions`` is how many versions pip found of it where it says so, and
    ``requirement`` what the tree's own pyproject.toml declares under that name, with the table
    that declares it (``declared``) and what the comparison with the original's needs of it
    (COMPARED). Of several under one name it is the one pip printed, compared in the normal
    form (_normal: pip writes a marker and extras its own way), else the one that says the same
    but for its marker; where none does and there are several, none is named. The output is
    written by the candidate's build, so nothing of its wording is kept: a name that the tree
    does not declare (a dependency's own requirement, or any other text) leaves an error
    without a requirement, and so do requirements that conflict."""
    wanted = {}
    for pattern in (_PIP_NO_VERSION, _PIP_NO_DISTRIBUTION):
        for match in list(pattern.finditer(text))[-20:]:
            versions = _PIP_VERSIONS.search(match.group(1))
            count = None if versions is None else 0 if versions.group(1).strip() == "none" \
                else min(versions.group(1).count(",") + 1, MAX_VERSIONS)
            name = _requirement_name(match.group(1))
            printed, earlier = match.group(1).partition(" (from")[0][:MAX_PRINTED], wanted.get(name)
            wanted[name] = (printed, count if earlier is None or earlier[1] is None else earlier[1])
    if not wanted:
        return [{"type": DEPENDENCY, "origin": "other"}] if _PIP_IMPOSSIBLE.search(text) else []
    declared = _declared(root, started, tracked)[0]
    found = []
    for name, (printed, count) in wanted.items():
        items = [(_normal(requirement), requirement, table) for table in TABLES for requirement in declared.get(table, ())
                 if name and _requirement_name(requirement) == name]
        form = _normal(printed)
        same = [item for item in items if item[0] == form] or [item for item in items if item[0][:4] == form[:4]] \
            or (items if len(items) == 1 else [])
        told = {}
        if same:
            entry = _entry(same[0][1])
            told = {"requirement": entry["requirement"], "declared": same[0][2], COMPARED[0]: entry["sha256"],
                    **({COMPARED[1]: entry["releases"]} if "releases" in entry else {})}
        found.append({"type": DEPENDENCY, "origin": "other", **told, **({"versions": count} if count is not None else {})})
    return found


def from_output(output, root=None, started=None, installed=(), tracked=None):
    """Errors a check's plain output shows (no case report): each Python traceback's own final line
    (also of a traceback another program printed indented), what each import raised that pytest
    says failed while it collected (a test file, a conftest), a timeout where pytest-timeout
    printed the stacks and ended the process (the place is read from the main thread's stack alone),
    and the requirements pip says it could not resolve (_unresolved)."""
    text = _CONTROL.sub(" ", str(output or ""))
    found = []
    for match in list(_COLLECTING.finditer(text))[-20:]:
        found.append(describe(_COLLECTION, _SECTION.split(text[match.end():], maxsplit=1)[0], root, started=started,
                              installed=installed, tracked=tracked))
    banners = list(_TIMEOUT_BANNER.finditer(text))
    if banners:
        dump = text[banners[0].end():banners[-1].start() if len(banners) > 1 else len(text)]
        stacks = [(match.group(1), match.end()) for match in _STACK.finditer(dump)]
        main = next((dump[start:([end for _, end in stacks if end > start] + [len(dump)])[0]]
                     for name, start in stacks if name.startswith("MainThread")), "")
        found.append(describe("", main, root, started=started, kind="Timeout", installed=installed, tracked=tracked))
    pieces = text.split("Traceback (most recent call last):")
    for before, block in list(zip(pieces, pieces[1:]))[-20:]:
        # A program that ran another may print its traceback indented (pip does, for the build): the
        # block is read without the indentation of its first line, and ends where that ends.
        indent = before.rpartition("\n")[2]
        indent, lines = indent if indent and not indent.strip() else "", []
        for line in block.splitlines():
            if indent and line.strip() and not line.startswith(indent):
                break
            lines.append(line[len(indent):] if line.startswith(indent) else line)
        last_frame = max((index for index, line in enumerate(lines) if _PYTHON_FRAME.match(line)), default=None)
        if last_frame is None:
            continue
        # The error line is the first line after the last frame that is not indented: the frame's source
        # (a statement of several lines is shown in full since Python 3.13) and the marks under it are.
        # It is looked for close by; nothing later in the output counts.
        final = next((line.strip() for line in lines[last_frame + 1:last_frame + 9] if line and not line[0].isspace()), "")
        found.append(describe(final, "\n".join(lines[:last_frame + 1]), root, started=started, installed=installed,
                              tracked=tracked))
    if not _PYTHON_FRAME.search(text):
        found += _node_output(text, root, started, installed, tracked)
    return found + _unresolved(text, root, started, tracked)


def _node_output(text, root, started, installed, tracked):
    """The errors a Node program's plain output shows: each line that states an error and is followed,
    within MAX_JS_BLOCK lines and before the next such line, by frames of a Node stack. The error's
    line and those frames alone are read (a test runner prints the compared values and the source
    between them: none of it is)."""
    lines, found = text.splitlines(), []
    heads = [index for index, line in enumerate(lines)
             if _JS_RAISED.match(line) and re.search(r"(Error|Exception)\b", line.partition(":")[0])
             and not _NODE_FRAME.match(line) and not _VITEST_FRAME.match(line)]
    for position, index in list(enumerate(heads))[-20:]:
        end = min(index + 1 + MAX_JS_BLOCK, heads[position + 1] if position + 1 < len(heads) else len(lines))
        frames = [line for line in lines[index + 1:end] if _NODE_FRAME.match(line) or _VITEST_FRAME.match(line)]
        if frames:
            found.append(describe(lines[index].strip(), "\n".join(frames), root, started=started,
                                  installed=installed, tracked=tracked))
    return found
