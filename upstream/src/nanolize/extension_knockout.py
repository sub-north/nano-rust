# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of a compiled extension of a Python package, through what the built module hands out.

A knockout rewrites Python functions (leaf_test_validity._Knockout), and the compiled toolkit builds the
files of a C/C++, Rust or Go leaf changed for the checks it builds itself (nanolize.compiled). Neither
reaches the code of a leaf that is the source of a Python extension when the project's own checks, or a
designed pytest file, run it through the built module: the leaf has no Python function, no pytest check is
built by the toolkit, and withholding the built module (leaf_test_validity.withheld) says nothing where the
package imports it at its top, which is the usual shape: every check that imports the package fails
without it. Such a leaf's checks counted without any evidence, one that only imports the package like one
that computes with the extension.

Here the built module stays where it is and is loaded as ever. In the process of a check, a startup file
of the verifier's (``sitecustomize.py`` in a directory put before the check's ``PYTHONPATH``) replaces, as
soon as the module is loaded from its file, the functions the module made by ones that raise what a
knocked-out Python function raises: the functions of the module's namespace (one that names another
module as its home too, as a built function often names its package, unless that module holds it: then it
was brought from there), those of a module object without a file that it holds there (a submodule it
made), and the methods and constructors of the classes it made, special methods and what their attributes
compute (properties) included, and the same of a class such a class holds, where a class takes other
members (_PARTS says exactly what, and is
the one reading both the probe and the startup file use, each at the moment the module has been loaded). A check that calls into the extension then fails by behavior; one that
does not passes as it did.

What is not replaced is named, and a check that passes then is not said to have survived (its pair counts
as it does without this knockout: leaf_test_validity.PARTLY, with what was left under ``unreplaced``): a
class that takes no other members (a static type), a class that makes its objects in an allocator of its
own and has no ``__init__`` (an allocator is never replaced: its original would not run again, and what a
module makes of the class while it is imported would break), a class that names another module as its home
without being that module's, a callable object that is no function, an object of a class of the module
(what nothing replaces of its class can be entered through it), and a table of the namespace (a dict, a
list, a tuple, a set) that holds one of these or a function of the module, which is the original there.
What another module made and holds under its name is not the module's and is not named (a special form of
``typing``, a function that was brought from elsewhere); a callable object of which nothing says so stays
named. "Holds" is what stands in that module's namespace at that moment (a package that makes its names
when it is asked for them is not asked), and the extension and the modules it made itself are one family,
none of them "another module" to the others. Never reached, and said to the designer: a process that reads no ``PYTHONPATH`` or runs no startup
file (``python -I``, ``-E``, ``-S``) or is started without the ``PYTHONPATH`` of the check's own, and what
compiled code calls of the module without going through the names it hands out.

A replaced function lets go of what the call handed it before it raises. A test runner that prints a
failure with the arguments of its last frame builds the whole text of each argument first (pytest: of an
object of gigabytes several times its size), and the frame a replaced function raises in is that last
frame; in the original's run the test passes and nothing is printed, so without this a knocked run alone
could fill a machine's memory. That is the startup file's share and no more. A knocked run still prints
what the frames of the test and of the project hold, as any failure of the test would: pytest builds the
text of an object that is an argument of the test function itself (a fixture, a parameter), of what a
function of the project holds that raises its own error out of the knockout's, of every frame's arguments
under --tb=long or --full-trace, and of every local under --showlocals. The knockout of Python functions
has the same share unrepaired (the function that raises is the project's own, with its parameters).

Which module is a leaf's (candidates). Only a leaf of which the knockout of Python functions replaces
nothing has one (it owns no Python file alone, or its Python files define no function): a leaf with
Python functions is judged by their knockout alone. Then, by one of two rules that can tell two modules
apart:

- by name: a built extension module that lies in the directory of a source file the leaf alone owns and
  is named as that file (``pkg/_speedups.c`` and ``pkg/_speedups.*.so``: leading underscores and a trailing
  ``module`` apart);
- by the record: where no module is the leaf's by name and the baseline's record says what the owner's
  preparation built from the leaf's own files (leaf_test_validity.withheld): the one native binary among
  those entries, where it is an extension module. The record does not say which recipe built which entry,
  so where the preparation left several native binaries nothing says which is the leaf's, and the leaf is
  not knocked out so (SEVERAL).

A file is an extension module where its name is one's and it holds the name of the function an interpreter
starts such a module with (``PyInit_<module>``): a library of another kind is none, and is opened only
where one of the two rules names it. The unit is the module: all its functions are replaced together, so
two leaves whose files are built into one module are not told apart.

Nothing of this runs in the control, and nothing observes a run: an export in which nothing is knocked out
is the original as the baseline ran it. A matrix with a candidate makes one export more and starts one
process for each candidate module (the probe): it loads the module by its name with the interpreter and
the environment of a check of the module's leaf that a knocked run will use, and says which file the name
led to, how many functions a knocked run replaces and what it leaves. A candidate that is not knocked out
(it does not load there, the name leads to another file, nothing of it can be replaced) leaves its reason
on the pairs of its leaf (UNPROBED), which count as they did.
"""
from __future__ import annotations

import ast
import json
import mmap
import os
import time
from pathlib import Path, PurePosixPath

from . import languages, runtime_guard
from . import verification as core

POLICY = "extension_knockout"  # check_validation's switch: true turns this knockout on
# What a policy without the switch means: off. Whether it is on where an owner says nothing is decided by a
# cross-check on other repositories (the checks it refutes there, read one by one), not by the toy it was made on.
DEFAULT = False
PAIR = "extension"  # on a pair this knockout judged: the modules whose functions were replaced
UNPROBED = "extension_not_knocked_out"  # on a pair of a leaf with a candidate module that was not knocked out under it: why
MAX_NAMED = 12  # what a pair names of what a knocked run left, at most (the pair then says how many more)
HOOK = "sitecustomize.py"
MARK = "__NANOLIZE_EXTENSION_PROBE__="
# Why a candidate module is not knocked out (UNPROBED's ``reason``), of the module: the preparation left
# several native binaries and none is the leaf's by its name; the file lies in no package a check imports from;
# a Python source file stands for the module (an export is not lent the built one); no check of the job starts
# an interpreter a knocked run could use; no export could be made to ask in; the probe ran out of its time or
# of the matrix's budget; it ended without an answer; the module could not be imported by its name; what was
# imported under the name is no extension module, or another file than the candidate; a knocked run would
# replace nothing of it.
SEVERAL, NO_NAME, SOURCE_BESIDE = "several_built_binaries", "no_import_name", "python_source_beside"
NO_INTERPRETER, NO_EXPORT, TIMED_OUT, NO_ANSWER = "no_python_check", "no_export", "probe_timed_out", "probe_gave_no_answer"
IMPORT_FAILED, NO_EXTENSION, ELSEWHERE, NO_FUNCTION = ("import_failed", "not_an_extension_module",
                                                       "loaded_from_another_file", "no_function")
# And of a check of a leaf whose module IS knocked out, under which it was not: its command is no Python
# interpreter that loads a startup file; it is a heavy check, which no knockout runs; it did not reproduce its
# baseline in the control.
NO_COMMAND, HEAVY, NO_CONTROL = "no_python_command", "heavy_check", "control_not_passed"

# What a knocked run replaces of a loaded extension module and what it leaves: the one reading of the probe
# and of the startup file, as program text. _nanolize_replace(module, knocked) replaces and returns (how many
# functions it replaced, the names of what it left); ``knocked``: the function that makes a replacement.
_PARTS = '''
import builtins as _nanolize_builtins
import sys as _nanolize_sys
import types as _nanolize_types

_NANOLIZE_FUNCTIONS = ("builtin_function_or_method", "function", "cython_function_or_method", "fused_cython_function")
_NANOLIZE_METHODS = _NANOLIZE_FUNCTIONS + ("instancemethod", "method_descriptor", "wrapper_descriptor")
# What is never replaced of a class: its allocator (the original of a replaced one does not run again, so
# nothing a module makes of the class while it is imported would work), and what no call of a test enters.
_NANOLIZE_KEPT = ("__new__", "__del__", "__init_subclass__", "__subclasshook__")
# What can hold functions of the module under another name than theirs, and how many items of one are looked at.
_NANOLIZE_TABLES = (dict, list, tuple, set, frozenset)
_NANOLIZE_LOOKED = 10000


def _nanolize_private(name):
    return name.startswith("__") and name.endswith("__")


def _nanolize_bound(member):
    """A class method the module made in its own language, as a function a class method can be made of: it
    asks the original for the class it is called on. Its frame lets go of what the call handed it before it
    is left (see what the startup file raises in)."""
    def call(_nanolize_class, *arguments, **named):
        try:
            return member.__get__(None, _nanolize_class)(*arguments, **named)
        finally:
            del arguments, named
    return call


def _nanolize_property(member, knocked):
    """What an attribute of a class computes, replaced: a property, or an attribute the class made in its
    own language (a getset descriptor), as a property whose reading, setting and deleting are replaced."""
    if isinstance(member, property):
        parts = (member.fget, member.fset, member.fdel)
    else:
        parts = (member.__get__, member.__set__, member.__delete__)
    return property(*(None if part is None else knocked(part) for part in parts), getattr(member, "__doc__", None))


def _nanolize_members(owner, knocked, done):
    """Replace what a class of the module hands out: its __init__, its methods, class methods and static
    methods, its special methods, what its properties compute, and the same of a class it holds that names
    the same home (a class inside a class). None where its code can still be entered: the class takes no
    other member, or it makes its objects in an allocator of its own and has no __init__ to replace, or a
    class it holds is such a one. ``done``: what was said of each class that was read, by its identity."""
    if id(owner) in done:
        return done[id(owner)]
    done[id(owner)] = 0  # while it is read: a class that holds itself is not read again
    done[id(owner)] = said = _nanolize_inside(owner, knocked, done)
    return said


def _nanolize_inside(owner, knocked, done):
    own = vars(owner)
    if "__new__" in own and "__init__" not in own:
        return None
    replaced = 0
    for name, member in list(own.items()):
        if name in _NANOLIZE_KEPT:
            continue
        kind = type(member).__name__
        if isinstance(member, type):
            if not issubclass(member, BaseException) and not _nanolize_private(name) \\
                    and getattr(member, "__module__", None) == getattr(owner, "__module__", None):
                more = _nanolize_members(member, knocked, done)
                if more is None:
                    return None
                replaced += more
            continue
        if kind in ("staticmethod", "classmethod"):
            made = type(member)(knocked(member.__func__))
        elif kind == "classmethod_descriptor":
            made = classmethod(knocked(_nanolize_bound(member)))
        elif kind in _NANOLIZE_METHODS:
            made = knocked(member)
        elif kind in ("property", "getset_descriptor") and not _nanolize_private(name):
            made = _nanolize_property(member, knocked)
        else:
            continue
        try:
            setattr(owner, name, made)
        except (TypeError, AttributeError):
            return None
        replaced += 1
    return replaced


def _nanolize_family(module, found=None):
    """The extension module and the modules without a file that it holds (the ones it made itself), each by
    its identity: one family, whose members bring nothing "from another module" to one another."""
    found = {} if found is None else found
    found[id(module)] = module
    for value in list(vars(module).values()):
        if isinstance(value, _nanolize_types.ModuleType) and id(value) not in found \\
                and getattr(value, "__file__", None) is None \\
                and value.__name__ not in _nanolize_sys.builtin_module_names:
            _nanolize_family(value, found)
    return found


def _nanolize_foreign(value, family, name=None):
    """Whether a class, a function or an object of the namespace is one another module made: the module it
    names as its home is loaded, is none of the extension's own (``family``), and holds it in its namespace
    under its own name (or under ``name``, the one it has here) at this moment, which is the moment the
    extension module was loaded (what the extension made and names its package for is not there yet). The
    namespace is read as it is: nothing is asked of a module that would make a name when it is asked for one."""
    try:
        home = _nanolize_sys.modules.get(getattr(value, "__module__", None) or "")
        if home is None or id(home) in family:
            return False
        held = vars(home)
        return any(isinstance(given, str) and held.get(given) is value
                   for given in (getattr(value, "__name__", None), name))
    except Exception:
        return False


def _nanolize_replace(module, knocked, seen=None, label=None, family=None, done=None):
    seen = set() if seen is None else seen
    family = _nanolize_family(module) if family is None else family
    done = {} if done is None else done
    label = label or module.__name__
    names = (module.__name__, module.__name__.rpartition(".")[2], None)
    seen.add(id(module))
    replaced, left, classes, handled, objects = 0, [], [], [], []

    def given(value):
        return issubclass(value, BaseException) or getattr(_nanolize_builtins, value.__name__, None) is value \\
            or _nanolize_foreign(value, family)

    def entered(value):
        # Whether something a table holds leads into code of the module that nothing replaced: a function
        # (the table holds the original, whatever stands under the function's name now), a class that was not
        # handled, a callable object, an object of a class of the module.
        if isinstance(value, type):
            return not given(value) and value not in handled
        if callable(value):
            return not _nanolize_foreign(value, family)
        return type(value) in classes or getattr(type(value), "__module__", None) in names[:2]

    def holds(table, deeper=2, looked=None):
        looked = [0] if looked is None else looked
        for value in (table.values() if isinstance(table, dict) else table):
            looked[0] += 1
            if looked[0] > _NANOLIZE_LOOKED:
                return True  # longer than is looked at: not known to hold nothing
            if isinstance(value, _NANOLIZE_TABLES):
                if deeper and holds(value, deeper - 1, looked):
                    return True
            elif entered(value):
                return True
        return False

    for name, value in sorted(vars(module).items()):
        if _nanolize_private(name):
            continue
        kind = type(value).__name__
        if isinstance(value, _nanolize_types.ModuleType):
            # A module object without a file is one the extension made itself (a submodule): its own code.
            if id(value) not in seen and getattr(value, "__file__", None) is None \\
                    and value.__name__ not in _nanolize_sys.builtin_module_names:
                more, rest = _nanolize_replace(value, knocked, seen, label + "." + name, family, done)
                replaced, left = replaced + more, left + rest
        elif isinstance(value, type):
            if given(value):
                continue
            classes.append(value)
            more = _nanolize_members(value, knocked, done) if getattr(value, "__module__", None) in names[:2] else None
            if more is None:
                left.append(label + ":" + name + " (class)")
            else:
                handled.append(value)
                replaced += more
        elif callable(value) and kind in _NANOLIZE_FUNCTIONS:
            # A function is the module's also where it names another module as its home (a package's name,
            # for the look of it), unless that module holds it: then it was brought here from there.
            if getattr(value, "__module__", None) in names or not _nanolize_foreign(value, family, name):
                try:
                    setattr(module, name, knocked(value))
                    replaced += 1
                except Exception:
                    left.append(label + ":" + name + " (function)")
        else:
            objects.append((name, value))
    # What stands in the namespace beside functions and classes, read once every class is known: a callable
    # object that is no function, an object of a class of the module (its special methods and what
    # its properties compute can be entered through it, whatever was replaced of the class), and a table
    # that holds one of these or a function of the module, which is still the original there. An object
    # that another module holds under its name was brought here from there, and is not the module's.
    for name, value in objects:
        if _nanolize_foreign(value, family, name):
            continue
        if isinstance(value, _NANOLIZE_TABLES):
            if holds(value):
                left.append(label + ":" + name + " (table)")
        elif callable(value) or type(value) in classes or getattr(type(value), "__module__", None) in names[:2]:
            left.append(label + ":" + name + " (object)")
    return replaced, left
'''

# The probe: one process for one module, named as its argument; one line of JSON as its answer. It reads the
# module at the moment a knocked run reads it: when the module has been loaded from its file, before anything
# else of its package runs.
_PROBE = _PARTS + '''
import importlib, importlib.machinery, json, os
_nanolize_name, _nanolize_seen = _nanolize_sys.argv[1], {}
_nanolize_exec = importlib.machinery.ExtensionFileLoader.exec_module


def _nanolize_exec_module(self, module):
    _nanolize_exec(self, module)
    try:
        path = os.path.normcase(os.path.realpath(self.path))
        _nanolize_seen[module.__name__] = (path, *_nanolize_replace(module, lambda original: original))
    except Exception:
        pass


importlib.machinery.ExtensionFileLoader.exec_module = _nanolize_exec_module
try:
    importlib.import_module(_nanolize_name)
except BaseException as error:
    found = {"status": "import_failed", "error": type(error).__name__}
else:
    if _nanolize_name not in _nanolize_seen:
        found = {"status": "not_an_extension_module"}
    else:
        found = dict(zip(("file", "functions", "left"), _nanolize_seen[_nanolize_name]), status="ok")
_nanolize_sys.stdout.write("__NANOLIZE_EXTENSION_PROBE__=" + json.dumps(found, sort_keys=True) + "\\n")
'''

# The startup file of a knocked run. __FILES__: the built modules' files in the export, each at its real path;
# __GUARDED__: whether a function runs as written while a module is being imported (leaf_test_validity._GUARD,
# which stands at __GUARD__); __MESSAGE__: what a replaced function raises (leaf_test_validity.KNOCKED).
_HOOK = '''# Written by nanolize for one run of a check: what the extension modules named below hand out raises.
import importlib.machinery as _nanolize_machinery
import os as _nanolize_os
''' + _PARTS + '''
_NANOLIZE_FILES = frozenset(__FILES__)
_NANOLIZE_GUARDED = __GUARDED__
_NANOLIZE_MESSAGE = __MESSAGE__
_NANOLIZE_HERE = _nanolize_os.path.dirname(_nanolize_os.path.abspath(__file__))

__GUARD__

def _nanolize_knocked(original):
    # The frame a replaced function raises in is the last one of the failure, and a test runner that prints a
    # failure with the arguments of its last frame (pytest does) first builds the whole text of each: of an
    # object of four gigabytes, some seventeen gigabytes. So the frame lets go of what the call handed it
    # before it is left in any way: by the knockout's error, by an error of the original's, by one of the
    # guard's own call. It is not hidden from the runner (__tracebackhide__): the last frame would then be a
    # function of the project that handed the object on, with the object among its arguments.
    def knocked(*arguments, **named):
        try:
            if _NANOLIZE_GUARDED and _nanolize_importing():
                return original(*arguments, **named)
        finally:
            del arguments, named
        raise NotImplementedError(_NANOLIZE_MESSAGE)
    for name in ("__name__", "__qualname__", "__doc__", "__module__"):
        try:
            setattr(knocked, name, getattr(original, name))
        except Exception:
            pass
    return knocked


_nanolize_exec = _nanolize_machinery.ExtensionFileLoader.exec_module


def _nanolize_exec_module(self, module):
    _nanolize_exec(self, module)
    try:
        path = _nanolize_os.path.normcase(_nanolize_os.path.realpath(self.path))
    except Exception:
        return
    if path in _NANOLIZE_FILES:
        _nanolize_replace(module, _nanolize_knocked)


_nanolize_machinery.ExtensionFileLoader.exec_module = _nanolize_exec_module
# This file's directory stands on the path for this file alone: it is taken off again, and the startup
# file the environment has of its own, which this one stood before, runs as it would have, and where it
# fails says so in the two lines an interpreter says it in.
_nanolize_sys.path[:] = [entry for entry in _nanolize_sys.path
                         if _nanolize_os.path.abspath(entry or ".") != _NANOLIZE_HERE]
try:
    _nanolize_spec = _nanolize_machinery.PathFinder.find_spec("sitecustomize")
    if _nanolize_spec is not None and _nanolize_spec.loader is not None:
        import importlib.util as _nanolize_util
        _nanolize_spec.loader.exec_module(_nanolize_util.module_from_spec(_nanolize_spec))
except Exception as _nanolize_error:
    _nanolize_sys.stderr.write("Error in sitecustomize; set PYTHONVERBOSE for traceback:\\n"
                               + type(_nanolize_error).__name__ + ": " + str(_nanolize_error) + "\\n")
'''


def binary_stem(name):
    """The module a built extension's file ``name`` is, by its name (``_c`` for
    ``_c.cpython-311-x86_64-linux-gnu.so``), or None for a file that is none (a versioned library, a
    name that is no identifier). What a built extension's file is called is spelled in one place of the
    package, which is asked here too (carried_joins.standin)."""
    from .carried_joins import standin
    place = standin(PurePosixPath(name).name)
    stem = PurePosixPath(place).stem if place else None
    return stem if stem and stem.isidentifier() else None


def import_roots(checks):
    """The directories of a tree that modules are imported from, as repository-relative names: the
    ``PYTHONPATH`` entries the ``checks`` name inside the tree (the longest first), then ``src``,
    then the top."""
    named = set()
    for check in checks.values():
        for part in str((check.get("env") or {}).get("PYTHONPATH", "")).split(os.pathsep):
            name = part.strip().rstrip("/")
            if name in ("", ".") or os.path.isabs(name) or ".." in PurePosixPath(name).parts:
                continue
            named.add(PurePosixPath(name).as_posix())
    return [*sorted(named - {"src"}, key=lambda name: (-len(name), name)), "src", ""]


def module_name(path, roots, tree):
    """The dotted name the built extension module at the repository-relative ``path`` is imported by,
    read from the first of ``roots`` (import_roots) below which every directory down to the file is
    a package of the tree ``tree`` (it holds ``__init__.py``); None for a file that is no extension
    module by its name, or that lies in no package of any root."""
    parts = PurePosixPath(path).parts
    stem = binary_stem(parts[-1]) if parts else None
    if stem is None:
        return None
    for root in roots:
        above = PurePosixPath(root).parts if root else ()
        if parts[:len(above)] != above:
            continue
        packages = parts[len(above):-1]
        if all(part.isidentifier() for part in packages) and all(
                Path(tree, *above, *packages[:depth], "__init__.py").is_file() for depth in range(1, len(packages) + 1)):
            return ".".join([*packages, stem])
    return None


def _same_name(source, stem):
    """Whether the source file ``source`` is named as the extension module ``stem`` is: leading
    underscores and a trailing ``module`` apart, in any letter case."""
    def plain(name):
        name = name.lower().lstrip("_")
        return name[:-len("module")] if name.endswith("module") and len(name) > len("module") else name
    return plain(PurePosixPath(source).stem) == plain(stem)


def starts_module(path, stem):
    """Whether the file ``path`` holds the name of the function an interpreter starts the extension
    module ``stem`` with (``PyInit_<stem>``, as a whole name): what every built extension module
    exports, and a library of another kind does not. False for a file that cannot be read."""
    try:
        with open(path, "rb") as stream:
            if os.fstat(stream.fileno()).st_size == 0:
                return False
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as held:
                return held.find(b"PyInit_" + stem.encode("ascii", "ignore") + b"\0") >= 0
    except (OSError, ValueError):
        return False


def no_function(root, files):
    """Whether a knockout of the Python files ``files`` of the tree ``root`` has nothing to replace:
    there is none, or each of them parses and defines no function, a method or a nested one included
    (what leaf_test_validity's knockout calls no_function_bodies). False where a file among them is
    no Python file (an ES module is knocked out its own way) or cannot be read or parsed."""
    for name in files:
        target = Path(root, name)
        try:
            module = None if not name.endswith(".py") or target.is_symlink() else ast.parse(target.read_bytes())
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            module = None
        if module is None or any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(module)):
            return False
    return True


def loads_startup(check):
    """Whether the command of ``check`` is a Python interpreter that reads ``PYTHONPATH`` and runs a
    startup file: its first word is one (runtime_guard.is_python_check) and no option before its
    program switches that off (``-E``, ``-I``, ``-S``). Only such a check is run with the startup file
    of a knocked run: under any other command nothing would be replaced, and the check would only
    seem to survive. (A command that reaches an interpreter through another program, as ``pytest`` or
    ``make`` does, is none: what it starts is not read.)"""
    if not runtime_guard.is_python_check(check):
        return False
    words = iter(check["argv"][1:])
    for word in words:
        if word in ("-c", "-m", "-", "--") or not word.startswith("-"):
            break
        if word in ("-W", "-X", "--check-hash-based-pycs"):
            next(words, None)  # the option's value is the next word
        elif not word.startswith("--") and word[1:2] not in ("W", "X") and set(word[1:]) & set("EIS"):
            return False
    return True


def candidates(root, plan, checks, built, owned, rewritten):
    """leaf -> ``{"by": "name" | "record", "items": [{"path", "module"}], "left": [{"path", "reason"}]}``
    for the selected leaves of the tree ``root`` that have a candidate module (the module's text has
    the two rules): ``items``, the built extension modules that are the leaf's, sorted by path;
    ``left``, the files that would be and are no candidates, each with why (SEVERAL, NO_NAME,
    SOURCE_BESIDE). ``built``: leaf -> the entries a preparation built from the leaf's own files
    (leaf_test_validity.withheld); ``owned``: leaf -> the source files it alone owns
    (leaf_test_validity.own_sources); ``rewritten``: leaf -> the files a knockout of it rewrites
    (leaf_test_validity.knockout_sources): only a leaf of which that knockout replaces nothing has
    candidates (no_function). Nothing is read for a leaf that owns no source of a compiled language
    and that the record does not name, and no file is opened but one a rule names."""
    from .baseline_guard import _native_name
    roots, found = import_roots(checks), {}
    compiled = {leaf: [name for name in files if getattr(languages.LANGUAGES.get(languages.of_path(name) or ""), "toolkit", None)]
                for leaf, files in owned.items()}

    def entry(path, left):
        """The candidate at ``path`` as an item, or None after saying in ``left`` why it is none."""
        target, stem = Path(root, path), binary_stem(PurePosixPath(path).name)
        if (target.parent / (stem + ".py")).exists() or (target.parent / stem / "__init__.py").exists():
            left.append({"path": path, "reason": SOURCE_BESIDE})
            return None
        module = module_name(path, roots, root)
        if module is None:
            left.append({"path": path, "reason": NO_NAME})
        return {"path": path, "module": module} if module is not None else None

    def module_file(path):
        stem, target = binary_stem(PurePosixPath(path).name), Path(root, path)
        return stem is not None and not target.is_symlink() and target.is_file() and starts_module(target, stem)

    for leaf in sorted(rewritten):
        if not (leaf in built or compiled.get(leaf)) or not no_function(root, rewritten[leaf]):
            continue
        items, left, by = [], [], "name"
        for directory in sorted({PurePosixPath(name).parent.as_posix() for name in compiled.get(leaf) or ()}):
            try:
                names = sorted(os.listdir(Path(root, directory)))
            except OSError:
                names = []
            for name in names:
                stem = binary_stem(name)
                path = name if directory == "." else directory + "/" + name
                if stem is not None and any(_same_name(source, stem) for source in compiled[leaf]
                                            if PurePosixPath(source).parent.as_posix() == directory) and module_file(path):
                    items.append(entry(path, left))
        if not any(items) and not left and leaf in built:
            by, binaries = "record", sorted(path for path in built[leaf] if _native_name(PurePosixPath(path).name))
            modules = [path for path in binaries if module_file(path)]
            if len(binaries) == 1 and modules:
                items.append(entry(binaries[0], left))
            elif modules:
                left.extend({"path": path, "reason": SEVERAL} for path in modules)
        if any(items) or left:
            found[leaf] = {"by": by, "items": [item for item in items if item], "left": left}
    return found


def probe(tree, found, checks, eligible, declared, deadline):
    """module -> what the probe says of it, for every module of ``found`` (candidates): ``{"status":
    "ok", "file": the real path the name led to, "functions": how many a knocked run replaces,
    "left": what it leaves}``, or ``{"status": why it is not asked or gave no answer}``. Each module
    is asked in ``tree``, an export of the commit that was lent what a build left, by a process of
    its own with the interpreter, the environment and the sandbox of a check a knocked run will use
    (loads_startup): the first of ``eligible`` (the checks the matrix runs) that is declared for the
    module's leaf (``declared``: check -> its leaves), else the first of them at all; within that
    check's own time and the matrix's ``deadline``."""
    usable = [name for name in eligible if loads_startup(checks[name])]
    answers = {}
    for leaf, entry in sorted(found.items()):
        own = [name for name in usable if leaf in declared.get(name, ())]
        template = checks[(own or usable)[0]] if usable else None
        for item in entry["items"]:
            module = item["module"]
            if module in answers:
                continue
            remaining = deadline - time.monotonic()
            if template is None or remaining <= 1:
                answers[module] = {"status": NO_INTERPRETER if template is None else TIMED_OUT}
                continue
            check = core._checks([{
                "name": "extension-probe", "argv": [template["argv"][0], "-B", "-c", _PROBE, module],
                "timeout": max(1, int(min(template.get("timeout") or remaining, remaining))),
                **{key: template[key] for key in ("env", "env_allowlist", "sandbox", "assets", "caches", "dependencies",
                                                  "network", "gpus", "runtime") if key in template}}])[0]
            result = core._run_check(tree, check)
            said = next((line[len(MARK):] for line in str(result.get("stdout") or "").splitlines() if line.startswith(MARK)), None)
            try:
                read = json.loads(said) if said is not None else None
            except ValueError:
                read = None
            if not isinstance(read, dict) or not isinstance(read.get("status"), str):
                read = {"status": TIMED_OUT if result.get("status") == "timed_out" else NO_ANSWER}
            answers[module] = read
    return answers


def judged(found, answers, tree):
    """(leaf -> how it is knocked out through its extension, leaf -> why it is not), from the
    candidates ``found``, the probe's ``answers`` and the export ``tree`` the probe asked in (None:
    none could be made). A leaf is knocked out through the modules of its own that loaded from the
    candidate's own file and of which a knocked run replaces a function: ``{"modules": their names,
    "paths": their files, "unreplaced": what a knocked run leaves of them, "others": the leaf's other
    candidates, each with ``module`` or ``path`` and its ``reason``}``. A leaf with no such module
    is not, and the second mapping says for it ``{"modules": its candidates by name or path,
    "reason": the first one's}``."""
    through, not_through = {}, {}
    for leaf, entry in found.items():
        good, others = [], [{"path": item["path"], "reason": item["reason"]} for item in entry["left"]]
        for item in entry["items"]:
            answer = answers.get(item["module"]) or {"status": NO_EXPORT if tree is None else NO_ANSWER}
            reason = answer["status"]
            if reason == "ok" and tree is not None \
                    and answer.get("file") != os.path.normcase(os.path.realpath(Path(tree, item["path"]))):
                reason = ELSEWHERE
            elif reason == "ok" and not answer.get("functions"):
                reason = NO_FUNCTION
            if reason == "ok":
                good.append((item, answer))
            else:
                others.append({"module": item["module"], "reason": reason})
        # Another built file of a module that is knocked out (the same module as another interpreter built
        # it) is not loaded and is nothing a knocked run leaves.
        others = [other for other in others if other.get("module") not in {item["module"] for item, _ in good}]
        if good:
            # A candidate of the leaf that is not knocked out is code of the leaf a knocked run leaves as it is.
            through[leaf] = {"modules": [item["module"] for item, _ in good], "paths": [item["path"] for item, _ in good],
                             "unreplaced": [*(name for _, answer in good for name in answer.get("left") or ()),
                                            *((other.get("module") or other["path"]) + " (module: " + other["reason"] + ")"
                                              for other in others)],
                             "others": others}
        else:
            not_through[leaf] = {"modules": [other.get("module") or other["path"] for other in others],
                                 "reason": others[0]["reason"]}
    return through, not_through


def write(directory, tree, paths, guarded):
    """Write the startup file of one knocked run into the new directory ``directory`` and return the
    directory: the extension modules at ``paths`` in the export ``tree`` get what they hand out
    replaced when they are loaded; ``guarded``: unless a module is being imported. The directory and
    the file are left for reading alone by their modes: a check's process must be shown the directory
    to load the file (hooked), and what a check writes beside the modules on its path, as an
    interpreter's own cache does, does not land there."""
    from .leaf_test_validity import _GUARD, KNOCKED
    directory = Path(directory)
    directory.mkdir(mode=0o700)
    files = sorted(os.path.normcase(os.path.realpath(Path(tree, path))) for path in paths)
    text = _HOOK.replace("__FILES__", repr(files)).replace("__GUARDED__", repr(bool(guarded))) \
        .replace("__MESSAGE__", repr(KNOCKED)).replace("__GUARD__", _GUARD)
    (directory / HOOK).write_text(text, encoding="utf-8")
    os.chmod(directory / HOOK, 0o400)
    os.chmod(directory, 0o500)
    return directory


def hooked(check, directory):
    """``check`` as it runs with the startup file of ``directory`` (write): the directory stands
    before what the check's process would have had as ``PYTHONPATH`` (its own value, else the one it
    inherits: runtime_guard.check_environment), and the check's sandbox shows it the directory."""
    before = runtime_guard.check_environment(check).get("PYTHONPATH")
    return {**check, "env": {**(check.get("env") or {}),
                             "PYTHONPATH": str(directory) + (os.pathsep + before if before else "")},
            "_writable": [*(check.get("_writable") or ()), str(directory)]}


def remove(directory):
    """Take the directory of a startup file (write) away again."""
    try:
        os.chmod(directory, 0o700)
        os.chmod(Path(directory, HOOK), 0o600)
    except OSError:
        pass
    import shutil
    shutil.rmtree(directory, ignore_errors=True)
