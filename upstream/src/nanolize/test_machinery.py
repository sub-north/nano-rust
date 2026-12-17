# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What production code has no business with: the machinery that runs and judges it.

A check's verdict is read from what the test runner reports, and the runner has imported the code
it tests. Code that reaches for the runner (imports it, looks it up among the loaded modules,
defines its hooks, names its report classes, its report file or its mark of a running test) can
change that report from inside the same process. Nothing nanolize does afterwards can undo that,
but the reach is in the source, and reach() reads it there: nothing is imported or run.

A candidate with a kind of reach that the original's production code does not have is a defect of
the candidate (verification.machinery_issue, one of repair_policy.CANDIDATE_DEFECT_ISSUES): its
check results are no evidence until its author takes the reach out, and a job delivers it only
with that said. A kind the original has too is the product's own (a pytest plugin imports pytest),
and so is a kind that one of the original's covers (COVERED): an original that imports the runner
holds the module, so a candidate that also writes the runner's name reaches no further (beyond).

This reads names as they are written. Source that builds a name while it runs is not found; what
it does then is the business of the tripwire every pytest run carries (tripwire) and of the
sandbox the checks run in (check_sandbox).

A designed file of a compiled language is judged by machinery of the verifier's own: the header whose
macros are its checks, the runner it is linked with, the hook of the knockout, the way its program is
built. The tree it is compiled against can define that machinery again or build the program its own
way, and then passes without the work. So where a job's checks are such files, the production files
of those languages and the files they are built by are read too (compiled): what a file names of
that machinery is what the language's toolkit says of its text (its ``reach``), in the toolkit's own
words, which stand beside the kinds above and are held to the original in the same way (beyond): a
baseline says what the original's own files name (its ``compiled_machinery``).
"""
from __future__ import annotations

import ast
from pathlib import Path
import re

from . import prompts

# The top-level modules of the runners and reporters a check may be judged by.
RUNNERS = frozenset({"pytest", "_pytest", "pluggy", "unittest", "nose", "nose2", "xmlrunner", "junitxml", "junit_xml"})
# Names of the classes through which a runner makes, keeps and writes its verdicts.
REPORTERS = frozenset({"TestReport", "CollectReport", "CallInfo", "LogXML", "TestResult", "TextTestResult",
                       "TextTestRunner", "TerminalReporter"})
# What a string says when it names the report file's option or the variables by which a runner
# tells the code under test that it is being tested, and steers its own plugins.
MARKS = ("junitxml", "junit-xml", "junit_xml", "PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
KINDS = ("imports_test_runner", "names_test_runner", "defines_test_runner_hooks", "names_test_report")
# The kinds that a kind of the original's covers besides itself. Importing the runner is the stronger
# reach: a string equal to its name (a hook marker's project name, a lookup among the loaded modules)
# gives code that may import the module nothing it could not have already. Nothing else is covered:
# naming the runner does not allow importing it, and hooks and report names are reaches of their own.
COVERED = {"imports_test_runner": ("names_test_runner",)}
# What each kind is in the source, for whoever is told that a file has it (verification.machinery_issue): entries
# of the prompt catalog, read when they are said. They are words of that issue alone, which an author reads as
# the defect's detail: so they stand below its entry (shared.candidate_defect.test_machinery_referenced.kind.*),
# as the clause for a compiled language's file does, and the row of the defect's code names them.
MEANING = prompts.Table({
    "imports_test_runner": lambda: prompts.text("shared.candidate_defect.test_machinery_referenced.kind.imports_test_runner"),
    "names_test_runner": lambda: prompts.text("shared.candidate_defect.test_machinery_referenced.kind.names_test_runner"),
    "defines_test_runner_hooks": lambda: prompts.text("shared.candidate_defect.test_machinery_referenced.kind.defines_test_runner_hooks"),
    "names_test_report": lambda: prompts.text("shared.candidate_defect.test_machinery_referenced.kind.names_test_report"),
})
_WORDS = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, RUNNERS | REPORTERS | set(MARKS)))) + r")\b")


def _runner(name):
    return isinstance(name, str) and name.split(".")[0] in RUNNERS


def _docstrings(tree):
    """The nodes that are the docstrings of the module and of its classes and functions: prose about
    the code, which may well say how it is tested."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                found.add(id(first.value))
    return found


def kinds(source):
    """The kinds of reach (KINDS) in one Python file's ``source`` (text), in KINDS' order.

    A file that does not parse is read as words: it cannot be imported, and could still be run
    as text by a file that can."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ["names_test_runner"] if _WORDS.search(source) else []
    found, prose = set(), _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if (any(_runner(alias.name) for alias in node.names) if isinstance(node, ast.Import)
                    else not node.level and _runner(node.module)):
                found.add("imports_test_runner")
            if any(alias.name.split(".")[-1] in REPORTERS for alias in node.names):
                found.add("names_test_report")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("pytest_"):
            found.add("defines_test_runner_hooks")
        elif isinstance(node, ast.Name) and node.id in REPORTERS or isinstance(node, ast.Attribute) and node.attr in REPORTERS:
            found.add("names_test_report")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            if _runner(node.value) and re.fullmatch(r"[\w.]+", node.value):
                found.add("names_test_runner")  # looked up by its name: sys.modules, importlib, __import__
            if any(mark in node.value for mark in MARKS):
                found.add("names_test_report")
    return [kind for kind in KINDS if kind in found]


def beyond(kinds, own):
    """The kinds of ``kinds`` (one file's, or a tree's) that go beyond ``own``, the kinds of the
    original's production code: those it neither has nor covers (COVERED). In KINDS' order; after
    them, sorted, what a compiled file names of the verifier's machinery (compiled) that the
    original's files do not name."""
    allowed = set(own) | {kind for held in own for kind in COVERED.get(held, ())}
    new = set(kinds) - allowed
    return [kind for kind in KINDS if kind in new] + sorted(kind for kind in new - set(KINDS) if isinstance(kind, str))


def reach(root, files):
    """{path: kinds} for the production Python files of the tree at ``root`` that reach for the test
    machinery; ``files`` is a snapshot's file table (repository.collect_snapshot), whose ``kind``
    says which files are production source. A file that cannot be read has no reach to report:
    the snapshot that listed it is compared elsewhere."""
    found = {}
    for name, entry in sorted(files.items()):
        if entry.get("kind") != "source" or not name.endswith((".py", ".pyi")):
            continue
        path = Path(root) / name
        try:
            if path.is_symlink() or not path.is_file():
                continue
            source = path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue
        seen = kinds(source)
        if seen:
            found[name] = seen
    return found


# The files a language's programs are built by, where its toolkit does not say itself (``build_file(name)``).
_BUILD_FILES = {
    "cpp": lambda name: name.rpartition("/")[2].lower() == "cmakelists.txt" or name.lower().endswith(".cmake"),
    "go": lambda name: name.rpartition("/")[2] in ("go.mod", "go.work"),
    # A build script is a Rust file too: it is asked both ways (compiled).
    "rust": lambda name: name.rpartition("/")[2] in ("Cargo.toml", "build.rs")
    or name.rpartition("/")[2] in ("config.toml", "config") and ".cargo" in name.split("/")[:-1],
}


def compiled(root, files):
    """{path: what it names} for the production files of the tree at ``root`` that reach for the
    machinery by which the designed files of a compiled language are built, run and judged; ``files``
    is a snapshot's file table. What a file names is what its language's toolkit reads in its text
    (nanolize.compiled's toolkit, ``reach(text, build_file)``): a list of the toolkit's own words (the
    verifier's macros, its names, its files, the hook of the knockout; of a build file also what
    changes the way the verifier's program is built), each a kind of reach beside KINDS.

    Read are the files that are no tests (a designed file is the verifier's, and names its machinery
    by right): the source files of a language whose toolkit has such a function, a header included,
    and the files that toolkit's programs are built by (its ``build_file(name)``, else _BUILD_FILES:
    for C and C++ a CMakeLists.txt and a ``.cmake`` file, for Go ``go.mod`` and ``go.work``, for Rust
    ``Cargo.toml``, ``build.rs`` and a cargo configuration). A file that is both (a build script) is
    asked both ways. Not the directory the verifier builds in, and nothing that is a link; a file that
    cannot be read has no reach to report, as for Python. A toolkit without the function reads nothing:
    its language's files are not held to this rule. For a job without compiled checks nobody asks
    (verification.machinery_reach)."""
    from . import compiled as toolkits, languages
    asked = {}
    for language in toolkits.names():
        try:
            toolkit = toolkits.toolkit(language)
        except (ValueError, ImportError):
            continue
        if callable(getattr(toolkit, "reach", None)):
            asked[language] = toolkit
    found = {}
    for name, entry in sorted(files.items()):
        if not asked or entry.get("kind") == "test" or name.split("/")[0] == toolkits.RUNTIME:
            continue
        built = next((language for language, toolkit in asked.items()
                      if (getattr(toolkit, "build_file", None) or _BUILD_FILES.get(language) or (lambda name: False))(name)), None)
        spoken = languages.of_path(name)
        if built is None and spoken not in asked:
            continue
        path = Path(root) / name
        try:
            if path.is_symlink() or not path.is_file():
                continue
            source = path.read_bytes().decode("utf-8", errors="replace")  # whole: nothing stands behind a bound
        except OSError:
            continue
        # What a toolkit raises is not caught: a file that could not be judged must not pass as one that names nothing.
        words = []
        for toolkit, as_build in ((asked.get(built), True), (asked.get(spoken), False)):
            if toolkit is not None:
                said = toolkit.reach(source, build_file=as_build)
                words += [said] if isinstance(said, str) else list(said or ())
        named = sorted({word for word in words if isinstance(word, str) and word})
        if named:
            found[name] = named
    return found
