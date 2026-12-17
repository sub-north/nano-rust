# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What kept code names of what a selection drops.

A file that is kept as the original's code is in every candidate byte for byte: no author edits
it. Where such a file names a file, a directory or a module of the original that the selection
leaves out, the edition holds a name of something that is not there, and nobody can mend it: a
build script that lists the packages of dropped projects (the result does not install), a
registry that imports dropped modules, a build file that compiles dropped sources. The scope
check finds what kept code imports (by the structure index, where a review has one); a path in a
string is no import, and this check reads for those too. It needs no index: it reads the kept
files as text.

``check`` answers for one planned selection: the findings, each a kept file, the line, what it
names as written, the path of the original that is meant, and the capabilities that go with it.
``named`` answers for a whole plan, before any selection: for each capability, the capabilities
its files name, which the review's agent is told so that it proposes to keep no code that names
what its proposal drops. ``submitted`` is the gate of a submission: findings hold it back
(KeptNamesDropped) unless it carries a written reason, as the scope check's findings do.

What counts as naming. In a Python file: an import statement (absolute or relative; one under
``try`` with a clause for the failed import, in the ``else`` of such a ``try``, or under ``if
TYPE_CHECKING``, is guarded and holds nothing back), a string literal that is such a path or such a dotted module, and the literal parts
of a path that is joined (``os.path.join("a", "b")``, ``Path("a") / "b"``). Docstrings and comments
are prose. In any other text file: a word that is such a path, outside a comment. A path is read
from the repository's root and from the directory of the file that names it. Prose files (a
README, a license, documentation) are not read: a name there breaks nothing. What is dropped: a
source file that only capabilities the selection leaves out own, a directory all of whose source
files are such, and any other tracked file under paths that only such capabilities name.

Nothing here raises for a file it cannot read or parse: the file is read as plain text, or left
out (``unread``), and the check says what it found in the rest.
"""

from __future__ import annotations

import ast
import os
import posixpath
import re
from pathlib import Path

MAX_SOURCE = 1024 * 1024      # bytes of one kept file that are read; a larger one is a data table and is left out
MAX_PARSED = 256 * 1024       # bytes of a Python file that are parsed; a larger one is read as text
MAX_FILES = 4000              # kept files one check reads; it says how many it left out
MAX_NAMED = 8000              # files that are read for what every capability names (named); the rest name nothing there
MAX_SITES = 200               # findings one check returns; it counts them all
MAX_TEXT = 300                # characters of a name as written that a finding carries
RECEIPT_ENTRIES = 12          # findings a refusal's words list; the record holds them all
JOB_RECORD = "kept-names.json"  # in a job's directory: what the check found for the job's selection

# Suffixes and names of prose: what such a file names is said to a reader, and nothing is built or loaded from it.
PROSE_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".adoc", ".txt", ".html", ".htm", ".tex", ".ipynb", ".svg", ".pdf", ".csv", ".tsv",
                            ".png", ".jpg", ".jpeg", ".gif", ".bib", ".po", ".pot"})
PROSE_NAMES = ("license", "licence", "notice", "authors", "contributors", "changelog", "changes", "history", "readme", "copying",
               "contributing", "code_of_conduct", "security", "citation", "todo", "news", "thanks")
# Text files with a prose suffix that are read all the same: what a build reads.
BUILD_NAMES = frozenset({"cmakelists.txt", "manifest.in", "sources.txt"})
_BUILD_PATTERN = re.compile(r"^(requirements|constraints)[\w.\-]*\.txt$")
# How a line comment starts, by suffix; a file of none of these has "#" comments (configuration, shell, build files).
_SLASHES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".m", ".mm", ".java", ".js", ".jsx", ".mjs",
                      ".cjs", ".ts", ".tsx", ".go", ".rs", ".swift", ".kt", ".kts", ".cs", ".scala", ".proto", ".gradle", ".groovy", ".glsl",
                      ".cl", ".metal", ".php", ".dart", ".zig", ".v", ".sv", ".jsonc", ".json5"})
_NO_COMMENTS = frozenset({".json"})
_DASHES = frozenset({".lua", ".sql", ".hs", ".ada", ".vhd", ".vhdl"})
# A word that can be a path or a dotted name: what a path is written with, as one run of characters.
_WORD = re.compile(r"[A-Za-z0-9_.\-+@~/\\]+")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_IMPORT_FAILURES = frozenset({"ImportError", "ModuleNotFoundError"})
_LEAVING = frozenset({"exit", "quit", "_exit", "abort"})  # sys.exit, exit, quit, os._exit, os.abort
_JOINERS = frozenset({"join", "joinpath", "Path", "PurePath", "PosixPath", "PurePosixPath", "WindowsPath", "PureWindowsPath"})


class KeptNamesDropped(ValueError):
    """A submission whose kept files name what its selection drops, with no written reason.

    Its text is for any reader: capabilities by their labels and counts, no path. ``holders``
    says the same in ids, for a page that words it itself. ``details`` is the owner's: the
    files, the lines and the names. ``findings``: what ``check`` found."""

    def __init__(self, findings, labels):
        self.findings, self.holders = findings, holders(findings)
        self.details = [words(item, labels) for item in holding(findings)[:RECEIPT_ENTRIES]]
        super().__init__(sentence(findings, labels))


def _strings(value):
    return [item for item in value or () if isinstance(item, str)]


def tracked(root, commit=None):
    """The files of the original, as the commit of the review has them (HEAD without one): what
    a name in a kept file can mean. An empty set where Git cannot say; the plan's own files are
    then all there is to go by."""
    from .repository import run_git
    try:
        done = run_git(Path(root), "ls-tree", "-r", "--name-only", "-z", commit or "HEAD", timeout=60, fetches=False)
    except (OSError, ValueError, RuntimeError):
        return frozenset()
    except Exception:  # a Git that cannot be started is no reason to refuse a selection
        return frozenset()
    if done.returncode or not done.stdout:
        return frozenset()
    return frozenset(name for name in done.stdout.decode("utf-8", "surrogateescape").split("\0") if name)


def _universe(plan, files):
    """Every file a name can mean: the tracked ones, and what the plan itself names."""
    known = set(files or ())
    known.update(_strings((plan.get("inventory") or {}).keys()))
    for node in plan.get("capabilities") or ():
        known.update(_strings(node.get("files")))
    known.update(_strings((plan.get("manifest") or {}).get("carry")))
    return known


def _owners(plan, universe):
    """Each file's capabilities: those that own it as source, and for any other file those whose
    paths hold it (a configuration file, a kernel, a data file in a capability's directory)."""
    from .capabilities import _covers
    nodes = [node for node in plan.get("capabilities") or () if isinstance(node, dict) and isinstance(node.get("id"), str)]
    owners = {}
    for node in nodes:
        for name in _strings(node.get("files")):
            owners.setdefault(name, set()).add(node["id"])
    source = set(owners)
    selectors = [(node["id"], _strings(node.get("paths"))) for node in nodes]
    for name in universe - source:
        holders = {key for key, paths in selectors if any(_covers(path, name) for path in paths)}
        if holders:
            owners[name] = holders
    return owners, source


def absent(planned, files=None):
    """What the selection of ``planned`` leaves out of the edition: (files, directories, owners).

    A source file that only capabilities the selection leaves out own, and that the selection
    does not hold or carry; any other file under paths that only such capabilities name; and
    every directory whose source files are all such (a directory with no source file of the
    plan is none: nothing says that it goes). ``owners``: each such path's capabilities, a
    directory's being those of the files under it."""
    from .capabilities import carried_paths
    selection = planned.get("selection") or {}
    removed = set(_strings(selection.get("removed")))
    held = set(_strings(selection.get("retained_files"))) | set(carried_paths(planned))
    universe = _universe(planned, files)
    owners, source = _owners(planned, universe)
    gone = {name for name, who in owners.items() if who <= removed and name not in held}
    stays, goes = set(), {}
    for name in source | gone:
        parts = name.split("/")
        for depth in range(1, len(parts)):
            directory = "/".join(parts[:depth])
            if name in gone:
                goes.setdefault(directory, set()).update(owners.get(name, ()))
            elif name in source:
                stays.add(directory)
    # (a directory that holds a kept or carried file of any kind stays, whatever its source files do)
    for name in held:
        parts = name.split("/")
        stays.update("/".join(parts[:depth]) for depth in range(1, len(parts)))
    directories = {name: who for name, who in goes.items() if name not in stays
                   and any(item in source for item in gone if item.startswith(name + "/"))}
    return gone, directories, {**{name: owners[name] for name in gone}, **directories}


def _modules(paths, universe):
    """The dotted names Python code can load each of ``paths`` by: {name: path}. From the
    repository's root, from a ``src`` or ``lib`` directory at its head, and from the first
    directory of the path that is a package (it has an ``__init__.py``) where the ones above it
    are none, which is how a project's own layout is installed. A package's name is its
    directory's. One segment alone is no name here: it could be any word."""
    found = {}
    for path in paths:
        if not path.endswith((".py", ".pyi")):
            continue
        parts = path.rsplit(".", 1)[0].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        starts = {0}
        if parts and parts[0] in {"src", "lib", "python"}:
            starts.add(1)
        for depth in range(len(parts) - 1):
            if "/".join(parts[:depth + 1]) + "/__init__.py" in universe and not (
                    depth and "/".join(parts[:depth]) + "/__init__.py" in universe):
                starts.add(depth)
        for start in starts:
            name = ".".join(parts[start:])
            if name.count(".") >= 1 and all(part.isidentifier() for part in parts[start:]):
                found.setdefault(name, path)
    return found


class _Names:
    """What a word of a kept file can mean among ``targets`` (files) and ``directories``, and
    which Python modules those are. ``present``: the files that stay, by which a word that also
    names one of them names nothing that is gone."""

    def __init__(self, targets, directories, universe):
        self.files, self.directories = set(targets), set(directories)
        present = set(universe) - self.files
        self.stems = {}
        for name in self.files:
            stem = name.rsplit(".", 1)[0] if "." in posixpath.basename(name) else None
            if stem and "/" in stem:
                self.stems.setdefault(stem, name)
        for name in present:
            self.stems.pop(name.rsplit(".", 1)[0], None)
        staying = _modules(present, universe)
        self.modules = {name: path for name, path in _modules(self.files, universe).items() if name not in staying}
        # A package that is gone as a whole: its directory's dotted names, by any module under it.
        for name, path in list(self.modules.items()):
            parts, where = name.split("."), posixpath.dirname(path)
            while len(parts) > 2 and where in self.directories:
                parts, package = parts[:-1], ".".join(parts[:-1])
                if package in staying or package in self.modules:
                    break
                self.modules[package] = where
                where = posixpath.dirname(where)

    def path(self, word, beside):
        """The file or directory that ``word`` names, read from the root and from ``beside`` (the
        directory of the file that says it): (path, kind) or None. One segment alone names a
        file only (with its suffix), beside the file that says it: a directory's name is any word."""
        text = word.replace("\\", "/").strip()
        while text.startswith("./"):
            text = text[2:]
        text = text.rstrip("/.,:;")
        if not text or text.startswith(("/", "~")) or "://" in word or len(text) > 400:
            return None
        single = "/" not in text
        for base in ("", beside):
            if single and not base and beside:
                continue  # one word is read beside its file, where a sibling is named so
            name = posixpath.normpath(posixpath.join(base, text)) if base or ".." in text else text
            if name.startswith(".."):
                continue
            if name in self.files:
                return name, "file"
            if single:
                continue
            if name in self.directories:
                return name, "directory"
            if name in self.stems:
                return self.stems[name], "file"
        return None

    def module(self, name):
        """The file or directory the dotted ``name`` loads, or a longer name under it: path or None."""
        return self.modules.get(name)


def _prose(path):
    name = posixpath.basename(path).lower()
    if name in BUILD_NAMES or _BUILD_PATTERN.match(name):
        return False
    stem, suffix = (name.rsplit(".", 1)[0], "." + name.rsplit(".", 1)[1]) if "." in name else (name, "")
    return suffix in PROSE_SUFFIXES or stem.startswith(PROSE_NAMES)


def _guards(tree):
    """The lines of ``tree`` that stand under a guard, as the scope check reads one: the body of a
    ``try`` with a clause that names the failed import and goes on (one that raises or exits
    needs the module after all), and what stands under ``if TYPE_CHECKING``. The ``else`` of
    such a ``try`` is guarded too: it runs only where the optional module of the body is there
    (``try: import caffe2 ... except ImportError: pass else: from .api import *``), so the kept
    code is written to stand without what it loads there. A clause for every exception names no
    failed import and guards nothing."""
    guarded = set()

    def named(handler):
        kinds = handler.type
        names = kinds.elts if isinstance(kinds, ast.Tuple) else [kinds] if kinds is not None else []
        return any((isinstance(name, ast.Name) and name.id in _IMPORT_FAILURES)
                   or (isinstance(name, ast.Attribute) and name.attr in _IMPORT_FAILURES) for name in names)

    def leaves(statements):
        for statement in statements:
            for node in ast.walk(statement):
                if isinstance(node, ast.Raise):
                    return True
                if isinstance(node, ast.Call):
                    func = node.func
                    if (func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else "") in _LEAVING:
                        return True
        return False

    def mark(statements):
        for statement in statements:
            for node in ast.walk(statement):
                if hasattr(node, "lineno"):
                    guarded.add(node.lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(named(handler) and not leaves(handler.body) for handler in node.handlers):
            mark(node.body)
            mark(node.orelse)
        elif isinstance(node, ast.If):
            test = node.test
            if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"):
                mark(node.body)
    return guarded


def _docstrings(tree):
    """The string nodes of ``tree`` that are docstrings or bare string statements: prose."""
    found = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        for statement in body if isinstance(body, list) else ():
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                found.add(id(statement.value))
    return found


def _joined(node):
    """The literal segments a path is joined of at ``node``: the leading run of string arguments
    of a call that joins paths, or the operands of ``/`` between strings and such calls. None
    where the node joins nothing, or less than two segments are written out."""
    def text(value):
        return value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None

    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
        if name not in _JOINERS:
            return None
        parts = []
        for value in node.args:
            if text(value) is None:
                break
            parts.append(text(value))
        return parts if len(parts) >= 2 else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _joined(node.left) or ([text(node.left)] if text(node.left) is not None else None)
        if left is None and isinstance(node.left, ast.Call):
            inner = node.left.args[:1]
            left = [text(inner[0])] if inner and text(inner[0]) is not None else None
        right = text(node.right)
        return [*left, right] if left and right is not None else None
    return None


def _python(source, path, names):
    """What the Python file ``path`` names: [(line, written, target, kind, quiet)], or None where
    it does not parse (it is then read as text)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    found, guarded, prose, beside = [], _guards(tree), _docstrings(tree), posixpath.dirname(path)
    package = beside.split("/") if beside else []

    def loads(module, line, written):
        target = names.module(module)
        if target is not None:
            found.append((line, written, target, "import", "guarded" if line in guarded else None))
        return target is not None

    def beside_file(parts, line, written):
        # a relative import: read as a path beside the file that says it
        base = "/".join(parts)
        for name in (base + ".py", base + "/__init__.py", base + ".pyi"):
            if name in names.files:
                found.append((line, written, name, "import", "guarded" if line in guarded else None))
                return True
        if base in names.directories:
            found.append((line, written, base, "import", "guarded" if line in guarded else None))
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                loads(alias.name, node.lineno, "import " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            written = "from " + "." * node.level + (node.module or "") + " import " + ", ".join(alias.name for alias in node.names)
            if node.level:
                if node.level - 1 > len(package):
                    continue
                base = package[:len(package) - (node.level - 1)] + (node.module.split(".") if node.module else [])
                if not beside_file(base, node.lineno, written):
                    for alias in node.names:
                        beside_file([*base, alias.name], node.lineno, written)
            elif node.module and not loads(node.module, node.lineno, written):
                for alias in node.names:
                    loads(node.module + "." + alias.name, node.lineno, written)
        elif isinstance(node, (ast.Call, ast.BinOp)):
            parts = _joined(node)
            if parts:
                hit = names.path("/".join(part.strip("/\\") for part in parts if part), beside)
                if hit is not None:
                    found.append((node.lineno, "/".join(parts), hit[0], hit[1], None))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            for line, written, target, kind in _words(node.value, beside, names, node.lineno, dotted=True):
                found.append((line, written, target, kind, None))
    return found


def _words(text, beside, names, line, dotted=False):
    """The paths (and, with ``dotted``, the dotted modules) among the words of ``text``."""
    for match in _WORD.finditer(text):
        word = match.group()
        if len(word) < 3 or ("/" not in word and "\\" not in word and "." not in word):
            continue
        hit = names.path(word, beside)
        if hit is not None:
            yield line + text.count("\n", 0, match.start()), word, hit[0], hit[1]
        elif dotted and _DOTTED.fullmatch(word):
            target = names.module(word)
            if target is not None:
                yield line + text.count("\n", 0, match.start()), word, target, "module"


def _comment_marks(path):
    name = posixpath.basename(path).lower()
    suffix = "." + name.rsplit(".", 1)[1] if "." in name else ""
    if suffix in _NO_COMMENTS:
        return ()
    if suffix in _SLASHES:
        return ("//",)
    if suffix in _DASHES:
        return ("--",)
    return ("#",)


def _text(source, path, names):
    """What a text file names, line by line; a word after the file's comment mark, or inside a
    ``/* */`` block of a file with ``//`` comments, is marked as a comment's."""
    found, marks, beside, inside = [], _comment_marks(path), posixpath.dirname(path), False
    blocks = "//" in marks
    for number, line in enumerate(source.splitlines(), 1):
        if len(line) > 20000:
            continue  # a generated line: no build reads a path out of it
        cut = len(line)
        for mark in marks:
            at = line.find(mark)
            # ("#include" and its like are no comment, and a mark inside a URL or a quoted word is none)
            while at >= 0 and ((mark == "#" and re.match(r"#\s*(include|import|define|if|ifdef|ifndef|else|elif|endif|pragma|undef|error|warning)\b", line[at:]))
                               or (mark == "//" and at and line[at - 1] == ":") or line[:at].count('"') % 2 or line[:at].count("'") % 2):
                at = line.find(mark, at + 1)
            if at >= 0:
                cut = min(cut, at)
        for where, written, target, kind in _words(line, beside, names, number, dotted=path.endswith((".py", ".pyi", ".cfg", ".toml", ".ini", ".in"))):
            start = line.find(written)
            quiet = "comment" if inside or (start >= cut) else None
            found.append((where, written, target, kind, quiet))
        if blocks:
            opened, closed = line.rfind("/*"), line.rfind("*/")
            if opened > closed:
                inside = True
            elif closed > opened:
                inside = False
    return found


def read(root, path, names):
    """What the kept file ``path`` names among ``names``: (references, why it was left unread or
    None). A file that is prose ("prose": nothing is built or loaded from what it names), too
    large, a link out of the tree or not there is not read; a binary one names nothing."""
    if _prose(path):
        return [], "prose"
    target = Path(root) / path
    try:
        if target.is_symlink() or not target.is_file():
            return [], "missing"
        if target.stat().st_size > MAX_SOURCE:
            return [], "large"
        raw = target.read_bytes()
    except OSError:
        return [], "unreadable"
    if b"\0" in raw[:8192]:
        return [], None  # a binary resource names nothing a reader of text can find
    source = raw.decode("utf-8", "replace")
    found = None
    if path.endswith((".py", ".pyi")) and len(raw) <= MAX_PARSED:
        found = _python(source, path, names)
    if found is None:
        found = _text(source, path, names)
    return found, None


def _sources(planned, carried, absent_files):
    """The files of ``planned`` that are in every candidate unchanged: what its manifest carries
    for this selection, and the files of the capabilities ``carried`` that the selection keeps
    (a selection's own, before the review is made again on the manifest that carries them)."""
    from .capabilities import carried_paths
    kept = set(_strings((planned.get("selection") or {}).get("kept")))
    names = set(carried_paths(planned))
    chosen = set(_strings(carried))
    for node in planned.get("capabilities") or ():
        if node.get("id") in chosen and node.get("id") in kept:
            names.update(_strings(node.get("files")))
    return sorted(names - set(absent_files))


def check(root, planned, carried=(), *, files=None):
    """What the kept files of the selection ``planned`` name of what it drops.

    ``carried``: capabilities the selection keeps as the original's beside what its manifest
    carries (a page's ``carried``, where the plan is still the review's own). ``files``: the
    tracked files of the original (``tracked``), for a caller that has them.

    Returns {"findings": [...], "holding": n, "quiet": n, "read": n, "unread": {reason: n},
    "total": n}. A finding: ``file`` (the kept file), ``line``, ``names`` (the word as written),
    ``path`` (what is meant), ``kind`` (file, directory, module, import), ``capabilities`` (the
    dropped capabilities it goes with), ``kept`` (the capabilities that hold the kept file, the
    kept ones of the selection first), ``reason`` (why the file is kept, by the manifest:
    file_choice for a path it lists without a reason; owner_choice for a page's choice), ``sites`` (how often the file names that path) and
    ``quiet`` (comment, guarded) where the name holds nothing back. One finding for each kept
    file and path, the first line; at most MAX_SITES of them, the ones that hold back first."""
    from .capabilities import OWNER_KEEPS, carried_paths
    if files is None:
        files = tracked(root, planned.get("git_head"))
    gone, directories, owners = absent(planned, files)
    report = {"findings": [], "holding": 0, "quiet": 0, "read": 0, "unread": {}, "total": 0}
    if not gone:
        return report
    names = _Names(gone, directories, _universe(planned, files))
    held_by, kept = {}, set(_strings((planned.get("selection") or {}).get("kept")))
    for node in planned.get("capabilities") or ():
        for name in _strings(node.get("files")):
            held_by.setdefault(name, []).append(node["id"])
    reasons, listed = (planned.get("manifest") or {}).get("carry_reasons") or {}, set(carried_paths(planned))
    found = {}
    for path in _sources(planned, carried, gone)[:MAX_FILES]:
        references, unread = read(root, path, names)
        if unread == "prose":
            continue  # by design, and no gap of the check
        if unread:
            report["unread"][unread] = report["unread"].get(unread, 0) + 1
            continue
        report["read"] += 1
        for line, written, target, kind, quiet in references:
            if target == path:
                continue
            key = (path, target)
            if key in found:
                found[key]["sites"] += 1
                if found[key].get("quiet") and not quiet:  # a name that holds back wins over one in a comment
                    found[key].update({"line": line, "names": written[:MAX_TEXT], "kind": kind})
                    found[key].pop("quiet", None)
                continue
            holders = sorted(held_by.get(path, ()), key=lambda name: (name not in kept, name))
            found[key] = {"file": path, "line": line, "names": written[:MAX_TEXT], "path": target, "kind": kind,
                          "capabilities": sorted(owners.get(target, ())), "kept": holders,
                          "reason": reasons.get(path) or ("file_choice" if path in listed else OWNER_KEEPS), "sites": 1,
                          **({"quiet": quiet} if quiet else {})}
    skipped = len(_sources(planned, carried, gone)) - MAX_FILES
    if skipped > 0:
        report["unread"]["many"] = skipped
    ordered = sorted(found.values(), key=lambda item: (bool(item.get("quiet")), item["file"], item["line"], item["path"]))
    report.update({"findings": ordered[:MAX_SITES], "total": len(ordered),
                   "holding": sum(1 for item in ordered if not item.get("quiet")),
                   "quiet": sum(1 for item in ordered if item.get("quiet"))})
    return report


def holding(findings):
    """Of a check's findings (the report, or its list), those that hold a submission back."""
    listed = findings.get("findings", []) if isinstance(findings, dict) else findings
    return [item for item in listed if not item.get("quiet")]


def unkept(report, carried):
    """Which of the capabilities ``carried`` (a selection's choice) cannot be kept as the
    original's for what the check found, and what each names: [{"capability": id, "names":
    [dropped capability ids]}], sorted. A finding counts for every chosen capability that holds
    its file."""
    chosen, named = set(_strings(carried)), {}
    for item in holding(report):
        for name in item["kept"]:
            if name in chosen:
                named.setdefault(name, set()).update(item["capabilities"])
    return [{"capability": name, "names": sorted(named[name])} for name in sorted(named)]


def holders(report):
    """Who holds the names that hold a submission back: [{"capability": the kept capability that
    holds the file, or None for a kept file of no capability, "names": [dropped capability ids]}],
    one entry for each, sorted. Ids alone: what a page that shows the plan can say in its own words."""
    named = {}
    for item in holding(report):
        named.setdefault(item["kept"][0] if item["kept"] else None, set()).update(item["capabilities"])
    return [{"capability": name, "names": sorted(named[name])} for name in sorted(named, key=lambda name: (name is None, name or ""))]


def labels_of(plan):
    return {node["id"]: (node.get("label") if isinstance(node.get("label"), str) and node.get("label") else node["id"])
            for node in plan.get("capabilities") or () if isinstance(node, dict) and isinstance(node.get("id"), str)}


def _listed(names, labels, most=4):
    shown = ['"' + str(labels.get(name, name)) + '"' for name in names[:most]]
    return ", ".join(shown) + (" and %d more" % (len(names) - most) if len(names) > most else "")


def sentence(report, labels):
    """What holds a submission back, for any reader: the kept capabilities and the dropped ones
    they name, by their labels, and what lifts it. No path."""
    held = holding(report)
    keepers, dropped = {}, set()
    for item in held:
        for name in item["kept"][:1] or ["(a kept file of no capability)"]:
            keepers.setdefault(name, set()).update(item["capabilities"])
        dropped.update(item["capabilities"])
    total = report.get("holding", len(held)) if isinstance(report, dict) else len(held)
    parts = [_listed([name], labels) + " names code of " + (_listed(sorted(names), labels) if names else "what this selection drops")
             for name, names in sorted(keepers.items())[:4]]
    more = len(keepers) - 4
    return ("The scope check refuses this selection: code that is kept as the original's names code this selection drops "
            "(%d name%s in %d kept capabilit%s): %s%s. Kept code is never edited, so the result would hold names of files that are "
            "not there (a build script would list packages that do not exist). Stop keeping those capabilities as the "
            "original's (an author then rewrites them for this selection), or select what they name, or submit again "
            "with a written reason (scope_reason) why the job should start as it is"
            % (total, "" if total == 1 else "s", len(keepers), "y" if len(keepers) == 1 else "ies", "; ".join(parts),
               "; and %d more" % more if more > 0 else ""))


def words(item, labels):
    """One finding in the owner's words: the file, the line, the name and what it means."""
    return "%s:%d names %s (%s%s of %s)%s" % (
        item["file"], item["line"], item["names"], "the " + item["kind"] + " " if item["kind"] in {"file", "directory"} else item["kind"] + " of ",
        item["path"], _listed(item["capabilities"], labels) if item["capabilities"] else "no capability",
        ", %d times" % item["sites"] if item.get("sites", 1) > 1 else "")


def submitted(root, planned, reason=None, carried=(), *, files=None):
    """The gate of a submission: the check of its selection, or None where it finds nothing that
    holds back. With findings and no written ``reason``: KeptNamesDropped. With a reason the
    submission goes on and the answer says so (``decision``: "waived", with the reason).

    A check that cannot be made (an error nobody foresaw while reading the files) refuses
    nothing: the answer then says ``decision`` "unavailable" and why."""
    from .scope_check import written_reason
    reason = written_reason(reason)  # the scope check's own: text that says something, or the submission is refused whole
    try:
        report = check(root, planned, carried, files=files)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, MemoryError) as error:
        return {"decision": "unavailable", "error": type(error).__name__ + ": " + str(error)[:200]}
    if not report["holding"]:
        return None
    if reason is None:
        raise KeptNamesDropped(report, labels_of(planned))
    return {"decision": "waived", "reason": reason, "report": report}


def started_anyway(checked, labels):
    """What a job says of a selection that started with findings, in counts: for whoever follows it."""
    if checked["decision"] == "unavailable":
        return ("What the kept code of this selection names could not be checked (" + checked["error"] + "): "
                "nothing says whether it names code that this selection drops.")
    report = checked["report"]
    keepers = sorted({name for item in holding(report) for name in item["kept"][:1]})
    return ("Kept code of this selection names code that it drops (%d name%s; kept: %s). The job started with its "
            "owner's written reason, and kept code is never edited: an installation or an import that needs those "
            "names can fail." % (report["holding"], "" if report["holding"] == 1 else "s", _listed(keepers, labels)))


def named(root, plan, *, files=None, only=None):
    """For each capability of ``plan`` that has files: the capabilities its files name, sorted,
    without itself and without what it depends on (the planner drops a capability with what it
    depends on, so those are never dropped under it). {id: [ids]}, capabilities that name none
    left out. ``only``: the capabilities to read (all that have files without it).

    This is the selection-free reading of ``check``: every file of the original is taken for one
    that could go, and a capability is told what it names of the others. The review's agent
    reads it to propose keeping no code as the original's that names what the proposal drops.
    At most MAX_NAMED files are read, in the plan's order: in a larger repository the capabilities
    after them are told nothing here, and the check of a selection still reads what it keeps."""
    if files is None:
        files = tracked(root, plan.get("git_head"))
    universe = _universe(plan, files)
    owners, source = _owners(plan, universe)
    directories = {}
    for name in source:
        parts = name.split("/")
        for depth in range(1, len(parts)):
            directories.setdefault("/".join(parts[:depth]), set()).update(owners[name])
    nodes = {node["id"]: node for node in plan.get("capabilities") or () if isinstance(node, dict) and isinstance(node.get("id"), str)}
    # A directory that every capability shares (the package's root) names nobody in particular.
    directories = {name: who for name, who in directories.items() if len(who) <= max(3, len(nodes) // 4)}
    # (every owned file is a target here, so none is "present": a word names what it names)
    names = _Names(set(owners), set(directories), universe)
    names.stems = {name.rsplit(".", 1)[0]: name for name in owners if "." in posixpath.basename(name) and "/" in name}
    names.modules = _modules(set(owners), universe)

    def needs(start):
        seen, stack = set(), [start]
        while stack:
            for other in _strings(nodes.get(stack.pop(), {}).get("depends_on")):
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        return seen

    def above(start):
        seen, at = set(), nodes.get(start, {}).get("parent")
        while isinstance(at, str) and at in nodes and at not in seen:
            seen.add(at)
            at = nodes[at].get("parent")
        return seen

    result, left = {}, MAX_NAMED
    for key, node in nodes.items():
        mine = _strings(node.get("files"))
        if not mine or (only is not None and key not in only):
            continue
        found = set()
        for path in mine[:max(0, left)]:
            left -= 1
            references, _ = read(root, path, names)
            for _line, _written, target, _kind, quiet in references:
                if not quiet:
                    found.update(owners.get(target) or directories.get(target) or ())
        found -= {key} | needs(key) | above(key)
        if found:
            result[key] = sorted(found)
    return result
