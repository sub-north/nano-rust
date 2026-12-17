# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a capability manifest to the structure index of its repository.

The host writes the manifest: capabilities, the files each owns, dependencies and checks. The
structure index (a SQLite file that nanolize builds with a pinned tool on a copy of the
repository) says which file refers to which. ``bind_understanding`` reads the index once and
attaches to the manifest, as its ``understanding`` block, the references between capabilities
that the index resolved through an import: counts for each ordered pair, nothing else. The
places of those references, the pairs that rest on name matches alone and the files the index
does not cover go into a report beside the index, never into the manifest.

The index is untrusted data, read with fixed queries and without changing its file. What it
says is planning information: never execution permission, behavioral evidence or a dependency.
Dependencies and checks are the manifest's own.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import posixpath
import re
import sqlite3
import subprocess
import unicodedata
from pathlib import Path, PurePosixPath

from . import codegraph_tool, languages
from .records import digest as _digest
from .repository import (MAX_ENTRIES, MAX_FILES, blocking, classify, collect_snapshot, is_skipped_dir,
                         may_be_production, recovered_test, run_git, stops_every_reader, submodule_state)

MAX_EDGES = 50000
MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_TEXT = 4000
# What is read of an index: its file, the rows of its node and edge tables, and the reference
# sites a binding report lists (the pairs' counts are always complete).
MAX_INDEX_BYTES = 1024 * 1024 * 1024
MAX_INDEX_ROWS = 2_000_000
MAX_REPORT_SITES = 200_000
# The pairs of capabilities a bind relates. A block holds up to MAX_EDGES relations; each becomes a
# record and an evidence record of the knowledge a job compiles (about 470 bytes, at most 620, of
# its 16 MiB), so a bind stops where that knowledge still has room for the contracts.
MAX_BOUND_RELATIONS = 15_000
MAX_COUNT = 10 ** 9
# The tool an index must have been built with: the one pin, which the module that installs and runs
# the tool holds. A block records the pin it was bound under and is not compared with this one
# (normalize_understanding): a frozen plan stays readable when the pin moves.
PROVIDER = "codegraph"
TOOL = {"version": codegraph_tool.VERSION, "extraction_version": codegraph_tool.EXTRACTION_VERSION}
# The most bytes of a file that the pinned tool reads. A file with more is listed in an index with
# the hash of a stamp that names its size, a file with exactly this many still with the hash of its
# text (_hashed_by_the_tool). The number is the pinned version's and moves only with the pin.
TOOL_MAX_SOURCE_BYTES = 1024 * 1024
# The kinds of reference a relation counts, in the order they are written.
REFERENCE_KINDS = ("imports", "calls", "instantiates", "references", "extends", "decorates")
# How the index resolved an edge that counts as a fact; every other way, and every way this
# version does not know, is a hint: it names a pair in the binding report and nothing more.
FACT_RESOLUTIONS = frozenset({"import", "file-path"})
# How an include between two files of C or C++ is said to be resolved where the index calls it a
# fact and the language's own rule does not name the file the index names (include_rule): a hint.
INCLUDE_NAME = "include-name"
# The headers of the C and C++ standard libraries, by the standards' own lists: ISO/IEC 9899:2024
# (C23), 7.1.2 "Standard headers" (31 names), and ISO/IEC 14882:2024 (C++23), [headers]: the C++
# library headers (86), the C++ headers for C library facilities (21), and the five of those that
# the 2020 edition removed and older sources still include (ccomplex, ciso646, cstdalign, cstdbool,
# ctgmath). An include of one of these names is the compiler's own file, whatever file of that name
# a project holds somewhere, unless a quoted include finds it beside the including file.
STANDARD_HEADERS = frozenset("""
assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h math.h setjmp.h
signal.h stdalign.h stdarg.h stdatomic.h stdbit.h stdbool.h stdckdint.h stddef.h stdint.h stdio.h stdlib.h
stdnoreturn.h string.h tgmath.h threads.h time.h uchar.h wchar.h wctype.h
algorithm any array atomic barrier bit bitset charconv chrono codecvt compare complex concepts
condition_variable coroutine deque exception execution expected filesystem flat_map flat_set format
forward_list fstream functional future generator initializer_list iomanip ios iosfwd iostream istream
iterator latch limits list locale map mdspan memory memory_resource mutex new numbers numeric optional
ostream print queue random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location
span spanstream sstream stack stacktrace stdexcept stdfloat stop_token streambuf string string_view
strstream syncstream system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set
utility valarray variant vector version
cassert cctype cerrno cfenv cfloat cinttypes climits clocale cmath csetjmp csignal cstdarg cstddef cstdint
cstdio cstdlib cstring ctime cuchar cwchar cwctype
ccomplex ciso646 cstdalign cstdbool ctgmath
""".split())
_HEX = re.compile(r"[0-9a-f]{64}")
_HEAD = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,49}")
_KIND = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,49}")
# A Python import statement as the index records its text: ``from M import names`` and ``import M``.
_FROM = re.compile(r"\s*from\s+(\S+)\s+import\s+(.*)", re.S)
_IMPORT = re.compile(r"\s*import\s")
# An include of C or C++ as the index records its text, with a quoted or a bracketed name.
_INCLUDE = re.compile(r"""\s*#\s*include\s*(?:"([^"\n]+)"|<([^>\n]+)>)""")
_DOCUMENT_SUFFIXES = {".md", ".rst", ".txt"}


# A name of the index is shown on a page and told to an author as text. One with a control, format or
# line-separator character (a line break, a bidirectional override among them) could make a line read
# as something else.
_UNPRINTABLE = {"Cc", "Cf", "Zl", "Zp"}


def printable(value, limit, word=False):
    """``value`` as a name that may be shown or told as text, or None: text that says something, of
    at most ``limit`` characters, without a character that could make a line read as something
    else (_UNPRINTABLE). The one rule for every reader of a name that came from an index: a page
    that lists a reference (structure_details) and a job that tells an author one
    (job_structure). A bind writes a symbol's qualified name there, cut to 500 characters; a
    reader takes the file as data, and what holds a line break or is longer than a name is no
    name to it, so it is passed over whole and never cut: the beginning of a text is a text too.

    ``word``: also without any white space, for what an author is told word for word. A
    qualified name of Python has none; a sentence on one line has, and would pass as a name
    otherwise. (A name of another language that has a space, an operator's for one, is then
    passed over too: the reference is told without it.) The owner's own page shows such a name."""
    if (not isinstance(value, str) or not value or len(value) > limit
            or any(unicodedata.category(char) in _UNPRINTABLE or (word and char.isspace()) for char in value)):
        return None
    return value


class SourceRefusal(ValueError):
    """Why the files of a checkout cannot be bound: a ValueError for whoever checks a bound
    manifest (validate_understanding_source), and with ``code`` the reason of an unbound result
    for whoever binds one (bind_understanding)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class _IndexRefusal(Exception):
    """Why an index cannot be bound: the reason code of the unbound result and its detail."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code, self.detail = code, detail


def _object(value, allowed, label):
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError(f"Invalid {label} fields")
    return value


def _text(value, label, limit=MAX_TEXT, *, empty=False):
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        raise ValueError(f"Invalid {label} text")
    if any(ord(c) < 32 and c not in "\n\t" for c in value):
        raise ValueError(f"Invalid control character in {label}")
    return value


def _list(value, label, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"{label} must be a list with at most {limit} entries")
    return value


def _path(value):
    value = _text(value, "repository-relative path", 1000)
    p = PurePosixPath(value)
    if ("\\" in value or ":" in value or any(ord(c) < 32 for c in value)
            or p.is_absolute() or ".." in p.parts or value != p.as_posix()
            or value == "." or any(is_skipped_dir(part) for part in p.parts)):
        raise ValueError("Unsafe or noncanonical repository-relative path: " + value)
    return value


def _regular(root, value):
    name = _path(value)
    current = root
    for part in PurePosixPath(name).parts:
        current /= part
        if current.is_symlink():
            raise SourceRefusal("source_symlink", "Understanding inputs cannot follow symbolic links: " + name)
    if not current.exists() or not current.resolve().is_relative_to(root):
        raise ValueError("Understanding path does not exist inside repository: " + name)
    if not current.is_file():
        raise ValueError("Understanding path must be a regular file: " + name)
    return name


def _documentation_link(root, name, snapshot):
    """Validate a documentation leaf link without widening the paths a binding accepts.

    The caller separately verifies that Git tracks this as a 120000 blob. Every
    directory on both sides must be real; even an internal second symlink is
    rejected. Relative ``..`` is allowed only while staying inside the root.

    The link is a document by its own name (_DOCUMENT_SUFFIXES). What it leads to is an ordinary
    file of the snapshot that is neither source, a test nor a dependency file (its kind is
    ``other``), with a document's suffix or with none: a notice has none (docs/license.md ->
    ../LICENSE, the link rewrite.protected_files keeps as a link in every candidate).
    """
    name = _path(name)
    entry = snapshot["files"].get(name, {})
    leaf = root / name

    def reject():
        raise SourceRefusal("source_symlink", "Understanding inputs cannot follow symbolic links: " + name)

    if (entry.get("kind") != "other" or leaf.suffix.lower() not in _DOCUMENT_SUFFIXES
            or not isinstance(entry.get("symlink_target"), str) or not leaf.is_symlink()):
        reject()
    current = root
    for part in PurePosixPath(name).parts[:-1]:
        current /= part
        if current.is_symlink():
            reject()
    try:
        link_text = os.readlink(leaf)
        if link_text != entry["symlink_target"]:
            reject()
        target = Path(link_text)
        if target.is_absolute():
            if not target.is_relative_to(root):
                reject()
            current, parts = root, target.relative_to(root).parts
        else:
            current, parts = leaf.parent, target.parts
        for part in parts:
            if is_skipped_dir(part):
                reject()
            current = current.parent if part == ".." else current / part
            if not current.is_relative_to(root) or current.is_symlink():
                reject()
        resolved = leaf.resolve(strict=True)
        if resolved != current or not resolved.is_relative_to(root):
            reject()
        target_name = _regular(root, resolved.relative_to(root).as_posix())
        target_entry = snapshot["files"].get(target_name, {})
        if (resolved.suffix.lower() not in _DOCUMENT_SUFFIXES | {""} or target_entry.get("kind") != "other"
                or "symlink_target" in target_entry):
            reject()
    except (OSError, RuntimeError):
        reject()
    return os.fsencode(link_text)


def _directory_link(root, name, snapshot):
    """Validate a link to a directory without production source, as the snapshot holds it (an entry
    that says ``directory``: repository.collect_snapshot), and return its link text.

    The caller separately verifies that Git tracks this as a 120000 blob. What is bound is the
    link text alone: the files it leads to are bound where they are. The snapshot's own rule is
    held to the tree as it is now. Every directory on both sides is real, a second link on the
    way is rejected, and so are an absolute text and a skipped directory. The link leads to a
    directory inside the root that does not hold the link itself, and of the snapshot's files at
    least one lies there and none may be production source (repository.may_be_production), where
    it lies or by the path the link gives it: a link into production would give the same source a
    second path, which no binding holds.
    """
    name = _path(name)
    entry = snapshot["files"].get(name, {})
    leaf = root / name

    def reject():
        raise SourceRefusal("source_symlink", "Understanding inputs cannot follow symbolic links: " + name)

    if (entry.get("kind") != "other" or entry.get("directory") is not True or entry.get("size") != 0
            or not isinstance(entry.get("symlink_target"), str) or not leaf.is_symlink()):
        reject()
    current = root
    for part in PurePosixPath(name).parts[:-1]:
        current /= part
        if current.is_symlink():
            reject()
    try:
        link_text = os.readlink(leaf)
        target = Path(link_text)
        if link_text != entry["symlink_target"] or target.is_absolute():
            reject()
        current = leaf.parent
        for part in target.parts:
            if is_skipped_dir(part):
                reject()
            current = current.parent if part == ".." else current / part
            if not current.is_relative_to(root) or current.is_symlink():
                reject()
        resolved = leaf.resolve(strict=True)
        if resolved != current or resolved == root or not resolved.is_dir():
            reject()
    except (OSError, RuntimeError):
        reject()
    below = resolved.relative_to(root).as_posix() + "/"
    inside = [other for other in snapshot["files"] if other.startswith(below)]
    if not inside or (name + "/").startswith(below) or any(
            may_be_production(other) or may_be_production(name + "/" + other[len(below):]) for other in inside):
        reject()
    return os.fsencode(link_text)


def _tracked_link(root, name, snapshot):
    """The link text of a tracked link among the files that are no tests, where a binding accepts
    it: a link to a directory without production source (_directory_link), or a document that
    leads to a document (_documentation_link)."""
    if snapshot["files"].get(name, {}).get("directory") is True:
        return _directory_link(root, name, snapshot)
    return _documentation_link(root, name, snapshot)


def unread(snapshot):
    """The findings of ``snapshot`` that stop a binding: those that stop every reader
    (repository.stops_every_reader). Two findings about one file are none of them. A Python file
    that does not parse is bound like any other, by its bytes, which were read. A link that leads
    nowhere is refused by its name where it is among the files a binding holds (_clean_source).
    Whether a run uses such a file is asked where its selection is known
    (capabilities.selection_uses): the review, the plan, the baseline. A snapshot of an earlier
    version, which recorded no findings, stops a binding whenever it is incomplete."""
    return stops_every_reader(snapshot)


def review_refusal(snapshot, limit=3):
    """What a review of the checkout of ``snapshot`` is refused for whatever is selected, in the
    snapshot's own words (the first ``limit`` findings, joined), or "" where a review can start.

    These are the findings that stop every reader (unread: also a submodule that is checked out,
    whose files are another repository's), and a link that leads nowhere where
    every selection uses it: among the tests or the dependency files, or one that may be
    production source by its name, which only a manifest that gives it to a capability the
    selection leaves out sets aside (capabilities.selection_use). Where a binding is refused
    beside such a finding, whatever the reason of the refusal is called, there is nothing to go
    on from unbound: the answers of a build and of a bind then say so in their next step and
    name the findings in their detail."""
    found = blocking(snapshot, lambda finding: finding.get("code") == "broken_link" and (
        finding.get("kind") in {"test", "dependency"}
        or isinstance(finding.get("path"), str) and may_be_production(finding["path"])))
    return "; ".join(finding["message"] for finding in found[:limit])


def _bounded_json(value):
    def visit(item, depth):
        if depth > 20:
            raise ValueError("Understanding JSON nesting limit exceeded")
        if isinstance(item, dict):
            if any(not isinstance(k, str) or len(k) > 1000 for k in item):
                raise ValueError("Invalid understanding JSON key")
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            if len(item) > MAX_EDGES:
                raise ValueError("Understanding JSON list limit exceeded")
            for child in item:
                visit(child, depth + 1)
        elif isinstance(item, str):
            _text(item, "JSON string", 20000, empty=True)
        elif item is not None and type(item) not in {bool, int, float}:
            raise ValueError("Understanding data must be JSON")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Non-finite understanding number")
    visit(value, 0)
    if len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode()) > MAX_JSON_BYTES:
        raise ValueError("Understanding JSON byte limit exceeded")


def _binding(snapshot, links=()):
    from .capabilities import _test_file

    if unread(snapshot):
        raise SourceRefusal("source_incomplete", "Understanding requires a complete repository snapshot")
    files = {}
    root = Path(snapshot["root"])
    for name, entry in snapshot["files"].items():
        if _test_file(name, snapshot):
            continue
        if name in links:
            _tracked_link(root, name, snapshot)
        else:
            _regular(root, name)
        # The snapshot fingerprint already includes link text AND target bytes.
        files[name] = entry["sha256"]
    # A submodule that was not fetched is no file: it is bound by the commit it is pinned at, so a commit
    # that moves only that pin is another source. Bound are those among the files that are no tests, as
    # with files (_bound_path); the key is absent for a repository without one, whose binding is what it was.
    pins = {name: pin for name, pin in (snapshot.get("submodules") or {}).items() if _bound_path(name, snapshot)}
    return {"git_head": snapshot["git_head"], "files": dict(sorted(files.items())),
            "content_sha256": _digest(files), **({"submodules": dict(sorted(pins.items()))} if pins else {})}


def _bound_path(name, snapshot):
    """Whether a binding holds the entry ``name`` of the commit: one below no directory that is
    never inspected, and no test."""
    from .capabilities import _test_file

    return not (any(is_skipped_dir(part) for part in PurePosixPath(name).parts) or _test_file(name, snapshot))


def _clean_source(root, snapshot):
    """Refuse a checkout whose files that are no tests are not exactly what its commit holds, and
    return the tracked links among them that a binding accepts (_tracked_link). Each refusal is a
    SourceRefusal with the reason a binding answers with: the snapshot is incomplete (unread),
    there is no commit, Git cannot be read, a submodule that is checked out, a file the commit does
    not hold, a file that differs from the commit (changed, staged, removed, or rewritten by a Git
    filter or line-ending rule), a symbolic link. A submodule that was not fetched is accepted
    where the index pins it at the commit HEAD pins it at: none of its files is read."""
    committed = isinstance(snapshot["git_head"], str) and _HEAD.fullmatch(snapshot["git_head"])
    incomplete = bool(unread(snapshot))
    if incomplete and not committed:
        raise SourceRefusal("source_incomplete", "Understanding requires a complete repository snapshot")
    if not committed:
        raise SourceRefusal("source_not_committed", "Understanding requires a Git repository with a committed HEAD")

    def git(*args):
        try:
            result = run_git(Path(root), *args, timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            result = None  # Git did not answer in time, or could not be started
        if result is None or result.returncode:
            raise SourceRefusal("source_unreadable", "Cannot verify understanding source Git objects")
        return result.stdout

    # Compare raw blobs instead of `git status`/diff: Git's working-tree
    # conversion can invoke repository-configured clean filters. Raw tree/index
    # reads and Python hashing do not run filters, hooks, source or subprocesses
    # declared by the analyzed project. Filter/EOL-normalized differences are
    # conservatively rejected rather than executing a conversion to excuse them.
    prefix = os.fsdecode(git("rev-parse", "--show-prefix")).rstrip("\n")
    head_files = {}
    args = ["ls-tree", "-rz", "--full-tree", "HEAD"]
    if prefix:
        args += ["--", ":(top,literal)" + prefix.rstrip("/")]
    for record in git(*args).split(b"\0"):
        if not record:
            continue
        info, raw_name = record.split(b"\t", 1)
        mode, kind, blob = info.decode("ascii").split()
        name = os.fsdecode(raw_name)
        if name.startswith(prefix):
            head_files[name[len(prefix):]] = (mode, kind, blob)

    def bound(name):
        return _bound_path(name, snapshot)

    # A submodule is one entry of the commit and a directory of the checkout. One that was not fetched is
    # the empty directory a worktree has for it, held by the commit it is pinned at. One that is checked out
    # makes the snapshot incomplete: said as what it is, before the snapshot's own refusal. Any other state
    # (the directory is gone, a file lies there, it cannot be listed) is the snapshot's to name.
    submodules = set()
    for name, (_, kind, _) in sorted(head_files.items()):
        if kind == "commit" and bound(name):
            state = submodule_state(Path(root) / name)
            if state == "populated":
                raise SourceRefusal("source_submodule", "Understanding source holds a Git submodule that is "
                                    "checked out, whose files are none of this repository's: " + name)
            if state == "empty":
                submodules.add(name)
    if incomplete:
        raise SourceRefusal("source_incomplete", "Understanding requires a complete repository snapshot")
    index_files = {}
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        info, raw_name = record.split(b"\t", 1)
        mode, blob, stage = info.decode("ascii").split()
        name = os.fsdecode(raw_name)
        index_files.setdefault(name, []).append((mode, blob, stage))
    # A link that leads nowhere is an entry of no snapshot and makes none incomplete for a binding (unread).
    # It is held here by its name like any file, so that one Git does not hold is refused as such.
    nowhere = {finding["path"] for finding in snapshot.get("findings") or [] if finding.get("code") == "broken_link"}
    candidates = set(head_files) | set(index_files) | set(snapshot["files"]) | nowhere
    links = set()
    for name in sorted(candidates):
        if not bound(name):
            continue
        original = head_files.get(name)
        staged = index_files.get(name)
        if original is None:
            raise SourceRefusal("source_untracked", "Understanding source has uncommitted changes: " + name)
        if name in submodules:  # nothing to read: the commit the index pins it at is the one HEAD pins it at
            if staged != [(original[0], original[2], "0")]:
                raise SourceRefusal("source_modified", "Understanding source has uncommitted changes: " + name)
            continue
        if (name not in snapshot["files"] and original[:2] == ("120000", "blob")
                and staged == [(original[0], original[2], "0")] and (root / name).is_symlink()):
            # A committed link that the snapshot holds no entry for: one that leads nowhere, which no
            # snapshot is incomplete for by itself (unread). Nothing changed; it is a link no binding takes.
            raise SourceRefusal("source_symlink", "Understanding inputs cannot follow symbolic links: " + name)
        if (name not in snapshot["files"] or original[1] != "blob"
                or staged != [(original[0], original[2], "0")]):
            raise SourceRefusal("source_modified", "Understanding source has uncommitted changes: " + name)
        algorithm = hashlib.sha256 if len(original[2]) == 64 else hashlib.sha1
        if original[0] == "120000":
            data = _tracked_link(root, name, snapshot)
            links.add(name)
            blob_hash = algorithm(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        elif original[0] in {"100644", "100755"}:
            _regular(root, name)
            if os.name != "nt" and bool((root / name).stat().st_mode & 0o111) != (original[0] == "100755"):
                raise SourceRefusal("source_modified", "Understanding source has uncommitted file mode changes: " + name)
            blob_hash = _blob_name(root / name, algorithm)
        else:
            raise SourceRefusal("source_symlink", "Understanding inputs cannot follow symbolic links: " + name)
        if blob_hash != original[2]:
            raise SourceRefusal("source_modified", "Understanding source has uncommitted changes: " + name)
    return links


def _blob_name(path, algorithm):
    """The name Git gives the bytes of the file at ``path`` as a blob, read block by block and
    never held whole: a snapshot takes a file of any size that is neither source, a test nor a
    dependency file (repository.MAX_TOTAL_BYTES), and every such file is compared here. None
    where the file's length changed while it was read, which is the name of no blob."""
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        digest, read = algorithm(b"blob " + str(size).encode() + b"\0"), 0
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            read += len(block)
            digest.update(block)
    return digest.hexdigest() if read == size else None


def earlier_block(value):
    """The refusal of an understanding block that an earlier version wrote from a Graphify graph
    (``schema_version`` 1, or the provider "graphify"), or None for any other value. One message
    wherever such a record is read: in a manifest, a plan, a baseline, a job."""
    if not isinstance(value, dict) or isinstance(value.get("schema_version"), bool):
        return None
    if value.get("schema_version") != 1 and value.get("provider") != "graphify":
        return None
    return ("This was written by an earlier version of nanolize: the manifest's understanding block is an import "
            "of a Graphify graph. This version reads no Graphify record; its relationships come from the "
            "structure index it builds itself. Use the version that wrote it, or make the record again with this "
            "one: remove the understanding block and the knowledge bound to it from the manifest, bind the "
            "manifest again (bind_understanding) and plan it again.")


def _count(value, label, limit=MAX_COUNT):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError("Invalid understanding " + label)
    return value


def normalize_understanding(value, capability_ids):
    """Validate the block of a bound manifest without touching the repository or the index.

    Every key is required and no other is allowed. The block is data: what it says was read from
    the index once, when the manifest was bound, and a plan that carries it is recomputed from the
    block alone."""
    _bounded_json(value)
    earlier = earlier_block(value)
    if earlier:
        raise ValueError(earlier)
    fields = {"schema_version", "provider", "review_status", "behavior_verified", "graph_sha256", "tool",
              "source", "ownership_sha256", "nodes", "relations", "coverage", "diagnostics"}
    _object(value, fields, "understanding metadata")
    if set(value) != fields:
        raise ValueError("Understanding metadata is missing required fields")
    if (type(value["schema_version"]) is not int or value["schema_version"] != 2
            or value["provider"] != PROVIDER or value["review_status"] != "owner_reviewed"
            or value["behavior_verified"] is not False):
        raise ValueError("Invalid understanding provider, version, review or verification status")
    for key in ("graph_sha256", "ownership_sha256"):
        if not isinstance(value[key], str) or not _HEX.fullmatch(value[key]):
            raise ValueError("Invalid understanding graph or ownership digest")
    tool = _object(value["tool"], {"version", "extraction_version"}, "understanding tool")
    if set(tool) != {"version", "extraction_version"} or any(
            not isinstance(item, str) or not _VERSION.fullmatch(item) for item in tool.values()):
        raise ValueError("Invalid understanding tool version")
    source = _object(value["source"], {"git_head", "files", "content_sha256", "submodules"}, "source binding")
    if not isinstance(source.get("git_head"), str) or not _HEAD.fullmatch(source["git_head"]):
        raise ValueError("Invalid understanding Git binding")
    files = source.get("files")
    # Every file that is no test, documents and images among them: what a snapshot holds (MAX_ENTRIES).
    if not isinstance(files, dict) or not files or len(files) > MAX_ENTRIES:
        raise ValueError("Invalid bounded understanding file binding")
    if "submodules" in source:  # the commits of the submodules that are not fetched; absent where there is none
        pins = source["submodules"]
        if not isinstance(pins, dict) or not pins or len(pins) > MAX_FILES or any(
                not isinstance(pin, str) or not _HEAD.fullmatch(pin) for pin in pins.values()):
            raise ValueError("Invalid understanding submodule binding")
        for name in pins:
            _path(name)
    for name, digest in files.items():
        _path(name)
        if not isinstance(digest, str) or not _HEX.fullmatch(digest):
            raise ValueError("Invalid understanding file digest")
    if source.get("content_sha256") != _digest(files):
        raise ValueError("Understanding content digest does not match file binding")
    ids = set(capability_ids)
    node_ids = set()
    node_fields = {"capability_id", "kind", "files", "indexed_files", "symbols"}
    for node in _list(value["nodes"], "understanding nodes", 500):
        _object(node, node_fields, "understanding node")
        key = node.get("capability_id")
        if set(node) != node_fields:
            raise ValueError("Understanding node is missing required fields")
        if not isinstance(key, str) or not _ID.fullmatch(key) or key not in ids or key in node_ids:
            raise ValueError("Unknown or duplicate understanding capability")
        node_ids.add(key)
        if node["kind"] != "capability":
            raise ValueError("Invalid understanding node kind")
        if _count(node["indexed_files"], "node counts", MAX_FILES) > _count(node["files"], "node counts", MAX_FILES):
            raise ValueError("Invalid understanding node counts")
        _count(node["symbols"], "node counts")
    if node_ids != ids:
        raise ValueError("Understanding nodes must cover every capability")
    seen = set()
    relation_fields = {"source", "target", "kind", "evidence", "counts", "from_init", "modules"}
    for edge in _list(value["relations"], "understanding relations", MAX_EDGES):
        _object(edge, relation_fields, "understanding relation")
        if set(edge) != relation_fields:
            raise ValueError("Understanding relation is missing required fields")
        if (not isinstance(edge["source"], str) or not isinstance(edge["target"], str)
                or edge["source"] not in ids or edge["target"] not in ids
                or edge["source"] == edge["target"]):
            raise ValueError("Invalid understanding relation endpoints")
        # A relation is a count of references the index resolved through an import. Nothing in a
        # block is a dependency, a hierarchy or a test relationship: those are the manifest's own.
        if edge["kind"] != "related" or edge["evidence"] != "extracted":
            raise ValueError("Invalid understanding relation kind or evidence")
        counts = edge["counts"]
        if not isinstance(counts, dict) or not counts or set(counts) - set(REFERENCE_KINDS):
            raise ValueError("Invalid understanding relation counts")
        total = sum(_count(number, "relation counts") for number in counts.values())
        if min(counts.values()) < 1:
            raise ValueError("Understanding relation counts name only the kinds that occur")
        if _count(edge["from_init"], "relation counts") > total or \
                _count(edge["modules"], "relation counts") > counts.get("imports", 0):
            raise ValueError("Invalid understanding relation counts")
        identity = (edge["source"], edge["target"])
        if identity in seen:
            raise ValueError("Duplicate understanding relation")
        seen.add(identity)
    names = {"source_files", "mapped_source_files", "unmapped_source_files", "unindexed_source_files"}
    coverage = _object(value["coverage"], names, "coverage")
    if (set(coverage) != names or any(type(n) is not int or not 0 <= n <= MAX_FILES for n in coverage.values())
            or coverage["source_files"] != coverage["mapped_source_files"] + coverage["unmapped_source_files"]
            or coverage["unindexed_source_files"] > coverage["source_files"]):
        raise ValueError("Invalid understanding coverage counts")
    for diagnostic in _list(value["diagnostics"], "diagnostics", 100):
        _object(diagnostic, {"code", "message"}, "diagnostic")
        _text(diagnostic.get("code"), "diagnostic code", 100)
        _text(diagnostic.get("message"), "diagnostic message")
    return json.loads(json.dumps(value, allow_nan=False))


def ownership_digest(files):
    """The digest of ``files`` (each capability's id with the source files it owns, as the
    manifest's normalization gives them): what a block's relations were computed for. A manifest
    whose ownership has another digest than its block has to be bound again."""
    return _digest({key: sorted(names) for key, names in files.items()})


def held_source(root, snapshot):
    """The source binding of the tree at ``root`` as a bound manifest is held to it once it is
    bound: when it is planned, and when a job's test design moves its commit. A SourceRefusal for
    a tree in which the files a block describes are not exactly what the commit holds.

    On a checkout this is the bind's own check (_clean_source): every file that is no test,
    whether Git holds it or not. A file that appeared there since the bind is the owner's to
    commit, remove or have ignored, and is named.

    In a tree that nanolize made from a commit, for a job or for the tests it designs
    (repository.made_by_nanolize), a file that Git does not hold is compared only where it is
    production source. Any other such file is what the job's own steps left there: a data file
    a check wrote where it ran, a binary lent from a build, a link, the record of a package a
    preparation installed. A block says nothing of it, so it is left out, with what it did to
    the snapshot (a link that leads nowhere makes a snapshot incomplete: the tree is then read
    again without those files; what still makes it incomplete then refuses it, as a directory
    Git cannot list does, or a left-out file below a directory that a tracked link among the
    tests leads to). The job compares its trees with what was reviewed where that
    matters (the inventory and the measurement after a preparation, every tracked and unignored
    file around a recipe and a baseline), for a manifest with a block as for one without, and a
    manifest without a block was never stopped by such a file where a test design had run.
    Every file Git holds is still compared there as a bind compares it (changed, staged, removed,
    of another mode, added by a commit), and a production source file Git does not hold is
    refused there too: the block's relations and counts are of the production source, and no
    block covers that file."""
    from .capabilities import _source_inventory
    from .repository import SOURCE_SUFFIXES, made_by_nanolize

    root = Path(root)
    if made_by_nanolize(root):
        try:
            listed = run_git(root, "ls-files", "-z", "--others", "--exclude-standard", timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            listed = None
        # Where Git does not answer, nothing is left out and the check below says what is wrong with the tree.
        if listed is not None and not listed.returncode:
            production = _source_inventory(snapshot)
            # A file the snapshot could not read (a link that leads out, a file this account may not read) is
            # in no inventory: one that is source by its name stays, and the tree stays incomplete for it.
            left = {name for name in (os.fsdecode(raw) for raw in listed.stdout.split(b"\0") if raw)
                    if name not in production and (name in snapshot["files"] or classify(name) == "test"
                                                   or PurePosixPath(name).suffix.lower() not in SOURCE_SUFFIXES)}
            if left and unread(snapshot):
                snapshot = collect_snapshot(root, exclude_paths=left)
            elif left:
                # Without those files, and without what the snapshot found about them (a link that leads nowhere).
                found = [finding for finding in snapshot.get("findings") or [] if finding.get("path") not in left]
                snapshot = {**snapshot, "files": {name: entry for name, entry in snapshot["files"].items()
                                                  if name not in left},
                            "findings": found, "complete": not any(finding.get("blocking") for finding in found)}
    try:
        return _binding(snapshot, _clean_source(root, snapshot))
    except SourceRefusal as refusal:
        if refusal.code != "source_incomplete" or not snapshot["warnings"]:
            raise
        # How many warnings the reading of the tree gave, and not their words. A bind's answer says the
        # words to its host. This refusal is raised in a job, where it becomes the text of a failed
        # operation, which the job's controller reads: a warning can be Git's own words or name a directory
        # of this machine (repository.collect_snapshot).
        count = len(snapshot["warnings"])
        raise SourceRefusal(refusal.code, str(refusal) + " (%d warning%s from reading the tree; a bind's answer "
                            "for that tree says %s in words)"
                            % (count, "" if count == 1 else "s", "it" if count == 1 else "them")) from None


def validate_understanding_source(path, value, snapshot=None):
    """Reject a bound manifest whose repository has moved on; never call this on an edited
    verification candidate.

    ``value`` is understanding metadata the manifest normalization already validated. The tree
    is held to it as held_source says: a checkout by every file that is no test, a tree that
    nanolize made for a job by the files Git holds and by the production source.
    """
    source = value.get("source") if isinstance(value, dict) else None
    snapshot = collect_snapshot(path) if snapshot is None else snapshot
    root = Path(path).expanduser().resolve(strict=True)
    if root != Path(snapshot["root"]):
        raise ValueError("Understanding snapshot belongs to a different repository path")
    current = held_source(root, snapshot)
    # What the block describes is every file that is no test, bound by its bytes. The commit may have
    # moved on by test files alone and the block is as current as it was: the conversion writes the
    # recovered tests and has them committed, and the test design commits the tests it writes (it
    # moves the recorded commit for them, leaf_test_design._with_tests).
    bound = ("files", "content_sha256", "submodules")  # the last is absent where there is no submodule
    if not isinstance(source, dict) or any(current.get(key) != source.get(key) for key in bound):
        raise ValueError("Understanding source binding is stale: a file that is no test changed since the "
                         "manifest was bound, or the commit a submodule is kept at; build the structure index "
                         "again and bind the manifest again")
    return {"status": "current", "git_head": snapshot["git_head"],
            "content_sha256": source["content_sha256"], "behavior_verified": False}


# What an unbound result tells the host to do, by reason. A run goes on unbound from every one of them but
# four. Beside an untracked file no job starts either (it stops when its workspace is made), so that reason's
# step is what to do about the file. Of a checkout whose snapshot is incomplete no review starts, so that
# reason's step is to have what the detail names cleared. A submodule that is checked out among the files
# that are no tests is such a checkout by another name (its files are another repository's), and no review
# starts without a commit. A bind answers with the step of an incomplete snapshot for any other reason too where a review of
# the checkout is refused whatever is selected (review_refusal: a link that leads nowhere).
_UNBOUND = "Go on with the manifest as it is: plan it unbound, and say that no structure index is bound to it."
_REBUILD = "Build the structure index again (build_code_index) and bind again. If it cannot be built: "
NEXT_STEPS = {
    "source_incomplete": "nanolize could not take every file of the repository as it is (a tracked file that is "
                         "missing, a link that leaves the repository, leads into production source or leads "
                         "nowhere, a submodule that is checked out, more files or bytes than a snapshot "
                         "holds); the detail says which. A review of this checkout is refused for the same "
                         "reason, so there is no going on unbound: tell the user what the detail names, and bind "
                         "again once it is cleared.",
    "source_not_committed": "A structure index is bound to committed files, and a review is refused for a folder "
                            "that is no Git repository with a commit as well, so there is no going on unbound: "
                            "tell the user that the folder's files have to be committed, and bind again.",
    "source_unreadable": "Git could not list the commit or the staged files of the repository. Repair that and "
                         "bind again, or: " + _UNBOUND,
    "source_submodule": "nanolize does not read the files of a Git submodule. One that is not fetched (an empty "
                        "directory) is taken as it is; the one the detail names is checked out in this folder, and "
                        "a review of the folder is refused for it as well, so there is no going on unbound: tell "
                        "the user what the detail names. It is cleared by working on the input worktree of "
                        "open_input_branch, which holds every submodule empty, or by `git submodule deinit -f "
                        "<path>` in this folder; then bind again.",
    "source_untracked": "Commit the file, remove it or have Git ignore it, then bind again. A job does not start "
                        "with such a file in the checkout either: it stops when its workspace is made.",
    "source_modified": "Commit or discard the change, then bind again. A file that Git rewrites when it checks it "
                       "out (a filter, large-file storage, a line-ending rule) never equals its committed bytes; "
                       "such a repository runs unbound. " + _UNBOUND,
    "source_symlink": "A tracked symbolic link among the files that are no tests can be bound only where it is a "
                      "document that leads to a document of the repository, or leads to a directory of the "
                      "repository that holds no production source. " + _UNBOUND,
    "source_unsupported": "A file of the repository has a name or a place a binding does not accept. " + _UNBOUND,
    "source_empty": "The repository has no production source file to bind. " + _UNBOUND,
    "no_checks": "A bound manifest is executed only with explicit checks, and this manifest has none; it runs "
                 "unbound, as it would have before. " + _UNBOUND,
    "index_missing": _REBUILD + _UNBOUND,
    "index_unreadable": "The file is no structure index this version can read. " + _REBUILD + _UNBOUND,
    "index_version_mismatch": "The index was not built by the pinned version of the tool. " + _REBUILD + _UNBOUND,
    "index_not_current": "The index was built from other file contents than the repository has now. " + _REBUILD
                         + _UNBOUND,
    "index_empty": "The index holds none of the repository's production source files: the tool reads none of "
                   "their languages, or the index is another tree's (only then does building it again help). "
                   + _UNBOUND,
    "index_too_large": "The index, or the relationships it gives between the capabilities, exceed what a manifest "
                       "and the knowledge of its job hold. " + _UNBOUND,
}


_REBUILT_KNOWLEDGE = ("The manifest's knowledge was built for another understanding block and may hold that block's "
                      "relationships. Remove the knowledge field from the manifest, bind the manifest, and build "
                      "the knowledge again (build_agent_knowledge).")


def _unbound(code, detail):
    return {"status": "unbound", "reason": code, "next_step": NEXT_STEPS[code], "detail": str(detail)[:MAX_TEXT]}


def _refused_by_sqlite(error, done):
    """Why SQLite did not open or read an index (``done``: "opened" or "read"), as the detail of a
    refusal: fixed words, the release of this Python's SQLite and the error's class. The error's
    own words are not passed on: they can hold a name out of the file (the index, table or column
    SQLite stopped at), and the file is data. The class alone made a file that one release of
    SQLite refuses and the next one reads look like a damaged file, so the release is named. One
    cause is told apart, by the words SQLite has for it: the reader tells SQLite not to trust
    the file's schema, and SQLite then refuses the whole file where that schema uses a function,
    or a table of a kind, that this release does not count as harmless (codegraph_tool.JSON_CALL
    is the case that was met)."""
    if "unsafe use of" in str(error):
        return ("The structure index cannot be %s: its schema uses a function or a kind of table that SQLite %s of "
                "this Python does not count as harmless, and the schema of an index file is not trusted (%s)."
                % (done, sqlite3.sqlite_version, type(error).__name__))
    return "The structure index cannot be %s by SQLite %s of this Python (%s)." % (
        done, sqlite3.sqlite_version, type(error).__name__)


def _read_index(index_path, whole=True):
    """The rows of an index that a bind uses, read with fixed queries from a file that is opened
    for reading alone (codegraph_tool.open_index, which refuses an index with a pending write-ahead
    log or journal): ``metadata``, ``files`` (path: content hash), ``indexed`` (the paths that have
    a node), ``nodes`` and ``edges``. Without ``whole`` the last two are not read, only counted:
    what says whether the index can be bound (_current_index) is in the others. Raises
    _IndexRefusal for a file that is no index this version reads; every detail it gives is a
    sentence of its own, with nothing that was read from the file in it (a build passes one on:
    codegraph_tool._read_as_bound, which reads without ``whole``)."""
    path = Path(index_path).expanduser()
    if path.is_symlink() or not path.is_file():
        raise _IndexRefusal("index_missing", "There is no structure index file at the given place.")
    if path.stat().st_size > MAX_INDEX_BYTES:
        raise _IndexRefusal("index_too_large", "The structure index file is larger than a bind reads.")
    tables = {
        "project_metadata": "SELECT key, value FROM project_metadata",
        "files": "SELECT path, content_hash FROM files",
        "nodes": "SELECT id, kind, qualified_name, file_path, start_line, end_line, signature, language FROM nodes",
        "edges": "SELECT source, target, kind, metadata, line, col FROM edges WHERE kind != 'contains'",
    }
    counted = {"nodes": "SELECT COUNT(*) FROM nodes", "edges": "SELECT COUNT(*) FROM edges WHERE kind != 'contains'"}
    rows = {}
    try:
        connection = codegraph_tool.open_index(path)
    except codegraph_tool.PendingChanges as error:
        raise _IndexRefusal("index_unreadable", str(error)) from None
    except sqlite3.Error as error:
        raise _IndexRefusal("index_unreadable", _refused_by_sqlite(error, "opened")) from None
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        present = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if set(tables) - present:
            raise _IndexRefusal("index_unreadable", "The structure index has no table "
                                + ", ".join(sorted(set(tables) - present)) + ".")
        for table, query in tables.items():
            if table in counted and not whole:
                number = connection.execute(counted[table]).fetchone()[0]
            else:
                rows[table] = connection.execute(query).fetchmany(MAX_INDEX_ROWS + 1)
                number = len(rows[table])
            if number > MAX_INDEX_ROWS:
                raise _IndexRefusal("index_too_large", f"The structure index has more than {MAX_INDEX_ROWS} rows "
                                    f"in its table {table}.")
        if not whole:
            rows["indexed"] = connection.execute("SELECT DISTINCT file_path FROM nodes").fetchall()
    except (sqlite3.Error, OverflowError, UnicodeError) as error:
        raise _IndexRefusal("index_unreadable", _refused_by_sqlite(error, "read")) from None
    finally:
        connection.close()

    def text(value, limit):
        return isinstance(value, str) and len(value) <= limit

    def line(value):
        return value is None or type(value) is int

    metadata = {key: value for key, value in rows["project_metadata"] if text(key, 200) and text(value, 1 << 20)}
    if (any(not text(name, 4000) or not text(digest, 200) for name, digest in rows["files"])
            or any(not text(name, 4000) for (name,) in rows.get("indexed", ()))
            or any(not text(key, 1000) or not text(kind, 100) or not text(qualified, 20000) or not text(name, 4000)
                   or not line(start) or not line(end) or not (signature is None or text(signature, 1 << 20))
                   or not (language is None or text(language, 100))
                   for key, kind, qualified, name, start, end, signature, language in rows.get("nodes", ()))
            or any(not text(a, 1000) or not text(b, 1000) or not text(kind, 100)
                   or not (data is None or text(data, 1 << 20)) or not line(row) or not line(column)
                   for a, b, kind, data, row, column in rows.get("edges", ()))):
        raise _IndexRefusal("index_unreadable", "The structure index holds a row of another shape than this version reads.")
    indexed = {row[3] for row in rows["nodes"]} if whole else {name for (name,) in rows["indexed"]}
    return {"metadata": metadata, "files": dict(rows["files"]), "indexed": indexed,
            "nodes": rows.get("nodes"), "edges": rows.get("edges")}


def _hashed_by_the_tool(root, name, entry, content):
    """Whether ``content``, the hash an index holds for the file ``name``, is what the pinned tool
    writes for the bytes of the snapshot's ``entry`` where it is not their sha256. The tool hashes
    what it read of a file, which is not always the file's bytes:

    - a file of more than TOOL_MAX_SOURCE_BYTES is not read. Its hash is the hash of a stamp that
      names its size and nothing else, so the index says the same of every file of that size, and
      holds no node of it (a bind counts it among the files the index does not cover);
    - any other file is read as UTF-8 text and the text is hashed. For bytes that are UTF-8 that
      is their sha256. Bytes that are none (a Latin-1 name in a comment) are read with a
      replacement character in their place, and the hash is the hash of that text.

    The first is told from the size the snapshot has. For the second the bytes are needed, which
    no snapshot keeps: they are read here, once, from the tree the snapshot was taken of
    (``root``), and count only where they are the bytes the snapshot hashed. A file that cannot
    be read there as an ordinary file of the tree, or that has other bytes by now, is not shown
    to be the one the index was built from."""
    size = entry.get("size")
    if type(size) is not int or root is None:
        return False
    if size > TOOL_MAX_SOURCE_BYTES:
        return content == hashlib.sha256(b"codegraph:oversize:%d" % size).hexdigest()
    try:
        root = Path(root)
        with (root / _regular(root, name)).open("rb") as stream:
            data = stream.read(TOOL_MAX_SOURCE_BYTES + 1)
    except (OSError, ValueError):
        return False
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return content == hashlib.sha256(data.decode("utf-8", "replace").encode("utf-8")).hexdigest()
    return False  # UTF-8: the tool's hash of it is the sha256 the caller compared already


def _current_index(index, snapshot, inventory):
    """Refuse (_IndexRefusal) an index (_read_index) that the pinned tool did not build completely,
    or that was built from other contents than the files of ``snapshot`` that are no tests have
    now; ``inventory`` is the snapshot's production source. Contents decide, file by file: the
    commit the index was built at is recorded and never compared, since the repository's commit
    moves on by test files alone. A listed file has the contents the index was built from when
    the index's hash of it is the sha256 of its bytes, or what the pinned tool writes instead
    for such bytes (_hashed_by_the_tool: a file too large for the tool to read, bytes that are no
    UTF-8). What is compared is the file list of the index, so an index whose nodes belong to a
    source file it does not list is refused too, and so is one that holds no source file of the
    repository at all. This is the one rule of an index's freshness: a bind and the scope check
    both ask it (index_refusal)."""
    from .capabilities import _test_file

    metadata, listed = index["metadata"], index["files"]
    if (metadata.get("indexed_with_version"), metadata.get("indexed_with_extraction_version")) != (
            TOOL["version"], TOOL["extraction_version"]):
        raise _IndexRefusal("index_version_mismatch", "The index was built by version %s (extraction %s); this "
                            "version of nanolize reads %s (extraction %s)." % (
                                str(metadata.get("indexed_with_version"))[:50],
                                str(metadata.get("indexed_with_extraction_version"))[:50],
                                TOOL["version"], TOOL["extraction_version"]))
    if metadata.get("index_state") != "complete":
        raise _IndexRefusal("index_not_current", "The index was not built to its end.")
    try:
        dirty = json.loads(metadata["indexed_dirty_paths"])["paths"]
    except (KeyError, TypeError, ValueError, RecursionError):
        raise _IndexRefusal("index_unreadable", "The index does not say whether it was built from committed "
                            "files alone.") from None
    if dirty:
        raise _IndexRefusal("index_not_current", "The index was built from a tree with uncommitted files.")
    changed, removed = [], []
    for name, content in listed.items():
        entry = snapshot["files"].get(name)
        if entry is None:
            # A file of the index that the repository no longer has: one that was no test makes the
            # index another tree's. (Directories nanolize never inspects are in no snapshot.)
            parts = PurePosixPath(name).parts
            if (name == PurePosixPath(name).as_posix() and not PurePosixPath(name).is_absolute() and ".." not in parts
                    and not any(is_skipped_dir(part) for part in parts)
                    and classify(name) != "test" and not recovered_test(name)):
                removed.append(name)
        # A tracked symbolic link is bound by its link text too, which the index does not hash.
        elif ("symlink_target" not in entry and content != entry["sha256"] and not _test_file(name, snapshot)
              and not _hashed_by_the_tool(snapshot.get("root"), name, entry, content)):
            changed.append(name)
    if changed or removed:
        raise _IndexRefusal("index_not_current", "%d files that are no tests differ from the ones the index was "
                            "built from (%s)." % (len(changed) + len(removed), ", ".join(sorted(changed + removed)[:5])))
    indexed = {name for name in index["indexed"] if name in inventory}
    unlisted = sorted(indexed - set(listed))
    if unlisted:
        raise _IndexRefusal("index_unreadable", "The index holds nodes of %d source files it does not list (%s), "
                            "so their content cannot be compared." % (len(unlisted), ", ".join(unlisted[:5])))
    if inventory and not indexed:
        raise _IndexRefusal("index_empty", "No production source file of the repository has a node in the index.")


def index_refusal(index_path, snapshot):
    """Why the index at ``index_path`` cannot be used for the tree of ``snapshot``, as (reason,
    detail) with a reason of NEXT_STEPS, or None for one that can: readable, built to its end by
    the pinned version, from the contents the tree's files that are no tests have now. What a
    bind accepts of an index and nothing else; the checkout need not be one a bind accepts."""
    return index_cover(index_path, snapshot)[0]


def index_cover(index_path, snapshot):
    """index_refusal's answer, and how many of the tree's production source files the index has a
    node for: (refusal or None, number). Of two indexes that can both be used, the one that
    covers more is the one built from more of this tree."""
    from .capabilities import _source_inventory

    inventory = _source_inventory(snapshot)
    try:
        index = _read_index(index_path, whole=False)
        _current_index(index, snapshot, inventory)
    except _IndexRefusal as refusal:
        return (refusal.code, refusal.detail), 0
    return None, sum(1 for name in index["indexed"] if name in inventory)


def whole_module_import(text, language, reference, named):
    """Whether a fact ``imports`` edge that leads to a file imports that module whole, and whether
    by a star: (whole, star). The one rule; a bind counts ``modules`` by it and the scope check
    finds the whole-module imports of an ``__init__.py`` by it.

    ``text`` and ``language`` are the import statement the edge belongs to as the index records
    it (the signature of its import node; empty where the index has no statement for the line),
    ``reference`` the name the index resolved for the edge (``refName``, or None) and ``named``
    whether a fact ``imports`` edge of the same statement leads to a definition.

    An import of names has an edge to a file too, to the module the names come from, beside the
    edges to their definitions; where a definition is not in the index (a name the module only
    passes on from elsewhere) that edge is the only one. Python statements are therefore read
    from their text: ``from M import *`` is a star import, which brings the whole module in;
    ``import M`` is whole; and in ``from M import names`` the edge that the index resolved for
    ``M`` itself belongs to the names, any other one to a module the statement imports by its
    name (``from . import plugins``). Elsewhere (an include, a language whose statements are not
    read here, an edge without the resolved name) the import is whole when none of the
    statement's fact edges leads to a definition.

    What the rule cannot tell: a submodule that has the very name of the module it is imported
    from (``from plugins import plugins`` with ``plugins/plugins.py``). The index resolves that
    one name for the edge to the package and for the edge to the submodule, and neither the name
    nor the file's path says which of the two a file is (``app/config/config.py`` named in full
    is the module itself). Such an edge counts as one of the names."""
    if language == "python":
        match = _FROM.match(text)
        if match and re.match(r"\(?\s*\*", match.group(2)):
            return True, True
        if match and reference is not None:
            return reference != match.group(1), False
        if not match and _IMPORT.match(text):
            return True, False
    return not named, False


def include_rule(files):
    """What the language itself says of an index's include edges: a function ``(source, target,
    text)`` that tells whether a fact ``imports`` edge from the file ``source`` to the file
    ``target`` stays a fact, ``text`` being the include statement the edge belongs to as the index
    records it (the signature of its import node; empty where the index has none for the line).
    ``files`` are the paths of the index's files. The one rule; a bind and the scope check both
    ask it, edge by edge, and read an edge it refuses as a hint (INCLUDE_NAME).

    The index resolves an include by rules of its own: the file at that path from the including
    file's directory; then from a guessed list of include directories; then any file whose path
    ends with the text, the nearest of several; then the only file of that base name. It calls the
    first two an import and the others a file path, and it reads no build file and knows no
    standard header. So ``<string.h>`` led to a project's ``common/jinja/string.h``,
    ``<sycl/backend.hpp>`` to ``ggml-sycl/backend.hpp``, and ``"ggml-quants.h"``, which two
    directories hold, to the one of a back end the selection left out: kept code was said to use
    it, and a submission was refused for it.

    An edge between two files of C or C++ (languages: the suffixes and the headers of the table's
    ``cpp``) therefore stays a fact only where the language's own rule names the file the index
    names:

    - a quoted include whose path as written, read from the directory of the including file, is a
      file of the index: the language looks there first, whatever the include path is;
    - otherwise, for a name that is no header of the standard library (STANDARD_HEADERS), the path
      as written is the end, at a directory boundary, of the path of exactly one file of the index
      (without the ``../`` it starts with, which only say that the directory it is read from lies
      beside): that file is at the path from the top or from one directory, which is then on the
      include path if the include names a file of the project at all.

    Every other such edge is refused: a standard header's name, a path no file ends with, a
    statement that is no include with a quoted or a bracketed name, and a name that several
    directories hold. Which of those the build takes is its include path's to say, and no build
    file is read here; so a true include by such a name is a hint too, and what catches a
    candidate that lacks its header is the candidate's build. An edge with an end that is no file
    of C or C++ is none of this rule's and stays what the index called it."""
    cpp, named = languages.get(languages.CPP), include_target(files)

    def fact(source, target, text):
        return not (cpp.owns(source) and cpp.owns(target)) or named(source, text) == target
    return fact


def include_target(files):
    """The file of ``files`` that the language's own rule names for an include (include_rule says the
    rule): a function ``(source, text)`` that gives its path, or None where the rule names none,
    ``source`` being the including file and ``text`` the include statement (one line of a file will
    do). The rule itself, which include_rule asks edge by edge about an index's files and planning
    asks line by line about the inventory's (capabilities._cut): there is no second reading of an
    include."""
    named, paths = {}, set()
    for path in files:
        named.setdefault(path.rpartition("/")[2], []).append(path)
        paths.add(path)

    def target(source, text):
        match = _INCLUDE.match(text or "")
        if match is None:
            return None
        name = (match.group(1) or match.group(2)).strip().replace("\\", "/")
        base = name.rpartition("/")[2]
        held = named.get(base, ())
        beside = posixpath.normpath(posixpath.join(posixpath.dirname(source), name))
        # (asked of the set of all paths: a name that every directory holds is found beside its file at once)
        if match.group(1) is not None and beside in paths and beside.rpartition("/")[2] == base:
            return beside
        if name in STANDARD_HEADERS:
            return None
        name = posixpath.normpath(name)
        while name.startswith("../"):
            name = name[3:]
        found = [path for path in held if path == name or path.endswith("/" + name)]
        return found[0] if len(found) == 1 else None
    return target


def _prepared(path, manifest, index_path, state_root, snapshot, whole):
    """What a bind has before it builds a block, or why there will be none: (None, the parts) or
    (the unbound answer, None). The one place that decides whether a manifest can be bound:
    bind_understanding goes on from the parts and bindable answers from them. ``whole`` says
    whether the index's node and edge rows are read (a bind) or only counted (the question).
    Raises ValueError for a manifest that is no valid manifest of this repository, and for one
    whose knowledge belongs to another block than its own. A repository without production source
    is answered before its manifest is held to it (``source_empty``): no manifest that names a
    path is one of such a repository."""
    from .capabilities import _normalize_manifest, _source_inventory
    from .graph_contract import declared

    if (index_path is None) == (state_root is None):
        raise ValueError("Give the index file or the state directory that holds it, not both")
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    if snapshot is None:
        snapshot = collect_snapshot(path)
    elif Path(path).expanduser().resolve(strict=True) != Path(snapshot["root"]):
        raise ValueError("Understanding snapshot belongs to a different repository path")
    root = Path(snapshot["root"])
    inventory = _source_inventory(snapshot)
    # The manifest as it will be bound: without an earlier block, and without the knowledge that is
    # derived again (a manifest with an external contract) or bound to that block (any other).
    bound = copy.deepcopy({key: value for key, value in manifest.items() if key != "understanding"})
    contract = declared(bound.get("capabilities") if isinstance(bound.get("capabilities"), list) else [])
    earlier = None
    if contract:
        bound.pop("knowledge", None)
    elif isinstance(bound.get("knowledge"), dict):
        # An owner's library. One that was built without a block holds no relationship of a block and is
        # bound to the new one. One that is bound already may hold the relationships of its block: it is
        # kept only when that block is the manifest's own and the new block says the same.
        library, previous = bound["knowledge"].get("source_binding"), manifest.get("understanding")
        if library:
            if (not isinstance(library, dict) or not isinstance(previous, dict) or earlier_block(previous)
                    or previous.get("graph_sha256") != library.get("graph_sha256")):
                raise ValueError(_REBUILT_KNOWLEDGE)
            earlier = previous
        bound["knowledge"]["source_binding"] = {}
    if not inventory:
        # Said before the manifest is held to the inventory: one that names a path cannot be a manifest of a
        # repository without production source, and what is wrong there is the repository.
        return _unbound("source_empty", "The repository has no production source files."), None
    normalized, files, _ = _normalize_manifest(bound, root, inventory)
    try:
        source = _binding(snapshot, _clean_source(root, snapshot))
    except ValueError as refusal:
        code = getattr(refusal, "code", "source_unsupported")
        # The step is chosen by whether a review of this checkout can start, not by the name of the reason:
        # a link that leads nowhere has a reason of its own, whose step says to go on unbound, and where
        # every selection uses the link the review is then refused for it. An untracked file keeps its step,
        # which does not go on either and says what to do about the file.
        why = "" if code == "source_untracked" else review_refusal(snapshot)
        answer = _unbound(code, str(refusal) + (": " + why if why else ""))
        return ({**answer, "next_step": NEXT_STEPS["source_incomplete"]} if why else answer), None
    if not normalized["checks"]:
        return _unbound("no_checks", "The manifest has no checks."), None
    try:
        if state_root is not None:
            # The store is the tool's: the entry a build left for exactly these files, whole and by the
            # pinned version, or none. Its rows are held to the same rule as any other index's below.
            entry = codegraph_tool.stored_index(state_root, source)
            if entry is None:
                raise _IndexRefusal(*{
                    "nothing": ("index_missing", "The state directory holds no structure index."),
                    "version": ("index_version_mismatch", "The stored index of these files was built by another "
                                                          "version of the tool."),
                    "release": ("index_unreadable", "The stored index of these files is the entry of another "
                                                    "release of nanolize, in a form this release does not take. "
                                                    "A build replaces it."),
                    "source": ("index_not_current", "The stored index was built from other file contents (its "
                                                    "receipt names another source), or is not the whole entry a "
                                                    "build leaves."),
                }[codegraph_tool.stored_instead(state_root, source)])
            index_path = entry["db_path"]
        index = _read_index(index_path, whole)
        _current_index(index, snapshot, inventory)
    except _IndexRefusal as refusal:
        return _unbound(refusal.code, refusal.detail), None
    return None, {"snapshot": snapshot, "root": root, "inventory": inventory, "source": source, "manifest": bound,
                  "contract": contract, "earlier": earlier, "normalized": normalized, "files": files,
                  "index_path": index_path, "index": index}


def bindable(path, manifest, index_path=None, *, state_root=None, snapshot=None):
    """Whether ``manifest`` could be bound now to the index at ``index_path`` (or to the one in the
    store of ``state_root``), without building a block: ``{"status": "bindable", "index_path":
    ...}``, or the answer bind_understanding gives for a manifest it leaves unbound (``status``
    "unbound" with ``reason``, ``next_step`` and ``detail``; NEXT_STEPS has every reason). The
    answer is for the manifest without the block it may carry (that block is read only for the
    rule of the manifest's own knowledge). ``snapshot`` is a snapshot of ``path`` the caller
    already has.

    This is the bind's own decision, not a copy of it: bind_understanding makes it by the same
    function and goes on from there. What only the bind itself finds, since it needs the rows
    this question does not read or the block it does not make: node or edge rows this version
    cannot read (``index_unreadable``), more related pairs of capabilities than a manifest holds
    (``index_too_large``), and a manifest whose own knowledge was built for another block than
    the one the bind makes (it raises). Raises ValueError as the bind does, for a manifest that
    is no valid manifest of this repository; in a repository without production source the
    answer is ``source_empty`` whatever the manifest says, since none can be one of it."""
    refused, ready = _prepared(path, manifest, index_path, state_root, snapshot, whole=False)
    return refused if refused is not None else {"status": "bindable", "index_path": str(ready["index_path"])}


def _relations(nodes, edges, inventory, owners):
    """The references between capabilities that an index holds.

    ``nodes`` and ``edges`` are the index's rows, ``inventory`` the production source files and
    ``owners`` each file's capabilities. An edge from one file to another counts once for every
    pair of a capability that owns the first and a capability that owns the second, unless the
    first capability owns the second file too (it then refers to a file of its own); edges inside
    one file count for nobody. Returns (facts, hints, symbols, rows): for each ordered pair its
    fact edges and its hint edges as (order, site, source is an ``__init__``, whole-module
    import), the number of definitions in each indexed file, and the rows the block was read
    from, for the digest, with the fact edges of kinds this version does not read, counted by
    kind (``unread``). Nothing a hint edge says decides anything about a fact edge, and nothing
    of it reaches a block: a hint edge of a kind that is not read is counted nowhere. An include
    between two files of C or C++ that the index calls a fact is one only where the language's
    rule names the same file (include_rule), and a hint otherwise."""
    kinds, files, names = {}, {}, {}
    symbols, statements, node_rows = {}, {}, []
    for key, kind, qualified, name, start, end, signature, language in nodes:
        kinds[key], files[key], names[key] = kind, name, qualified
        if name not in inventory:
            continue
        symbols.setdefault(name, 0)
        if kind == "import":
            if start is not None:
                end = start if end is None else end
                statements.setdefault(name, []).append((end - start, start, signature or "", language or "", end))
        elif kind != "file":
            symbols[name] += 1
        node_rows.append([name, kind, qualified, start, end, *([signature, language] if kind == "import" else [])])
    for found in statements.values():
        found.sort()  # the narrowest statement first, whatever order the rows came in

    def statement(name, row):
        """The import statement of file ``name`` that line ``row`` belongs to as (key, text,
        language), else the line itself: of the statements that cover the line the one that starts
        on it, else the narrowest. (The index ends an include on the line after it, so the second
        of two includes in a row is covered by the first one too.)"""
        covering = [item for item in statements.get(name, ()) if row is not None and item[1] <= row <= item[4]]
        for _, start, signature, language, end in [item for item in covering if item[1] == row] or covering:
            return (name, start, end), signature, language
        return (name, row, None), "", ""

    def reading(data):
        """(how the index resolved an edge, the name it resolved) from the edge's metadata."""
        try:
            data = json.loads(data) if data else {}
        except (ValueError, RecursionError):
            data = {}
        data = data if isinstance(data, dict) else {}
        resolved, reference = data.get("resolvedBy"), data.get("refName")
        return (resolved if isinstance(resolved, str) else None, reference if isinstance(reference, str) else None)

    # The edges a block can be made of: between two different source files, of a kind this version reads.
    used, unread, named = [], {}, set()
    included = include_rule({name for key, name in files.items() if kinds[key] == "file"})
    for a, b, kind, data, row, column in edges:
        first, second = files.get(a), files.get(b)
        if first is None or second is None or first == second or first not in inventory or second not in inventory:
            continue
        resolved, reference = reading(data)
        fact = resolved in FACT_RESOLUTIONS
        # An include of C or C++ is a fact only where the language's rule names the file the index names.
        if fact and kind == "imports" and kinds[b] == "file" and not included(first, second, statement(first, row)[1]):
            resolved, fact = INCLUDE_NAME, False
        if kind not in REFERENCE_KINDS:
            # Left out, and counted for the block's diagnostic where it is a fact edge. A hint edge of such
            # a kind is counted nowhere: nothing a hint edge says reaches a block.
            if fact:
                kind = kind if _KIND.fullmatch(kind) else "other"  # a name of the index's, on its way into a manifest
                unread[kind] = unread.get(kind, 0) + 1
            continue
        used.append((first, second, kind, resolved, reference, row, column, b, fact))
        if fact and kind == "imports" and kinds[b] != "file":
            named.add(statement(first, row)[0])

    facts, hints, edge_rows = {}, {}, []
    for first, second, kind, resolved, reference, row, column, b, fact in used:
        site = {"path": first, "line": row, "kind": kind, "to": second}
        whole = False
        if kinds[b] != "file":
            site["name"] = names[b][:500]
        elif kind == "imports" and fact:
            key, text, language = statement(first, row)
            whole, star = whole_module_import(text, language, reference, key in named)
            if whole:
                site["module"] = True
                if star:
                    site["name"] = "*"
        if fact:
            edge_rows.append([first, kind, resolved, reference, row, column, second, kinds[b], names[b]])
        else:
            site["resolved_by"] = resolved if resolved is None or _KIND.fullmatch(resolved) else "other"
        order = (first, -1 if row is None else row, -1 if column is None else column, kind, second, names[b])
        for left in owners.get(first, ()):
            if left in owners.get(second, ()):
                continue  # a file of its own
            for right in owners.get(second, ()):
                (facts if fact else hints).setdefault((left, right), []).append(
                    (order, site, PurePosixPath(first).name == "__init__.py", whole))
    return facts, hints, symbols, {"nodes": sorted(node_rows, key=json.dumps), "edges": sorted(edge_rows, key=json.dumps),
                                   "unread": unread}


def _counts(found):
    counts = {}
    for _, site, _, _ in found:
        counts[site["kind"]] = counts.get(site["kind"], 0) + 1
    return {kind: counts[kind] for kind in REFERENCE_KINDS if kind in counts}


def bind_understanding(path, manifest, index_path=None, *, state_root=None):
    """Attach to ``manifest`` what the structure index at ``index_path`` says of its capabilities.

    The manifest is the host's: its capabilities, carried files, interface and checks are returned
    as they were given. What is added is the ``understanding`` block (normalize_understanding):
    for every ordered pair of capabilities the references from the files of the first to the files
    of the second that the index resolved through an import, as counts by kind; for every
    capability how many of its files the index covers; the source the block is bound to. An
    earlier block is replaced. The ``knowledge`` of a manifest with an external contract is left
    out, since it is derived from the manifest and the block together when the manifest is
    planned. Another manifest's knowledge is its owner's: one built without a block is kept and
    bound to the new block; one that is bound already is kept only when the new block says what
    the manifest's own block said (the same graph and ownership), and refused otherwise, since it
    may hold the relationships of the block it was built for.

    Returns ``{"status": "bound", "manifest": ..., "report": ...}``. The report is for the host
    and stays out of the manifest: every place of every fact reference (``sites``), the pairs
    that hint edges name, with their places (``hints``: a name match or a method called on a
    value of unknown type, which may be wrong), the source files the index does not cover
    (``not_indexed``), the declared dependencies that no reference supports
    (``declared_without_edge``) and the pairs with fact references where keeping the first
    capability does not keep the second (``undeclared_pairs``).

    A repository or an index that cannot be bound is no error: the answer is ``{"status":
    "unbound", "reason": <code>, "next_step": ..., "detail": ...}`` and the run goes on with the
    manifest as it was (NEXT_STEPS has every reason). That holds for files that are not exactly
    what the commit holds (a submodule, a file Git rewrites on checkout, an untracked file, an
    incomplete snapshot), for an index that is missing, of another version or built from other
    contents, and for a manifest without checks, which could not be executed once bound. Only a
    manifest that is no valid manifest of this repository raises (ValueError), and only where the
    repository has production source: one without any is answered ``source_empty`` before its
    manifest is held to it, since no manifest that names a path can be one of it.

    Instead of ``index_path``, ``state_root`` names the state directory in whose store the index
    was built (codegraph_tool.stored_index: the entry whose receipt names this source, file by
    file); the report then says which file was used (``index_path``). A stored index whose
    receipt names another source is not current. An index given as a file has no receipt: a
    source file the repository gained after it was built is then not noticed and counts as one
    the index does not cover.

    Whether a manifest could be bound, and why not, is one rule (bindable): everything above the
    block itself. A bind is that rule and then the block.

    The same manifest and the same index rows give the same block byte for byte: the index is
    read by content, never by row number or time, so an index built again says the same.
    """
    from .capabilities import _closure, _normalize_manifest

    refused, ready = _prepared(path, manifest, index_path, state_root, None, whole=True)
    if refused is not None:
        return refused
    snapshot, root, inventory, source = ready["snapshot"], ready["root"], ready["inventory"], ready["source"]
    bound, contract, earlier = ready["manifest"], ready["contract"], ready["earlier"]
    normalized, files, index_path = ready["normalized"], ready["files"], ready["index_path"]
    metadata, listed, nodes, edges = (ready["index"][key] for key in ("metadata", "files", "nodes", "edges"))

    owners = {}
    for key, names in files.items():
        for name in names:
            owners.setdefault(name, []).append(key)
    facts, hints, symbols, rows = _relations(nodes, edges, inventory, owners)
    if len(facts) > min(MAX_EDGES, MAX_BOUND_RELATIONS):
        return _unbound("index_too_large", "The index relates more than %d pairs of capabilities."
                        % min(MAX_EDGES, MAX_BOUND_RELATIONS))
    relations = [{"source": a, "target": b, "kind": "related", "evidence": "extracted", "counts": _counts(found),
                  "from_init": sum(1 for item in found if item[2]), "modules": sum(1 for item in found if item[3])}
                 for (a, b), found in sorted(facts.items())]
    mapped = set(owners)
    not_indexed = sorted(name for name in inventory if name not in symbols)
    coverage = {"source_files": len(inventory), "mapped_source_files": len(mapped),
                "unmapped_source_files": len(inventory) - len(mapped), "unindexed_source_files": len(not_indexed)}
    diagnostics = [{"code": "planning_only", "message": "Relationships are references that the structure index "
                    "resolved through an import in the original's source: planning information, not behavioral "
                    "proof, a dependency or deletion authority. The source binding does not authenticate who "
                    "built the index."}]
    if not_indexed:
        diagnostics.append({"code": "unindexed_source", "message": f"Source files without an entry in the "
                            f"structure index (a language it does not read, or a file it left out): "
                            f"{len(not_indexed)}. References to and from them are unknown, not absent."})
    if coverage["unmapped_source_files"]:
        diagnostics.append({"code": "unmapped_source", "message": "Source files that belong to no capability and "
                            f"stay in every scope: {coverage['unmapped_source_files']}. References to and from "
                            "them are not counted."})
    if rows["unread"]:
        diagnostics.append({"code": "unread_edge_kinds", "message": "References of kinds this version does not "
                            "read were left out: " + ", ".join(
                                f"{kind} ({number})" for kind, number in sorted(rows["unread"].items())[:20]) + "."})
    indexed = {name: listed[name] for name in inventory if name in listed}
    block = {
        "schema_version": 2, "provider": PROVIDER, "review_status": "owner_reviewed", "behavior_verified": False,
        # Of what the bind read for the block: every indexed source file with its content, every node of
        # those files and every fact edge of a kind this version reads between two of them; in a fixed
        # order and without row numbers or times, so an index built again has the same digest. No hint
        # edge and no row of a test file is in it, and no edge of a kind that is not read: the
        # diagnostic that counts those is no part of what the digest stands for.
        "graph_sha256": _digest({"files": indexed, "nodes": rows["nodes"], "edges": rows["edges"]}),
        "tool": dict(TOOL), "source": source, "ownership_sha256": ownership_digest(files),
        "nodes": [{"capability_id": node["id"], "kind": "capability", "files": len(files[node["id"]]),
                   "indexed_files": sum(1 for name in files[node["id"]] if name in symbols),
                   "symbols": sum(symbols.get(name, 0) for name in files[node["id"]])}
                  for node in normalized["capabilities"]],
        "relations": relations, "coverage": coverage, "diagnostics": diagnostics,
    }
    bound["understanding"] = normalize_understanding(block, files)
    if earlier is not None and any(earlier.get(key) != block[key] for key in ("graph_sha256", "ownership_sha256")):
        raise ValueError(_REBUILT_KNOWLEDGE)
    if not contract and isinstance(bound.get("knowledge"), dict):
        bound["knowledge"]["source_binding"] = {"graph_sha256": block["graph_sha256"],
                                                "content_sha256": source["content_sha256"],
                                                "git_head": source["git_head"]}
    planned = _normalize_manifest(bound, root, inventory)[0]  # what a plan of the bound manifest will hold

    def pair(key):
        return key[0] + " -> " + key[1]

    budget = [MAX_REPORT_SITES]

    def sites(found):
        """The places of a pair's references in a fixed order; beyond the report's limit only their number is left."""
        result = [site for _, site, _, _ in sorted(found, key=lambda item: item[0])][:max(budget[0], 0)]
        budget[0] -= len(found)
        return result

    commit = str(metadata.get("indexed_at_commit") or "")
    capabilities = {node["id"]: node for node in normalized["capabilities"]}
    reached = {key: _closure(capabilities, {key}) for key in capabilities}
    report = {
        "schema_version": 1, "operation": "understanding_binding", "behavior_verified": False,
        "manifest_sha256": _digest(planned), "graph_sha256": block["graph_sha256"],
        "ownership_sha256": block["ownership_sha256"], "tool": dict(TOOL),
        # Recorded for the reader, never compared: the repository's commit moves on by test files alone.
        "indexed_at_commit": commit if _HEAD.fullmatch(commit) else None,
        "source_binding": {"git_head": source["git_head"], "content_sha256": source["content_sha256"]},
        "coverage": coverage, "diagnostics": diagnostics,
        "counts": {"capabilities": len(capabilities), "fact_pairs": len(facts),
                   "fact_references": sum(len(found) for found in facts.values()),
                   "hint_pairs": len(hints), "hint_only_pairs": len(set(hints) - set(facts)),
                   "hint_references": sum(len(found) for found in hints.values())},
        "sites": {pair(key): sites(found) for key, found in sorted(facts.items())},
        "hints": {pair(key): {"counts": _counts(found), "sites": sites(found)} for key, found in sorted(hints.items())},
        "not_indexed": not_indexed,
        "declared_without_edge": sorted(pair((key, target)) for key, node in capabilities.items()
                                        for target in node["depends_on"]
                                        if (key, target) not in facts and (key, target) not in hints),
        "undeclared_pairs": [pair(key) for key in sorted(facts) if key[1] not in reached[key[0]]],
    }
    if budget[0] < 0:
        report["sites_left_out"] = -budget[0]
    if state_root is not None:
        report["index_path"] = str(index_path)
    return {"status": "bound", "manifest": bound, "report": report}
