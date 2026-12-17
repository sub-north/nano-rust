# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The measuring core of a task-effort study (effort_study): frozen snapshots of a code base,
disposable workspaces, one task run with its solver session and its grading, the sealed record of
each, and the usage record that bounds what a study spends.

Only an owner-configured agent executable runs. Repository content and task suites are data,
never shell commands dispatched by this module. Workspaces and prompts are separated
operationally; this is not a host security sandbox.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import difflib
import hashlib
import json
import math
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import shlex
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import uuid

from . import prompts
from . import effort_runner
from .effort_grading import PYTHON_INTERPRETER
from .effort_stats import CATEGORIES
from .effort_schema import JUDGE_SCHEMA, SOLVER_SCHEMA, artifact_path, relative_path
from .records import digest as _digest, file_sha256 as _inventory_hash, read_json, write_json
from .repository import classify, is_private_state, run_git

# Unlike source-line inventory, task execution needs tracked vendor packages,
# assets and generated distribution files. Omit private state and caches only.
SKIP = {".git", ".nanolize", ".lma", "graphify-out", ".codegraph", ".ua", ".understand-anything",
        ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".tox", ".nox", ".task-effort", ".effort", ".DS_Store"}
MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024
MAX_FILES = 20000


class BenchmarkIntegrityError(ValueError):
    """Frozen evidence of a study changed; it is never silently measured again."""


class BenchmarkBudgetExceeded(RuntimeError):
    pass


class BenchmarkUsageUnavailable(RuntimeError):
    """No call has reported usage, so the observed budget cannot bound new calls."""


class TaskProcessesRunning(RuntimeError):
    """A killed run's call cannot be metered or rerun yet: a process it leased may still run
    (effort_runner.recover_receipt). Nothing changed: a measurement started once those processes
    exited (a supervisor stops its agent at its run timeout) meters the call and goes on."""


class RunnerSettingsChanged(RuntimeError):
    """The settings file that an adapter of nanolize's own is started with (effort_schema._adapter_settings)
    no longer has the content the study's settings hold. The adapter reads the file at every call,
    so a session would run, or has run, under other settings than the frozen ones."""


class WorkspaceLeftover(ValueError):
    """What a session left in its workspace keeps the workspace from being taken stock of, or
    from being graded safely: a link that leads out of the workspace, a pipe or another special
    file, an entry whose permissions were taken away, a name that is no UTF-8, more files than
    the tool takes stock of. The message names the entry. It is the session's own doing: a run
    of its solver is not completed for it, never a run without a verdict."""


class TaskSnapshotUnsupported(ValueError):
    """The repository cannot be copied faithfully into an isolated task snapshot."""


def _save(path, value):
    write_json(path, value, indent=None)


def _read(path):
    return read_json(path, error=BenchmarkIntegrityError)


def _seal(value):
    result = copy.deepcopy(value)
    result.pop("record_sha256", None)
    result["record_sha256"] = _digest(result)
    return result


def _read_sealed(path):
    value = _read(path)
    if value.get("record_sha256") != _seal(value)["record_sha256"]:
        raise BenchmarkIntegrityError("Frozen task evidence has changed")
    return value


def _check_guard(guard):
    if guard:
        guard()


def _files(root):
    """Enumerate materialized repository files without traversing private state.

    Git lists only a directory that is itself a repository top level. Private
    snapshot copies are plain directories, so an enclosing repository's ignore
    rules must never decide which of their files exist.
    """
    root = Path(root).resolve(strict=True)
    proc = None
    if (root / ".git").exists():
        proc = run_git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z", contained=True)
    if proc is not None and proc.returncode == 0:
        paths = [root / os.fsdecode(raw) for raw in proc.stdout.split(b"\0") if raw]
    else:
        paths = []
        for directory, children, files in os.walk(root, followlinks=False):
            children[:] = sorted(name for name in children if name not in SKIP and not is_private_state(name))
            # A directory link is an entry of its own (_directory_link) and is never walked into.
            paths.extend(Path(directory) / name for name in files)
            paths.extend(Path(directory) / name for name in children if (Path(directory) / name).is_symlink())
    names = {}
    total = 0
    for path in sorted(set(paths)):
        name = path.relative_to(root).as_posix()
        if any(part in SKIP or is_private_state(part) for part in Path(name).parts) or not path.exists():
            continue
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            # A name of other bytes cannot stand in an inventory, which is JSON: say which, not the codec's words.
            raise TaskSnapshotUnsupported(
                "A file's name is not UTF-8 and cannot be recorded in a snapshot: "
                + name.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
                + ". Rename the file or take it out of the copy") from None
        # Each refusal names the entry, and a link where it leads, in the words of the tool's document:
        # this inventory serves the tool's copies alone (a job freezes its repository elsewhere).
        if not path.resolve().is_relative_to(root):
            raise TaskSnapshotUnsupported(
                "The copy holds a link that leads out of it: " + name + " -> " + os.readlink(path) + ". A snapshot holds "
                "only what lies in the copy: take the link out of the copy, or put what it leads to into the copy"
                if path.is_symlink() else
                "The copy holds an entry that lies outside it through a link above it: " + name + ". Take that link "
                "out of the copy, or put what it leads to into the copy")
        if path.is_dir() and not path.is_symlink() and _empty_directory(path):
            continue  # An uninitialized submodule materializes no files to copy.
        if path.is_dir() and path.is_symlink():
            if len(names) >= MAX_FILES:
                raise TaskSnapshotUnsupported(_too_much(name))
            try:
                names[name] = _directory_link(os.readlink(path))
            except TaskSnapshotUnsupported as error:
                raise TaskSnapshotUnsupported("The copy's link " + name + " -> " + os.readlink(path) + ": "
                                              + str(error)) from None
            continue
        if not path.is_file():
            raise TaskSnapshotUnsupported(
                name + " in the copy is no file and no link to a directory: a special file (a pipe, a socket, a "
                "device) or a submodule that is checked out. A snapshot cannot hold it: take it out of the copy")
        try:
            size = path.stat().st_size
            total += size
            if total > MAX_SNAPSHOT_BYTES or len(names) >= MAX_FILES:
                raise TaskSnapshotUnsupported(_too_much(name))
            names[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "bytes": size, "executable": bool(path.stat().st_mode & 0o111)}
        except PermissionError as error:
            raise TaskSnapshotUnsupported("The file " + name + " in the copy cannot be read (" + (error.strerror or
                                          "permission denied") + "): make it readable, or take it out of the copy") from error
    # What a copy holds: these names, and the directories above them (".": the repository itself).
    links = {name for name, entry in names.items() if "link" in entry}
    held = {parent.as_posix() for name in names for parent in PurePosixPath(name).parents}
    if links & held:
        # Git still lists what it tracked under a directory that became a link: the copy would get
        # that file twice, or under a link instead of a directory.
        raise TaskSnapshotUnsupported(
            "The copy lists files through a link to a directory (" + ", ".join(sorted(links & held)[:3]) + "): Git "
            "still tracks what lay under a directory that became a link. Commit the removal of those files, or "
            "put the directory back")
    for name in links:
        try:
            _followed(root, name, names[name]["link"], links, held)
        except TaskSnapshotUnsupported as error:
            raise TaskSnapshotUnsupported("The copy's link " + name + " -> " + names[name]["link"] + ": "
                                          + str(error)) from None
    return names


def _too_much(name):
    """The refusal of a copy that holds more than a snapshot takes, with the entry at which that showed."""
    return ("The copy holds more than a snapshot takes (" + format(MAX_FILES, ",") + " files, "
            + str(MAX_SNAPSHOT_BYTES >> 20) + " MiB), reached at " + name + ". Measure a copy without what a task "
            "does not need (build output, data sets), or have Git ignore it")


def _directory_link(text):
    """The inventory entry of a directory symlink a copy keeps as the link it is: its text is
    frozen (``link``, with the digest and size of that text), never the target's files, which
    are inventoried where they are.

    Only a text in its own canonical form is one: relative, every ``..`` before the first name,
    or ``.`` alone, each with or without slashes at its end (_link_steps). A copy walks such a
    text step by step as it is walked here (_followed says whether the copy has each step);
    ``name/..``, a ``.`` on the way or an empty step between two others passes through a
    directory that the place it ends at does not show. The entry keeps the text as it was
    written, slashes at its end included: a copy's link has the same text.
    """
    steps = _link_steps(text)
    named = steps[next((index for index, step in enumerate(steps) if step != ".."), len(steps)):]
    if os.path.isabs(text) or any(step in {"", ".", ".."} for step in named):
        raise TaskSnapshotUnsupported("a snapshot keeps a link to a directory only when its text is a plain "
                                      "relative path (any .. first, then names): a copy lies elsewhere, and "
                                      "another text would lead somewhere else there, or nowhere")
    data = os.fsencode(text)
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "executable": False, "link": text}


def _link_steps(text):
    """The steps a directory link's ``text`` is walked by: its parts between slashes, none for
    ``.`` alone. Slashes at the end of the text are no step. They only say that the last name is
    a directory, which the target of a directory link is, so ``../../expired/ca/`` is walked as
    ``../../expired/ca`` is (a field report: requests tracks such a link, and its task
    assessment ended unsupported_repository_layout)."""
    walked = text.rstrip("/")
    return [] if walked == "." else walked.split("/")


_NOT_COPIED = ("it leads to or through a directory that a snapshot does not copy (one that holds no file, or that is "
               "ignored or left out), so it would lead nowhere in a snapshot")


def _followed(root, name, text, links, held):
    """Refuse (TaskSnapshotUnsupported) the directory link ``name`` unless a copy follows its
    ``text`` to where it ends here. A copy holds the directories above its files and links
    (``held``) and its links (``links``), nothing else: no empty directory, nothing ignored or
    private. So every step stays inside the repository and is one of those; a step that is a
    link goes on where that link ends, which is held to the same rule itself."""
    here = PurePosixPath(name).parent
    for step in _link_steps(text):
        if step == "..":
            if here == PurePosixPath("."):
                raise TaskSnapshotUnsupported("it leads out of the copy on its way, so it would lead elsewhere "
                                              "in a snapshot, which lies in another place")
            here = here.parent
            continue
        there = (here / step).as_posix()
        if there in links:
            here = PurePosixPath((root / there).resolve().relative_to(root).as_posix())
        elif there in held:
            here = PurePosixPath(there)
        else:
            raise TaskSnapshotUnsupported(_NOT_COPIED)
    if here.as_posix() not in held:  # where a link among the steps ended
        raise TaskSnapshotUnsupported(_NOT_COPIED)


def _empty_directory(path):
    try:
        return not any(Path(path).iterdir())
    except OSError:
        return False


def _inventory_relative(name):
    if (not isinstance(name, str) or not name or "\0" in name or Path(name).is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise ValueError("Invalid frozen task path")
    return Path(name)


class _FrozenIgnore:
    def __init__(self, owner, source, frozen):
        self.rules = owner / "rules"
        self.rules.mkdir()
        gitdir = owner / "git"
        self.environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        subprocess.run(["git", "init", "--bare", "--quiet", "--template=", str(gitdir)],
                       capture_output=True, env=self.environment, check=True, timeout=30)
        self.source, self.original_rules = source, {}
        for name, entry in frozen.items():
            if Path(name).name != ".gitignore":
                continue
            original = source / name
            if (original.is_symlink() or not original.is_file() or not original.resolve().is_relative_to(source)
                    or _inventory_hash(original) != entry["sha256"]):
                raise ValueError("Frozen task ignore rules changed")
            target = self.rules / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(original.read_bytes())
            if _inventory_hash(target) != entry["sha256"]:
                raise ValueError("Frozen task ignore rules changed while copying")
            self.original_rules[name] = entry["sha256"]
        self.argv = ["git", "--no-optional-locks", "-c", "core.hooksPath=" + os.devnull,
                     "-c", "core.fsmonitor=false", "-c", "core.excludesFile=" + os.devnull,
                     "--git-dir=" + str(gitdir), "--work-tree=" + str(self.rules),
                     "-C", str(self.rules), "check-ignore", "--no-index", "--stdin", "-z"]

    def ignored(self, candidates):
        result = set()
        items = list(candidates.items())
        for start in range(0, len(items), 2000):
            # Only actual directories get '/'. Git treats a symlink as a file;
            # appending '/' to its name can yield a fatal pathspec error.
            queries = {name + ("/" if directory else ""): name for name, directory in items[start:start + 2000]}
            payload = b"\0".join(os.fsencode(name) for name in queries) + b"\0"
            proc = subprocess.run(self.argv, input=payload, capture_output=True, env=self.environment, timeout=30)
            if proc.returncode not in {0, 1}:
                raise ValueError("Frozen Git ignore resolution failed")
            observed = [os.fsdecode(name) for name in proc.stdout.split(b"\0") if name]
            if not set(observed) <= queries.keys():
                raise ValueError("Unexpected Git ignore response")
            result.update(queries[name] for name in observed)
        return result

    def check_unchanged(self):
        for name, digest in self.original_rules.items():
            path = self.source / name
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(self.source) or _inventory_hash(path) != digest:
                raise ValueError("Frozen task ignore rules changed during inventory")


def _new_environment(entry):
    """A new directory holding pyvenv.cfg: a task-local virtual environment."""
    marker = Path(entry.path) / "pyvenv.cfg"
    try:
        return entry.is_dir(follow_symlinks=False) and marker.is_file() and not marker.is_symlink()
    except PermissionError:
        return False  # a directory that cannot be looked into: said where it is listed (_task_files)


def _task_files(workspace, frozen_files, ignore_source):
    """Return the core inventory shape without putting Git state in the task.

Frozen paths override both Git ignore patterns and fixed runtime exclusions.
No observed symlink may lead out of this workspace, even when ignored. Ignored
internal directory links are omitted before traversal, and a frozen directory
link (_directory_link) with its frozen text is the entry it was, also when what
it led to is gone (the files missing there say so, and frozen tests are put back
there: _restore_tests). A link the session made that leads nowhere, in a circle
or to a directory of the workspace is recorded as the link it is, by its text,
and never followed: what it leads to is inventoried where it lies. Whole ignored
directory trees are pruned without reading their contents, like new virtual
environments (directories with pyvenv.cfg), whose interpreter links leave the
workspace. This is evidence isolation, not an OS filesystem sandbox.

What a session left that cannot be recorded so is its own doing and is said as
such (WorkspaceLeftover): a link out of the workspace (a check that a program
runs outside a sandbox would follow it to files the session itself could not
read), a special file (reading a pipe never ends), an entry it took the
permissions from, a name that is no UTF-8, more than the budget. Any other
failure (an error of the file system) is a fault of the machine.
"""
    root = Path(workspace).resolve(strict=True)
    source = Path(ignore_source).resolve(strict=True)
    if not root.is_dir() or not source.is_dir() or not isinstance(frozen_files, dict):
        raise ValueError("Task inventory needs directories and a frozen file map")
    for name, entry in frozen_files.items():
        _inventory_relative(name)
        if (not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                or type(entry.get("bytes")) is not int or entry["bytes"] < 0
                or type(entry.get("executable")) is not bool):
            raise ValueError("Invalid frozen task file metadata")
    originals = set(frozen_files)
    parents = {parent.as_posix() for name in originals for parent in Path(name).parents if parent != Path(".")}
    result, total = {}, 0
    from . import confinement
    with tempfile.TemporaryDirectory(prefix="nanolize-task-ignore-", dir=confinement.scratch()) as temporary:
        owner = Path(temporary).resolve()
        if owner.is_relative_to(root) or owner.is_relative_to(source):
            raise ValueError("Private ignore metadata must remain outside task and source")
        oracle = _FrozenIgnore(owner, source, frozen_files)
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as stream:
                    entries = sorted(stream, key=lambda entry: entry.name)
            except PermissionError:
                raise WorkspaceLeftover("the directory " + ascii(directory.relative_to(root).as_posix())
                                        + " cannot be listed: its permissions were taken away") from None
            candidates, resolved_links = {}, {}
            for entry in entries:
                path = Path(entry.path)
                name = path.relative_to(root).as_posix()
                try:
                    name.encode("utf-8")
                except UnicodeEncodeError:
                    raise WorkspaceLeftover("the name " + ascii(name) + " is no UTF-8") from None
                if entry.is_symlink():
                    try:
                        resolved = path.resolve(strict=True)
                    except (OSError, RuntimeError):
                        # It leads nowhere or in a circle: a frozen directory link whose text is unchanged, or
                        # a link the session left. Either is recorded below as the link it is.
                        resolved = None
                    if resolved is not None and not resolved.is_relative_to(root):
                        raise WorkspaceLeftover("the link " + ascii(name) + " leads out of the workspace (to "
                                                + ascii(os.readlink(path)) + ")")
                    resolved_links[name] = resolved
                if name not in originals and name not in parents and (
                        set(Path(name).parts) & SKIP or _new_environment(entry)):
                    continue
                candidates[name] = entry.is_dir(follow_symlinks=False)
            ignored = oracle.ignored(candidates)
            for entry in entries:
                path = Path(entry.path)
                name = path.relative_to(root).as_posix()
                if name not in candidates or (name in ignored and name not in originals and name not in parents):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                    continue
                target = resolved_links.get(name, path)
                link = frozen_files.get(name, {}).get("link")
                if (link is not None and entry.is_symlink() and os.readlink(path) == link
                        and (target is None or target.is_dir())):
                    result[name] = dict(frozen_files[name])
                    continue
                if entry.is_symlink() and (target is None or target.is_dir()):
                    # A link the session made that leads nowhere, in a circle or to a directory of the
                    # workspace: the link it is, by its text. Nothing is read through it.
                    data = os.fsencode(os.readlink(path))
                    result[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "executable": False,
                                    "link": os.readlink(path)}
                    continue
                if not target.is_file():
                    raise WorkspaceLeftover(ascii(name) + " is no file, directory or link: a pipe, a socket or a device")
                if not target.resolve().is_relative_to(root):
                    raise WorkspaceLeftover("the link " + ascii(name) + " leads out of the workspace")
                before = target.stat()
                total += before.st_size
                if total > MAX_SNAPSHOT_BYTES or len(result) >= MAX_FILES:
                    raise WorkspaceLeftover("the workspace holds more than the tool takes stock of ("
                                            + format(MAX_FILES, ",") + " files, " + str(MAX_SNAPSHOT_BYTES >> 20) + " MiB)")
                try:
                    digest = _inventory_hash(target)
                except PermissionError:
                    raise WorkspaceLeftover("the file " + ascii(name) + " cannot be read: its permissions were taken "
                                            "away") from None
                after = target.stat()
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_mode) != (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_mode):
                    raise ValueError("Task file changed during inventory")
                result[name] = {"sha256": digest, "bytes": before.st_size, "executable": bool(before.st_mode & 0o111)}
        oracle.check_unchanged()
    return dict(sorted(result.items()))


def _snapshot(source, destination):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if destination.resolve().is_relative_to(source):
        raise ValueError("Task state must be outside the evaluated repository")
    files = _files(source)
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, entry in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if "link" in entry:
            os.symlink(entry["link"], target)  # a directory link stays the link it is (_directory_link)
        else:
            shutil.copy2(source / name, target, follow_symlinks=True)
    if _files(source) != files or _files(destination) != files:
        raise BenchmarkIntegrityError("Repository changed while freezing task snapshot")
    return {"files": files, "sha256": _digest(files)}


def _copy_snapshot(source, destination, manifest):
    if _files(source) != manifest["files"]:
        raise BenchmarkIntegrityError("Frozen task source snapshot changed")
    # A snapshot holds regular files and the directory links _directory_link admits, which stay links.
    shutil.copytree(source, destination, symlinks=True)


def _charge(calls):
    """Tokens counted against the budget for the metered ``calls`` (_Ledger entries), or None when
    nothing can bound them.

    A call without complete usage is charged the largest complete usage of
    its role, never zero; until its role reported any, the largest of any
    role. Zero-token programmatic checks are no reference for an agent call.
    Before any usage was reported, a call without usage leaves the budget
    unenforceable, except an outage (an agent that exited non-zero or was
    cancelled, its processes released: see _down) and a call killed with its
    coordinator (its receipt rebuilt once no process it leased runs:
    interrupted): neither shows anything of what the runner reports, and a
    resume reruns it, so it is charged nothing until a call reports usage, then
    as any other call without usage.
    """
    largest = {}
    for value in calls:
        if value.get("usage_complete") and type(value.get("tokens")) is int and value["tokens"] > 0:
            largest[value["role"]] = max(largest.get(value["role"], 0), value["tokens"])
    overall, total = max(largest.values(), default=0), 0
    for value in calls:
        tokens = value.get("tokens") if type(value.get("tokens")) is int else None
        if value.get("usage_complete") and tokens is not None:
            total += tokens
            continue
        reference = largest.get(value.get("role")) or overall
        if tokens is None and reference <= 0:
            if value.get("status") in {"failed", "cancelled", "interrupted"} and value.get("cleanup") == "released":
                continue
            return None
        total += max(tokens or 0, reference)
    return total


class _Ledger:
    """A study's usage record (usage.json) and the gate of new calls on its token budget."""

    def __init__(self, directory, config, guard, rebind=False):
        """``rebind``: the study's settings were replaced before any run had a verdict
        (effort_study._settings); the record keeps its calls, which were paid for, under the new ones."""
        self.path = Path(directory) / "usage.json"
        self.config, self.guard = config, guard
        self.lock = threading.RLock()
        self.value = _read_sealed(self.path) if self.path.exists() else _seal({
            "schema_version": 1, "settings_sha256": config["settings_sha256"], "calls": {}})
        if self.value["settings_sha256"] != config["settings_sha256"]:
            if not rebind:
                raise BenchmarkIntegrityError("Task runner settings changed after freezing")
            self.value = _seal({**self.value, "settings_sha256": config["settings_sha256"]})
            _save(self.path, self.value)

    def spent(self):
        """(observed, charged): the tokens the calls reported (complete usage plus partial lower
        bounds), and the tokens counted against the budget for them, or None when nothing can
        bound them (_charge)."""
        with self.lock:
            calls = list(self.value["calls"].values())
        return sum(v["tokens"] for v in calls if type(v.get("tokens")) is int), _charge(calls)

    def check(self):
        """Gate a new agent call. Only reported usage can exhaust the budget; a stop that
        estimated charges alone cause leaves usage unavailable instead."""
        self.check_running()
        charged = self.spent()[1]
        if charged is None:
            raise BenchmarkUsageUnavailable("Task agent usage is unavailable; the observed token budget cannot bound new calls")
        if charged >= self.config["max_total_tokens"]:
            raise BenchmarkUsageUnavailable("Estimated charges for calls without usage reached the task token budget")

    def check_cancelled(self):
        """Guard a running call that uses no tokens: only an interruption stops it."""
        _check_guard(self.guard)

    def check_running(self):
        """Guard a running call: cancellation or an exhausted observed budget.

        Estimates stop only new calls. Cancelling a running call for one would
        lose its usage too and turn the next estimate into a cascade.
        """
        _check_guard(self.guard)
        if self.spent()[0] >= self.config["max_total_tokens"]:
            raise BenchmarkBudgetExceeded("Observed task token budget exhausted")

    def add(self, key, role, receipt, reported=(None, None)):
        """``reported``: the call's tokens by category and the cost its runner named (token_categories)."""
        with self.lock:
            usage = receipt.get("usage", {})
            entry = {"role": role, "tokens": usage.get("total_tokens"),
                     "usage_complete": usage.get("status") == "complete",
                     "status": receipt.get("status"), "cleanup": receipt.get("cleanup", {}).get("state"),
                     "receipt_sha256": _digest(receipt), "categories": reported[0],
                     **({"cost_usd": reported[1]} if reported[1] is not None else {})}
            prior = self.value["calls"].get(key)
            if prior is not None and prior != entry:
                raise BenchmarkIntegrityError("A finished task agent receipt changed")
            self.value["calls"][key] = entry
            self.value = _seal(self.value)
            _save(self.path, self.value)


def token_categories(run_dir, receipt):
    """(the tokens of one call by category, the cost its runner named for it); each None where the
    call's record does not say it.

    The categories (effort_stats.CATEGORIES) are uncached input, cached input, cache write and
    output, reasoning included. They add up to the usage's total, which stays what every other
    reader counts: input with what was read from and written to the provider's cache, plus output.
    A receipt keeps the numbers every runner reports. How much of the input was written to the
    cache (``cache_write_tokens`` in a usage block) and what the call cost (``cost_usd`` beside
    it) only some runners say (nanolize's Claude adapters do), so both are read from the call's
    event stream, from the events its usage was counted from. A runner that names no cache writes
    has none: its input that was not read from the cache is uncached input.
    """
    usage = receipt.get("usage") or {}
    incoming, cached, outgoing = (usage.get(key) for key in ("input_tokens", "cached_input_tokens", "output_tokens"))
    kind = {"adapter_all_calls": "nanolize.usage", "codex_turn_events": "turn.completed"}.get(usage.get("source"))
    written, cost = 0, None
    stream = Path(run_dir) / "stdout.ndjson"
    if kind is not None and stream.is_file():
        with stream.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if kind not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("type") != kind or not isinstance(event.get("usage"), dict):
                    continue
                number, price = event["usage"].get("cache_write_tokens"), event.get("cost_usd")
                if type(number) is int and number > 0:
                    written += number
                if type(price) in (int, float) and math.isfinite(price) and price >= 0:
                    cost = (cost or 0) + price
    if any(type(number) is not int for number in (incoming, cached, outgoing)):
        return None, cost
    written = min(written, incoming - cached)
    return dict(zip(CATEGORIES, (incoming - cached - written, cached, written, outgoing))), cost


def _held_settings(config):
    """Hold the settings file of the runner's adapter to the content the study's settings were
    digested from, where the runner is such an adapter: RunnerSettingsChanged otherwise."""
    frozen = config.get("runner_settings_sha256")
    if frozen is None:
        return
    from .effort_schema import _adapter_settings
    try:
        now = _adapter_settings(config.get("runner_argv"))
    except ValueError as error:
        raise RunnerSettingsChanged(str(error)) from None
    if now != frozen:
        raise RunnerSettingsChanged("The settings file of the runner's adapter changed while the study measured")


def _call(role, workspace, prompt, schema, run_dir, config, ledger, private):
    """One metered agent call of a study. ``private``: the paths its session may not read
    (effort_study._private); a study lies in no job's directory, so it names them itself.

    The settings file of a runner's adapter is compared with its frozen content before the
    session starts and again when it has ended (_held_settings): the adapter reads the file at
    every call, and a run is sealed only when each of its sessions ran under the frozen settings.
    A session that ended under a changed file is metered and its run is left unsealed."""
    _held_settings(config)
    ledger.check()
    # Partial interrupted runs never disappear from evidence or get silently
    # overwritten. They require a new explicit experiment rather than cherry-pick.
    try:
        receipt = effort_runner.run_agent(role, workspace, prompt, schema, run_dir, config=config,
                                          guard=ledger.check_running, private=private)
    except BaseException:
        # The runner persists metering even when cancellation propagates. Those
        # failed/in-flight tokens still belong to this experiment's total bill.
        saved = Path(run_dir) / "run.json"
        if saved.exists():
            _meter_call(run_dir, role, _read(saved), ledger)
        raise
    _meter_call(run_dir, role, receipt, ledger)
    _held_settings(config)
    return receipt


def _meter_call(run_dir, role, receipt, ledger):
    marker = Path(run_dir) / "metering.json"
    if marker.exists():
        item = _read_sealed(marker)
        if item["receipt_sha256"] != _digest(receipt):
            raise BenchmarkIntegrityError("Agent metering receipt changed")
        key = item["id"]
    else:
        key = uuid.uuid4().hex
        _save(marker, _seal({"id": key, "receipt_sha256": _digest(receipt)}))
    ledger.add(key, role, receipt, token_categories(run_dir, receipt))


def _control_files(workspace):
    root = Path(workspace).resolve(strict=True)
    directory = root / ".task-effort"
    if directory.is_symlink():
        raise BenchmarkIntegrityError("Task control directory became a symlink")
    result = {}
    if not directory.exists():
        return result
    if not directory.is_dir():
        raise BenchmarkIntegrityError("Task control root is not a directory")
    # Solver-owned scratch and environments may contain legitimate symlinks.
    # Only immutable control groups are guarded here; submitted artifacts have
    # separate path and byte-integrity checks before and after grading.
    for group in ("inputs", "checks", "runner"):
        base = directory / group
        if base.is_symlink() or (base.exists() and not base.is_dir()):
            raise BenchmarkIntegrityError("Task control group is not a safe directory")
        if not base.exists():
            continue
        for current, children, files in os.walk(base, followlinks=False):
            for name in children + files:
                path = Path(current) / name
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise BenchmarkIntegrityError("Task input or hidden check crosses workspace boundary")
            # Directories count too: an empty one where a hidden check belongs
            # would otherwise surface only when the check is written.
            for name in children:
                result[(Path(current) / name).relative_to(directory).as_posix() + "/"] = "directory"
            for name in files:
                path = Path(current) / name
                if not path.is_file():
                    raise BenchmarkIntegrityError("Task control input is not a regular file")
                result[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _agent_controls(workspace):
    """Control digests after an agent ran, or None when it made them unsafe.

    Inside the disposable workspace that is the run's outcome, judged by the
    caller; BenchmarkIntegrityError stays for sealed evidence outside it.
    """
    try:
        return _control_files(workspace)
    except (BenchmarkIntegrityError, OSError):  # Also an input made unreadable.
        return None


def _write_inputs(workspace, files, group):
    root = Path(workspace).resolve(strict=True)
    _control_files(root)
    for entry in files:
        path = root / ".task-effort" / group / entry["path"]
        if not relative_path(entry["path"]) or path.exists() or path.is_symlink():
            raise BenchmarkIntegrityError("Task fixture would overwrite an existing or unsafe path")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.parent.resolve().is_relative_to(root):
            raise BenchmarkIntegrityError("Task fixture directory crosses workspace boundary")
        path.write_text(entry["content"], encoding="utf-8")


def _acceptance_launcher():
    return Path(__file__).with_name("effort_check.py").read_text(encoding="utf-8")


def _acceptance_command_args(command, root):
    """Parse a single command with a closed set of benign runtime assignments.

    This describes observed execution evidence; it never executes or expands
    shell text. Environment options and arbitrary shell syntax stay unsupported.
    """
    try:
        args = shlex.split(command)
        if len(args) == 3 and Path(args[0]).name in {"sh", "bash", "zsh"} and args[1] in {"-c", "-lc"}:
            command = args[2]
            args = shlex.split(command)
        # Activating the workspace .venv selects the interpreter .venv/bin/python names.
        activated = re.fullmatch(r"(?:source|\.) +(\S+) *&& *(.+)", command)
        if activated and (root / activated.group(1)).resolve() == (root / ".venv/bin/activate").resolve():
            command = activated.group(2)
            args = shlex.split(command)
    except (ValueError, OSError, RuntimeError):
        return None
    if any(character in command for character in "\n\r`;|&<>()"):
        return None
    if args and args[0] in {"env", "/usr/bin/env", "/bin/env"}:
        args = args[1:]
    seen = set()
    threads = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MAX_JOBS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"}
    fixed = {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
             "CUDA_VISIBLE_DEVICES": "", "FORCE_CUDA": "0"}

    def local_directory(value, area):
        for prefix in ("$PWD/", "${PWD}/"):
            if value.startswith(prefix):
                value = str(root / value[len(prefix):])
                break
        if any(char in value for char in "$\\*?[]{}~") or ".." in value.split("/"):
            return False
        path = Path(value)
        path = path if path.is_absolute() else root / path
        try:
            relative = path.relative_to(root)
            required = (".task-effort", area)
            return (relative.parts[:2] == required and path.resolve().is_relative_to(root / ".task-effort" / area))
        except (ValueError, OSError, RuntimeError):
            return False

    while args and "=" in args[0]:
        key, value = args[0].split("=", 1)
        if key in seen:
            return None
        seen.add(key)
        if key in fixed:
            allowed = value == fixed[key]
        elif key in threads:
            allowed = len(value) <= 4 and value.isascii() and value.isdigit() and 1 <= int(value) <= 1024
        elif key == "PATH":
            allowed = value in {prefix + "/.venv/bin:" + inherited
                for prefix in ("$PWD", "${PWD}", str(root)) for inherited in ("$PATH", "${PATH}")}
        elif key in {"TMPDIR", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "MPLCONFIGDIR", "TORCH_HOME"}:
            area = {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "PIP_CACHE_DIR": "cache",
                    "TORCH_EXTENSIONS_DIR": "extensions", "MPLCONFIGDIR": "cache", "TORCH_HOME": "cache"}[key]
            allowed = local_directory(value, "scratch") or local_directory(value, area)
        else:
            allowed = False
        if not allowed:
            return None
        args = args[1:]
    return args if args and PYTHON_INTERPRETER.fullmatch(Path(args[0]).name) else None


# The exit codes of a launcher run that never reached the check's code: the launcher's own word for a
# check it could not start (effort_check.UNSTARTED), and a shell's for a program it could not run.
_UNSTARTED = {78, 126, 127}


def tool_calls(call):
    """What a session's runner reported of its tool calls beside its commands: how many there were
    and how many succeeded, or None where it reported none. nanolize's Claude role adapter names
    every call of a tool that is no shell command so (a nanolize.tool event on its output): its
    commands alone would show a session that worked with file tools as one that ran nothing."""
    made = done = 0
    try:
        with (Path(call) / "stdout.ndjson").open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if "nanolize.tool" not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("type") == "nanolize.tool" and event.get("schema_version") == 1:
                    made += 1
                    done += event.get("ok") is True
    except OSError:
        return None
    return {"calls": made, "succeeded": done} if made else None


def _check_runs(receipt, files, workspace):
    """Classify recorded runs of the frozen checks through the owner launcher.

    "passed": every check has a correctly formed run that exited 0. "failed":
    in a complete record some check ran and did not pass (a correctly formed
    run of it ended with a code that says so, effort_check) and none of its
    runs exited 0: the solution did not pass it, whatever the grader says.
    "unstarted": the only runs of a check that did not pass are ones the
    launcher, or the shell, could not start. Otherwise "unconfirmed": a check
    has no correctly formed run (or the bounded record may omit its success).
    """
    evidence = receipt.get("command_evidence", {})
    root = Path(workspace).resolve()
    launcher_name = ".task-effort/runner/acceptance.py"
    launcher = root / launcher_name
    if (not launcher.is_file() or launcher.is_symlink() or not launcher.resolve().is_relative_to(root)
            or launcher.read_text(encoding="utf-8") != _acceptance_launcher()):
        return "unconfirmed"
    wanted = {".task-effort/checks/" + item["path"] for item in files}
    passed, ran, failed = set(), set(), set()

    def normalize(value):
        path = Path(value)
        if path.is_absolute():
            try:
                return path.relative_to(root).as_posix()
            except ValueError:
                return None
        return value.removeprefix("./")

    for record in evidence.get("commands", []):
        if type(record.get("exit_code")) is not int or not isinstance(record.get("command"), str):
            continue
        args = _acceptance_command_args(record["command"], root)
        if args is None:
            continue
        remaining = args[1:]
        # Isolation makes inherited PYTHONOPTIMIZE/PYTHONPATH irrelevant. No
        # optimization, -c expression, framework, selector or extra args allowed.
        isolated = False
        while remaining and remaining[0] in {"-I", "-B", "-u"}:
            isolated |= remaining[0] == "-I"
            remaining = remaining[1:]
        if isolated and len(remaining) == 2 and normalize(remaining[0]) == launcher_name:
            check = normalize(remaining[1])
            if check in wanted:
                ran.add(check)
                if record["exit_code"] == 0:
                    passed.add(check)
                elif record["exit_code"] not in _UNSTARTED:
                    failed.add(check)
    if not evidence.get("commands_complete", False):
        return "unconfirmed"
    if wanted <= passed:
        return "passed"
    if failed - passed:
        return "failed"
    return "unstarted" if ran - passed else "unconfirmed"


def _solver_prompt(task):
    return (prompts.text("solver.prompt") + "\n"
            + json.dumps({"type": task["type"], "task": task["prompt"],
                          "inputs": [".task-effort/inputs/" + item["path"] for item in task["fixtures"]]}, ensure_ascii=False))


def _lightweight(prompt):
    """A judge's prompt with the bounded-review supplement; the structured payload stays on the last
    line for owner adapters."""
    instruction, payload = prompt.rsplit("\n", 1)
    return instruction + "\n" + prompts.text("judge.lightweight") + "\n" + payload


def _judge_prompt(task, solver, changes=None):
    """The judge's prompt. ``changes`` is what the tool itself knows of the solver's session and a
    judge cannot find out in a workspace without history: the files it changed, added or deleted
    (at most 200 named), and the existing tests the tool put back before grading."""
    changes = changes or {}
    files = changes.get("changed_files", [])
    return (prompts.text("judge.prompt") + "\n"
            + json.dumps({"type": task["type"], "task": task["prompt"], "rubric": task["rubric"],
                          "checks": [".task-effort/checks/" + item["path"] for item in task["checks"]],
                          "acceptance_runner": ".task-effort/runner/acceptance.py", "solver_submission": solver,
                          "changed_files": files[:200], "changed_files_complete": len(files) <= 200,
                          "tests_restored": changes.get("tests_restored", [])}, ensure_ascii=False))


def _reference_file(workspace, name, *, artifact=False):
    valid = artifact_path if artifact else relative_path
    if not valid(name):
        return None
    root = Path(workspace).resolve(strict=True)
    path = root / name
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink():
            return None
    return path if path.is_file() and path.resolve().is_relative_to(root) else None


SOLVER_AREAS = {"scratch", "solutions", "answers", "outputs", "inputs"}  # of .task-effort: what a solver writes or is given


def _project_references(answer):
    """The solver's answer without the references it gives to the task's own files.

    A probe a solver wrote in .task-effort/scratch, a deliverable it declared (outputs,
    solutions, answers) and an input it was given are files of the task, not the project's source:
    such a reference is no evidence, is not handed to the judge, and does not make a completed run
    invalid task evidence (a field report: one run that cited its probe was failed for it, and its
    side was left without a measurement). Every other reference is held to the rule (_safe_references): a file of
    the project, at a line it has; the hidden checks and the runner stay judged, so a reference
    to them fails the run. The record keeps the solver's own result as it was returned.
    """
    references = answer.get("source_references")
    if not isinstance(references, list):
        return answer

    def own(item):
        """A plain path below one of those directories: one that leaves it again (..) is judged, not dropped."""
        parts = item["path"].split("/") if isinstance(item, dict) and isinstance(item.get("path"), str) else []
        return (len(parts) > 2 and parts[0] == ".task-effort" and parts[1] in SOLVER_AREAS
                and all(part not in {"", ".", ".."} and "\\" not in part for part in parts))
    kept = [item for item in references if not own(item)]
    return answer if len(kept) == len(references) else {**answer, "source_references": kept}


def _safe_references(workspace, value):
    for reference in value.get("source_references", []):
        if not isinstance(reference, dict) or type(reference.get("line")) is not int:
            return False
        path = _reference_file(workspace, reference.get("path"))
        if path is None:
            return False
        try:
            if not 0 < reference["line"] <= len(path.read_text(encoding="utf-8").splitlines()):
                return False
        except (UnicodeError, OSError):
            return False
    return _artifact_hashes(workspace, value) is not None


def _evidence_fault(workspace, answer, task):
    """Which evidence of a solver's answer does not hold (_safe_references), for the run's record:
    a person who reads "invalid_task_evidence" has to know what to look at."""
    for reference in answer.get("source_references", []):
        if not isinstance(reference, dict) or type(reference.get("line")) is not int:
            return "A source reference is no path with a line"
        path = _reference_file(workspace, reference.get("path"))
        if path is None:
            return "A source reference names no file of the project: " + str(reference.get("path"))[:300]
        try:
            lines = len(path.read_text(encoding="utf-8").splitlines())
        except (UnicodeError, OSError):
            return "A source reference names a file that cannot be read as text: " + str(reference.get("path"))[:300]
        if not 0 < reference["line"] <= lines:
            return "A source reference names line %d of %s, which has %d" % (reference["line"], reference["path"], lines)
    for name in answer.get("artifacts", []):
        path = _reference_file(workspace, name, artifact=True)
        if path is None:
            there = isinstance(name, str) and (Path(workspace) / name).is_dir()
            return ("A declared artifact is a directory, and an artifact is a file: " if there
                    else "A declared artifact is no file of the workspace: ") + str(name)[:300]
    if task["type"] == "understand" and not answer.get("source_references"):
        return "An understand task needs at least one source reference, and the answer has none"
    return "A declared artifact could not be read"


def _artifact_hashes(workspace, answer):
    """Declared artifact digests, or None once one became unsafe or missing."""
    result = {}
    for name in answer.get("artifacts", []):
        path = _reference_file(workspace, name, artifact=True)
        try:
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        except OSError:
            result[name] = None
        if result[name] is None:
            return None
    return result


def _grade(task, answer, workspace, run_dir, config, ledger, private, changes=None):
    """Only owner-approved host argv or an independent bounded agent may grade."""
    if config["grading"] == "lightweight" and config.get("check_runner_argv") and task["type"] in {"modify", "execute"}:
        from .effort_grading import run_checks
        try:
            # Checks a program runs use no tokens: a reached budget does not stop them, or a solver
            # session that had finished would be paid for again. Only an interruption does.
            receipt = run_checks(workspace, task["checks"], answer, run_dir, config, guard=ledger.check_cancelled)
        except BaseException:
            if (Path(run_dir) / "run.json").exists():
                _meter_call(run_dir, "judge", _read(Path(run_dir) / "run.json"), ledger)
            raise
        _meter_call(run_dir, "judge", receipt, ledger)
        return receipt
    prompt, settings = _judge_prompt(task, answer, changes), config
    if config["grading"] == "lightweight":
        settings = {**config, "run_timeout": min(config["run_timeout"], config["judge_timeout"])}
        prompt = _lightweight(prompt)
    return _call("judge", workspace, prompt, JUDGE_SCHEMA, run_dir, settings, ledger, private)


def _save_changes(source, workspace, destination, before):
    after = _task_files(workspace, before, source)
    changes, patch = [], []
    size = 0
    for name in sorted(set(before) | set(after)):
        if before.get(name) == after.get(name):
            continue
        changes.append({"path": name, "before": before.get(name), "after": after.get(name)})
        if size > 4 * 1024 * 1024 or max(before.get(name, {}).get("bytes", 0), after.get(name, {}).get("bytes", 0)) > 256 * 1024:
            continue
        try:
            left = (Path(source) / name).read_text(encoding="utf-8").splitlines(True) if name in before else []
            right = (Path(workspace) / name).read_text(encoding="utf-8").splitlines(True) if name in after else []
        except (UnicodeError, OSError):
            continue
        difference = "".join(difflib.unified_diff(left, right, fromfile="a/" + name, tofile="b/" + name))
        size += len(difference.encode())
        if size <= 4 * 1024 * 1024:
            patch.append(difference)
    _save(Path(destination) / "changes.json", {"files": changes, "text_patch_complete": size <= 4 * 1024 * 1024})
    (Path(destination) / "changes.patch").write_text("".join(patch), encoding="utf-8")
    return after


def _through_link(root, target):
    """True when a directory between the workspace root and target is a symlink."""
    return any(parent.is_symlink() for parent in target.parents if parent.is_relative_to(root) and parent != root)


def _restore_tests(source, workspace, frozen_files, after):
    """Put back the frozen bytes of each existing test the solver changed.

    Existing tests are the judge's regression oracle, so a solver's edit to one
    can neither pass nor fail the task; its edits stay in the saved changes.
    Updates ``after`` to the restored workspace and returns the restored names.
    A test that cannot be put back because the solver made a link of a directory
    above it, or a directory of the test itself, is the solver's doing (WorkspaceLeftover).
    Files first, then directory links (_directory_link), which are their text:
    a link is put back once the files it led to are, whatever their names.
    """
    root = Path(workspace).resolve(strict=True)
    restored = []
    changed = [(name, entry) for name, entry in sorted(frozen_files.items())
               if classify(name) == "test" and after.get(name) != entry]
    for name, entry in sorted(changed, key=lambda item: "link" in item[1]):
        target = root / name
        if _through_link(root, target):
            raise WorkspaceLeftover("a directory above the test " + ascii(name) + " was replaced by a link, so the "
                                    "test cannot be put back")
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            raise WorkspaceLeftover("the test " + ascii(name) + " was replaced by a directory, so it cannot be put back")
        target.parent.mkdir(parents=True, exist_ok=True)
        if "link" in entry:
            os.symlink(entry["link"], target)
        else:
            shutil.copy2(Path(source) / name, target, follow_symlinks=True)
            if _inventory_hash(target) != entry["sha256"] or bool(target.stat().st_mode & 0o111) != entry["executable"]:
                raise ValueError("A frozen test file could not be restored")
        after[name] = dict(entry)
        restored.append(name)
    return sorted(restored)


def _remove_new_tests(workspace, names, after):
    """Remove test files a solver added in a task that is not a modify task.

    Like an edited existing test, such a file can neither pass nor fail the
    task, and it stays out of the judge's regression runs; the solver's saved
    changes keep it. Updates ``after`` and returns the removed names.
    """
    root = Path(workspace).resolve(strict=True)
    for name in names:
        target = root / name
        if _through_link(root, target):
            raise WorkspaceLeftover("a directory above the new test " + ascii(name) + " is a link")
        target.unlink()
        del after[name]
    return list(names)


# A fault confined to one disposable workspace leaves only that run unverified.
_RUN_FAULTS = {"setup": "task_setup_unavailable", "solver": "solver_execution_unavailable",
               "solver_inventory": "task_inventory_unavailable", "judge": "judge_execution_unavailable",
               "judge_inventory": "task_inventory_unavailable"}
# An agent that could not run says nothing of the task: its run is no measurement on any side.
_OUTAGES = {"solver_execution_unavailable": "solver", "judge_execution_unavailable": "judge"}


def _down(receipt):
    """A released call that exited non-zero or was cancelled: an outage or a rate limit. Timeouts,
    output limits and invalid results are no outage."""
    return receipt.get("status") in {"failed", "cancelled"} and receipt.get("cleanup", {}).get("state") == "released"


def _outage_run(run_dir):
    """Whether the run saved in ``run_dir`` ended in an agent outage (_down) rather than in a
    verdict. A fault the run raised (execution-error.json, such as a supervisor deadline) is none."""
    run_dir = Path(run_dir)
    if not (run_dir / "record.json").is_file() or (run_dir / "execution-error.json").exists():
        return False
    record = _read_sealed(run_dir / "record.json")
    role = _OUTAGES.get(record.get("reason"))
    receipt = record.get(role) or {} if role is not None else {}
    # A program that ran the checks is no agent: when it ends with an error (the interpreter of the
    # checks is gone), running the solver's session again would pay for the same error twice.
    return role is not None and receipt.get("grading") != "programmatic" and _down(receipt)


def measure_run(task, run_dir, binding, source, manifest, config, ledger, private):
    """One measurement of a study: a new solver session on a new copy of the side's snapshot
    ``source``, then the hidden checks, sealed as ``run_dir``/record.json.

    Every side is measured by one rule. A measurement's usage is that solver session's alone. A
    run whose agent could not run (an outage: _down) does not count: it is set aside and the run
    is made once more, at once, whatever happened to that run number before. When the agent
    cannot run then either, the run is sealed as it is (unverified, no verdict). A task that was
    not completed is sealed as not completed and never run again.
    ``private`` names what no session of the study may read (_call). ``task`` is a task of the
    study's suite (effort_schema.task_suite) and ``binding`` what the record is bound to: a saved
    record of another binding is changed evidence.
    """
    run_dir = Path(run_dir)
    record = _run(task, run_dir, binding, source, manifest, config, ledger, private)
    if _outage_run(run_dir):
        run_dir.rename(run_dir.with_name(run_dir.name + "-interrupted-" + uuid.uuid4().hex))
        record = _run(task, run_dir, binding, source, manifest, config, ledger, private)
    return record


def _run(task, run_dir, run_binding, source, manifest, config, ledger, private):
    """The sealed record of a run: the saved one, or one made now. A run that was begun and not
    sealed (the measurement was interrupted) is metered, set aside and made again."""
    record_path = run_dir / "record.json"
    if record_path.exists():
        cached = _read_sealed(record_path)
        if cached.get("binding") != run_binding:
            raise BenchmarkIntegrityError("Saved task run belongs to different inputs")
        if cached.get("complete"):
            return cached
    if run_dir.exists():
        if not (run_dir / "binding.json").exists() and _empty_directory(run_dir):
            run_dir.rmdir()  # Stopped before its binding was saved; nothing ran.
        else:
            saved_binding = _read_sealed(run_dir / "binding.json")
            if saved_binding.get("binding") != run_binding:
                raise BenchmarkIntegrityError("Interrupted task run belongs to different inputs")
            if not _settle_interrupted(run_dir, ledger):
                raise TaskProcessesRunning("Interrupted task processes must be released before resuming")
            leftover = _recorded_root(run_dir)
            if leftover is not None and not config["keep_workspaces"]:
                _remove_tree(leftover)
            interrupted = run_dir.with_name(run_dir.name + "-interrupted-" + uuid.uuid4().hex)
            run_dir.rename(interrupted)
    ledger.check()
    run_dir.mkdir(parents=True, mode=0o700)
    _save(run_dir / "binding.json", _seal({"binding": run_binding}))
    base = _workspace_base()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    root = Path(tempfile.mkdtemp(dir=base))
    (run_dir / "workspace-root").write_text(str(root), encoding="utf-8")  # for the owner and a later measurement
    workspace = root / "workspace"
    result = {"binding": run_binding, "status": "unverified", "reason": "runner_not_completed", "complete": False}
    at = SimpleNamespace(phase="setup")
    with _settled(run_dir, result, root, config, at):
        _copy_snapshot(source, workspace, manifest)
        _write_inputs(workspace, task["fixtures"], "inputs")
        inputs = _control_files(workspace)
        at.phase = "solver"
        solver = _call("solver", workspace, _solver_prompt(task), SOLVER_SCHEMA, run_dir / "solver", config, ledger,
                       private)
        result["solver"] = solver
        answer = _project_references(solver.get("result") or {})
        at.phase = "solver_inventory"
        try:
            after, leftover = _save_changes(source, workspace, run_dir, manifest["files"]), None
        except WorkspaceLeftover as error:
            # What the solver left keeps its workspace from being taken stock of. That is the solver's
            # doing and a verdict on its run: no leftover buys a run without one, and another try.
            after, leftover = {}, str(error)
        # Only tasks that are not modify tasks use this. Test files they add are
        # removed before judging instead (declared artifacts stay deliverables).
        source_changed = any(classify(name) != "test" and after.get(name) != value
                             for name, value in manifest["files"].items()) or any(
            name not in manifest["files"] and classify(name) in {"source", "dependency"} for name in after)
        # The frozen grader still proves meaningful new behavior. This minimum
        # requirement excludes no-op, tests-only and outputs-only submissions.
        implementation_changed = any(
            classify(name) in {"source", "dependency"} and Path(name).name not in {"pytest.ini", "tox.ini"}
            and manifest["files"].get(name) != after.get(name)
            for name in set(manifest["files"]) | set(after))
        if solver.get("status") != "completed" or solver.get("cleanup", {}).get("state") != "released":
            result.update(status="unverified", reason="solver_execution_unavailable")
        elif leftover is not None:
            result.update(status="failed", reason="workspace_leftover",
                          detail="The solver left its workspace in a state that cannot be graded: " + leftover)
        elif _agent_controls(workspace) != inputs:
            # Changed, added, unreadable or linked control entries: the solver's fault.
            result.update(status="failed", reason="task_inputs_changed")
        elif answer.get("status") == "blocked":
            result.update(status="blocked", reason="task_environment_unavailable")
        elif task["type"] == "modify" and not implementation_changed:
            result.update(status="failed", reason="implementation_change_required")
        elif source_changed and task["type"] != "modify":
            result.update(status="failed", reason="unexpected_source_edit")
        elif not _safe_references(workspace, answer) or (task["type"] == "understand" and not answer.get("source_references")):
            result.update(status="failed", reason="invalid_task_evidence", detail=_evidence_fault(workspace, answer, task))
        else:
            try:
                _judge(task, answer, workspace, run_dir, config, ledger, manifest, source, after, result, at, private)
            except WorkspaceLeftover as error:
                # Before the checks could run: an existing test that cannot be put back where the solver
                # made a link or a directory of it, a control directory it closed.
                result.update(status="failed", reason="workspace_leftover",
                              detail="The solver left its workspace in a state that cannot be graded: " + str(error))
        result["complete"] = True
    return _read_sealed(record_path)


def _judge(task, answer, workspace, run_dir, config, ledger, manifest, source, after, result, at, private):
    """The judge's half of a task run, on a solution the solver's half accepted: put back the
    frozen tests, write the hidden checks, grade, and set ``result`` from the judge's evidence."""
    hidden_checks = task["checks"]
    tests_changed = any(classify(name) == "test" and after.get(name) != value
                        for name, value in manifest["files"].items())
    new_tests = sorted(name for name in after if name not in manifest["files"] and classify(name) == "test")
    if tests_changed:
        result["tests_restored"] = _restore_tests(source, workspace, manifest["files"], after)
    declared = set(answer.get("artifacts", []))
    removable = [name for name in new_tests if name not in declared] if task["type"] != "modify" else []
    if removable:
        result["tests_removed"] = _remove_new_tests(workspace, removable, after)
    artifacts = _artifact_hashes(workspace, answer)
    if artifacts is None:
        raise ValueError("A declared artifact became unreadable before judging")
    try:
        _write_inputs(workspace, hidden_checks, "checks")
        _write_inputs(workspace, [{"path": "acceptance.py", "content": _acceptance_launcher()}], "runner")
    except PermissionError:
        # The tool made this directory and wrote the task's inputs into it before the solver ran.
        raise WorkspaceLeftover("the checks cannot be written into .task-effort: its permissions were taken "
                                "away") from None
    hidden = _control_files(workspace)
    at.phase = "judge"
    solved = sorted(name for name in set(manifest["files"]) | set(after) if manifest["files"].get(name) != after.get(name))
    judge = _grade(task, answer, workspace, run_dir / "judge", config, ledger, private,
                   {"changed_files": solved, "tests_restored": result.get("tests_restored", [])})
    result["judge"] = judge
    verdict = judge.get("result") or {}
    at.phase = "judge_inventory"
    checks = verdict.get("checks", [])
    # A program that runs the checks edits nothing and reads the launcher's own words. Where it says
    # that a check's code started and did not pass, that is the run on record: what the solution's
    # own code changed, removed or closed in the workspace while the check ran does not undo it.
    programmatic = judge.get("grading") == "programmatic"
    failed_check = (programmatic and verdict.get("status") == "failed"
                    and any(item.get("passed") is not True for item in checks))
    left = closed = None  # what was left while the checks ran, where it keeps the tool from looking
    try:
        try:
            judged_files = _task_files(workspace, manifest["files"], source)
        except WorkspaceLeftover as error:
            # Left while the checks ran or by the judge's session: the workspace is no longer the solver's.
            judged_files, left = None, "After grading the workspace cannot be taken stock of: " + str(error)
        controls = _agent_controls(workspace)
        if controls is None and programmatic:
            raise PermissionError  # closed or made unsafe while a program ran the checks: the workspace's own doing
        changed = (judged_files is None or any(judged_files.get(name) != value for name, value in after.items())
                   or any(name not in after and classify(name) in {"source", "test", "dependency"} for name in judged_files)
                   or controls != hidden or _artifact_hashes(workspace, answer) != artifacts)
        runs = "failed" if failed_check else _check_runs(judge, hidden_checks, workspace) if not changed else "unconfirmed"
    except PermissionError:
        # The control directory was closed while the checks ran (by the solution's own code under a
        # check): the launcher and the artifacts cannot be looked at any more.
        changed, runs = True, "failed" if failed_check else "unconfirmed"
        closed = ("after grading .task-effort cannot be looked at as the directory the tool made: its permissions "
                  "were taken away, or it was replaced, while the checks ran")
    if closed is not None and not failed_check:
        # No run of a check on record that could decide, and the workspace's own doing: not completed.
        result.update(status="failed", reason="workspace_leftover",
                      detail="The workspace was left in a state that cannot be graded: " + closed)
        return
    if programmatic and verdict.get("status") == "blocked" and runs == "failed":
        # The program that ran the checks read the launcher's own words: the check's code never
        # started (an interpreter that cannot run ends with an exit code like any other). Its
        # reading stands; an exit code alone decides only where nothing better is on record.
        runs = "unstarted"
    done = judge.get("status") == "completed" and judge.get("cleanup", {}).get("state") == "released"
    passes = (verdict.get("status") == "passed" and all(item.get("passed") is True for item in checks)
              and verdict.get("source_references_valid") is True and verdict.get("artifacts_valid") is True)
    # The verdict is taken from evidence wherever there is evidence: a check's run through the
    # launcher, on the grader's record, decides. A run that passed needs a grader that does not fail
    # the result; a check that ran and did not pass is a failure of the solution whatever the
    # grader then says, so no word of a grader turns a real failure into a run without a verdict.
    if not done and runs != "failed":
        result.update(status="unverified", reason="judge_execution_unavailable")
    elif changed and not (programmatic and runs == "failed"):
        # A grader that edits the solution, its artifacts or the hidden
        # checks leaves the task ungraded; it shows nothing of the solver.
        result.update(status="unverified", reason="judge_changed_solution")
    elif runs == "failed":
        # A check ran and did not pass, and no run of it passed: the grader failed the run too
        # (acceptance_checks_failed), answered blocked or did not come to its end (the same word),
        # or passed it against its own run (acceptance_command_failed).
        result.update(status="failed", reason="acceptance_command_failed" if done and passes else "acceptance_checks_failed")
    elif verdict.get("status") == "blocked":
        # A grader that reached no decision: with every check passed on its record the run is
        # completed; with no run that decides (none on record, or a check that could not be
        # started) it stays without a verdict.
        result.update(**({"status": "passed", "reason": "independent_checks_passed"} if runs == "passed"
                         else {"status": "blocked", "reason": "task_environment_unavailable"}))
    elif not passes:
        # The grader failed the run. With every check passed on its record the failure is its own
        # finding (the rubric, a cited source, a declared artifact) and stands: it ran the checks
        # and held the result against the task. Without a run on record its word is no evidence.
        result.update(**({"status": "failed", "reason": "grader_failed_run"} if runs == "passed"
                         else {"status": "unverified", "reason": "acceptance_evidence_unconfirmed"}))
    elif verdict.get("blocker") == "none" and checks and runs == "passed":
        result.update(status="passed", reason="independent_checks_passed")
    else:
        # The judge passed every check, but its recorded commands cannot
        # prove the frozen launcher ran each one (a cd/timeout/pipe wrapper,
        # an activated venv, or more commands than the bounded record).
        # That is missing evidence, never an observed task failure.
        result.update(status="unverified", reason="acceptance_evidence_unconfirmed")
    if left is not None and result["reason"] not in {"acceptance_checks_failed", "acceptance_command_failed"}:
        result["detail"] = left  # a failed check speaks for itself; anything else says what kept the tool from looking


@contextmanager
def _settled(run_dir, result, root, config, at):
    """However a task run ends: a fault confined to the workspace leaves the run unverified, the
    record is saved with the paid receipts, and the disposable workspace goes."""
    record_path, workspace = run_dir / "record.json", root / "workspace"
    try:
        yield
    except BenchmarkIntegrityError as error:
        _save(run_dir / "execution-error.json", {"error_type": type(error).__name__,
              "message": str(error), "phase": at.phase})
        raise
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        # A workspace fault (an escaping venv link, an inventory limit, a
        # supervisor deadline, a programmatic check setup error) is recorded
        # with the paid receipts; the other runs of the side keep their evidence.
        _save(run_dir / "execution-error.json", {"error_type": type(error).__name__,
              "message": str(error), "phase": at.phase})
        for role in ("solver", "judge"):
            saved = run_dir / role / "run.json"
            if role not in result and saved.is_file():
                try:
                    result[role] = _read(saved)
                except (ValueError, OSError):
                    pass
        result.update(status="unverified", reason=_RUN_FAULTS[at.phase], complete=True)
    finally:
        try:
            released = _released_calls(run_dir)
        except (ValueError, OSError):
            released = False
        # The tokens of the run's calls by category, and the cost a runner named (token_categories).
        reported = {}
        for role in ("solver", "judge"):
            if isinstance(result.get(role), dict):
                try:
                    reported[role] = token_categories(run_dir / role, result[role])
                except OSError:
                    reported[role] = (None, None)
        result["tokens"] = {role: found[0] for role, found in reported.items()}
        # What a runner said of its session's tool calls beside the commands (tool_calls): part of the
        # evidence of whether the session could work at all.
        tools = {role: tool_calls(run_dir / role) for role in ("solver", "judge") if isinstance(result.get(role), dict)}
        if any(tools.values()):
            result["tools"] = {role: found for role, found in tools.items() if found}
        if any(found[1] is not None for found in reported.values()):
            result["cost_usd"] = {role: found[1] for role, found in reported.items() if found[1] is not None}
        # Save before deleting: a workspace that resists removal (read-only
        # caches) must never cost the paid observation its record.
        result["workspace_retained"] = workspace.exists()
        _save(record_path, _seal(result))
        if not config["keep_workspaces"] and released and _remove_tree(root) and result["workspace_retained"]:
            result["workspace_retained"] = False
            _save(record_path, _seal(result))


def _workspace_base():
    """Where task runs work: outside the evidence tree, so no relative path from a task reaches
    suite.json or other runs' records, and outside the temporary directories agents may write."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nanolize" / "task-workspaces"


def _recorded_root(run_dir):
    """The workspace root a run recorded, if it is one of ours."""
    try:
        root = Path((run_dir / "workspace-root").read_text(encoding="utf-8"))
    except OSError:
        return None
    return root if root.parent == _workspace_base() else None


def _remove_tree(path):
    """Best-effort removal of a disposable tree; True when nothing remains."""
    def writable(_function, name, _error):
        try:
            os.chmod(os.path.dirname(name), 0o700)
            if os.path.isdir(name) and not os.path.islink(name):
                os.chmod(name, 0o700)
                shutil.rmtree(name, ignore_errors=True)
            else:
                os.unlink(name)
        except OSError:
            pass
    handler = {"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}
    try:
        shutil.rmtree(path, **handler)
    except OSError:
        pass
    return not os.path.lexists(path)


def _released_calls(directory):
    for role in ("solver", "judge"):
        path = Path(directory) / role
        if path.exists():
            receipt = path / "run.json"
            if not receipt.exists() or _read(receipt).get("cleanup", {}).get("state") != "released":
                return False
    return True


def _settle_interrupted(directory, ledger, roles=("solver", "judge")):
    """Meter an interrupted slot's calls; False while a leased process may run.

    A killed coordinator leaves no released receipt. Once every process the
    call leased has exited, its receipt is recovered and metered, so the slot
    can be re-run instead of blocking resumption forever.
    """
    for role in roles:
        path = Path(directory) / role
        if not path.exists():
            continue
        receipt = effort_runner.recover_receipt(path)
        if receipt is None:
            return False
        _meter_call(path, role, receipt, ledger)
    return True


def _design_prompt(task_types, count, scope_note=None):
    """The prompt of the examiner that designs a study's tasks: its instructions, then on the last
    line the payload with what was asked for and the owner's scope note, if any."""
    return (prompts.render("examiner.prompt", count=str(count), task_types=", ".join(task_types)) + "\n"
            + json.dumps({"tasks": count, "task_types": list(task_types), "scope_note": scope_note}, ensure_ascii=False))

