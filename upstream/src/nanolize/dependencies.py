# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directories an install left outside the tree, lent wherever a check runs.

An ecosystem's install leaves a directory beside the source that the code needs when it runs
(ecosystems: ``dependency_directories``; Node's ``node_modules``). A commit holds none of it, so
a tree made from a commit has none: a worktree of the original or of a candidate, a private copy
a check runs in, an export a knockout or a measurement makes, the tree of a scope baseline, a
trial's copy. A check that needs the directory fails in every one of them, on the original too.

Where the install lies in a prepared test environment (its receipt lists ``dependencies``), the
manifest says so in ``dependency_directories`` (FIELD), each entry ``{"path", "directory"}``:
``path`` is where the directory stands in a tree, relative to its root, and its last part is a
name an ecosystem's install leaves; ``directory`` is the absolute directory that holds the
content. Every check then finds the content at that path of the tree it runs in, whatever tree
that is:

- the manifest's own checks carry the entries (ON_CHECK: capability_verification._all_checks),
  and a job tells them to every other check it runs (check_sandbox.told), on a node too;
- where a check runs (check_sandbox.confine) the directory is mounted over the path, for reading:
  it stands at its own place in the tree, so a relative link inside it (a workspace's
  ``node_modules/pkg -> ../packages/pkg``) leads into the tree the check runs in, a candidate's
  or a knocked-out export's, never into the original's. It is never a link from outside. What a
  tool writes below it as it runs (SCRATCH) goes to a directory of the check's own, which is
  empty when the check starts and goes when it has ended: no check finds what another left
  there, nor what the install holds there, and nothing a check writes reaches the environment;
- on a machine without a sandbox program nothing can be mounted: the content is copied to the
  path for as long as a check runs there, and taken away after the last of them (copied);
- a session of one of nanolize's own runners (an author, a test designer, a reviewer) finds
  the same directories at the same paths of its workspace, for reading (for_sessions, read by
  runners._claude_session.sandbox): what it runs there resolves what a check will, and a
  relative link in the directory leads to the session's own files.

Three rules keep a lent directory from standing in for what a check is to judge:

- **Only an environment's own directory is lent** (environment): the directory lies in a prepared
  test environment and that environment's receipt lists the entry. A manifest cannot have the
  account's home directory, or any other place of the machine, shown or copied into a tree.
- **Nothing in it leads to the original's code** (read): every link in the directory stays inside
  it or is a relative link that goes out of it once and ends inside the tree it stands in. Its
  way is followed part by part, as the kernel follows it: an absolute link, one that leaves the
  tree, one whose way passes through another link of a lent directory, and one that leaves the
  directory and comes back into it refuse the lending, and so does a real directory in it that
  is one of the project's own packages in the project's own version (an install that copied a
  workspace package instead of linking it). A check of a candidate would otherwise run the
  original's package where the author's is judged. A package of one of the project's names in
  another version is the registry's release of another moment (``react-16-8``, which the tests
  run against; ``pretty-format/node_modules/react-is``, which a dependency needs): it is lent,
  a baseline's record says how many there are (observed), and an authored file that reaches for
  one is told at the comparison (own_releases).
- **Every tree runs with the same install**: where a tree has a directory of its own at the path
  (a recipe built one), the lent one is mounted over it, so the original and a candidate never
  run with two installs under one record. Where nothing can be mounted, such a check is not
  started, and says why.

A path whose directory the tree does not hold is left out (a candidate that has no such
package). Nothing here is written into the directory that is lent.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath

from . import ecosystems

FIELD = "dependency_directories"  # in a manifest: [{"path", "directory"}]
ON_CHECK = "dependencies"  # on a check as it runs, and in what a job tells its checks (check_sandbox.TOLD)
# In the environment of a runner of nanolize's own: the entries its job's checks are lent, one JSON array of
# [path, directory] (for_sessions). Its sessions find them at those paths of their workspace.
SESSION = "NANOLIZE_SESSION_DEPENDENCIES"
MAX = 64  # entries of one manifest: a workspace has one for each package that got a directory of its own
# Below a lent directory: where tools keep what they write as they run. A directory of one of these names that
# the install holds is the check's own while it runs, and empty when it starts: what the install or an earlier
# run left there is not the check's. Each name is one a tool has in its own code, not a project's choice:
# .vite is Vite's cache directory where a configuration names none, and .vite-temp is where Vite writes a
# TypeScript configuration it bundled before it loads it (no option moves it; without it a project whose
# vitest.config.ts is TypeScript runs no test); .vitest is vitest's own cache of its earlier versions and
# .vitest-cache its cache of transformed modules in the later ones; .cache is where find-cache-dir sends a
# tool that asks it (babel-loader, eslint and others).
SCRATCH = (".vite", ".vite-temp", ".vitest", ".vitest-cache", ".cache")
# What an install writes of the tree it left, the first that is there: its digest tells one install from another.
RECORDS = (".package-lock.json", ".yarn-integrity", ".modules.yaml")
RECEIPT, PROJECT = "nanolize-environment.json", "project"  # of a prepared environment: its receipt, the manifests it installed from
MAX_ENTRIES = 3_000_000  # entries of one lent directory that are read for its links; a larger one is not lent
MAX_RELEASES = 500  # releases of the project's own packages that one reading of a directory lists; the rest are counted
MAX_RELEASES_RECORDED = 32  # of them that a baseline's record names
MAX_MANIFEST_BYTES = 1024 * 1024  # of a package.json that is read for its name
_COPIES, _COPYING = {}, threading.Lock()  # path in a tree -> the checks that run with the copy there (copied)
_READ, _READING = {}, threading.Lock()  # (directory, path) -> what was read of it, for as long as it is as it was


class Refused(PermissionError):
    """A directory is not lent to a check, with why: the check is not started, as one whose command
    cannot be launched is not (check_sandbox), on the original and on a candidate alike."""

    def __init__(self, message):
        super().__init__(errno.EPERM, message)


def _entry(value):
    """``(path, directory)`` of one entry, written as an object or as a pair, or None for anything
    that is none: the path is relative, written as it is, without ``..`` and without a part of
    Git's own store, and ends in a name an ecosystem's install leaves; the directory is absolute,
    written as it is, and not the top."""
    if isinstance(value, dict):
        path, directory = value.get("path"), value.get("directory")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        path, directory = value
    else:
        return None
    if not (isinstance(path, str) and isinstance(directory, str) and path and directory and "\x00" not in path + directory):
        return None
    parts = PurePosixPath(path).parts
    if (PurePosixPath(path).is_absolute() or {"..", ".git"} & set(parts) or PurePosixPath(path).as_posix() != path
            or parts[-1] not in ecosystems.dependency_directories() or not os.path.isabs(directory)
            or os.path.normpath(directory) != directory or directory == os.sep):
        return None
    return path, directory


def entries(value):
    """The entries a check carries or a job tells (``value``), as ``(path, directory)``, one for a
    path (the first that names it); what is no entry is left out, since the manifest's own are
    checked where it is planned (listed)."""
    found = {}
    for entry in map(_entry, value if isinstance(value, (list, tuple)) else ()):
        if entry is not None:
            found.setdefault(entry[0], entry)
    return list(found.values())


def environment(path, directory):
    """The prepared test environment that the entry ``(path, directory)`` is of, as its directory,
    or None. An environment keeps the manifests it installed from in its own ``project``
    directory and the install at the same paths below it, so the place is given by the entry
    itself and nothing is searched: ``directory`` is ``<environment>/project/<path>``. The
    environment's receipt (RECEIPT) says that it is a prepared test environment that is ready,
    names that ``project`` directory as its own (``project_dir``), and lists the entry among its
    ``dependencies``. Nothing else is lent: a manifest names places of the machine, and without
    this one could name any; a receipt somewhere above a directory makes nothing lendable.

    What this does not keep out: whoever can write a whole environment of this form (the receipt,
    the ``project`` directory and the directory in it) and have a manifest name it can have that
    directory lent. Its content is still read for what stands in for a tree's code (read), and
    what a sandbox hides is never lent."""
    place, parts = Path(directory), PurePosixPath(path).parts
    if place.parts[-len(parts):] != parts or len(place.parts) <= len(parts) + 1:
        return None
    project = Path(*place.parts[:-len(parts)])
    home, receipt = project.parent, project.parent / RECEIPT
    if project.name != PROJECT:
        return None
    try:
        if not receipt.is_file() or receipt.is_symlink() or receipt.stat().st_size > 16 * 1024 * 1024:
            return None
        told = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    listed = told.get("dependencies") if isinstance(told, dict) else None
    if (not isinstance(listed, list) or told.get("operation") != "test_environment" or told.get("status") != "ready"
            or told.get("project_dir") != str(project) or not any(_entry(item) == (path, directory) for item in listed)):
        return None
    return home


def _named(manifest):
    """``(name, version)`` as a package.json states them, each a string or None."""
    try:
        if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > MAX_MANIFEST_BYTES:
            return None, None
        stated = json.loads(manifest.read_text(encoding="utf-8"))
        name, version = stated.get("name"), stated.get("version")
    except (OSError, ValueError, AttributeError):
        return None, None
    return (name if isinstance(name, str) and name else None), (version if isinstance(version, str) and version else None)


def _name(manifest):
    """The ``name`` a package.json states, or None."""
    return _named(manifest)[0]


def own_packages(top):
    """The project's own packages, by the package.json files below ``top`` (the copy of the
    manifests an environment installed from, or a repository), outside every directory an
    install leaves and Git's store: the root's and each workspace's. ``{name: the versions those
    files state for it}``, a version None where a file states none (a private package)."""
    skipped, found, pending = {*ecosystems.dependency_directories(), ".git"}, {}, [Path(top)]
    while pending:
        place = pending.pop()
        try:
            listed = list(os.scandir(place))
        except OSError:
            continue
        for item in listed:
            if item.is_dir(follow_symlinks=False):
                if item.name not in skipped:
                    pending.append(Path(item.path))
            elif item.name == "package.json":
                name, version = _named(Path(item.path))
                if name:
                    found.setdefault(name, set()).add(version)
    return {name: frozenset(versions) for name, versions in found.items()}


def read(path, directory, own=(), beside=()):
    """What a lent directory holds that could stand in for the code a check is to judge:
    ``{"entries": how many were read, "links": how many of them are links, "refused": [{"entry",
    "why"}]}``, read once for a directory as it is (its own time and what is asked of it).
    ``beside``: the other entries lent with this one, as ``(path, directory)``.

    A link is followed the way the kernel follows it, part by part, from the directory it lies
    in, with the lent directories standing at their paths of a tree. ``refused`` lists, at most
    ten: a link whose text is an absolute path (``absolute_link``); a relative link whose way
    leaves that tree (``link_leaves_the_tree``); one whose way passes, before its last part,
    through another link of a lent directory, this one or one beside it (``link_through_link``:
    where that one leads decides where this one goes, which the text alone does not show;
    ``up -> ..`` and ``out -> up/../../elsewhere`` leave the tree together); one whose way has
    left this directory and comes into it again (``link_comes_back``: what lies in the directory
    is reached from inside it, and ``up -> ..`` with ``back -> ../node_modules/up/../elsewhere``
    is the same pair written the other way round); a real directory that is a package (it stands
    directly in a ``node_modules`` directory or in a scope of one) and whose package.json states
    the name and the version of one of ``own``, the project's own packages (own_packages),
    whatever the directory is called (``own_package``: an install that copied a workspace
    package: a check would import the original's copy whatever the tree holds); and ``not_read``
    where the directory cannot be listed or holds more than MAX_ENTRIES. A relative link that
    stays in the directory, or goes out of it once and ends inside the tree (a workspace's link
    to its package, a package's link into the install of the workspace's root), is as it should
    be.

    Refused as well is whatever stands under the name of one of the project's own packages at
    the top of the directory at the tree's root and is not the workspace's own link into the
    tree (``shadows_own_package``): a real directory there, whatever its package.json names (a
    release, another package installed under that name), and a link that ends inside the
    directory (a package manager's store). Every file of the tree that imports the name gets
    it, the checks of the original and of each candidate alike, whatever the tree's own package
    holds.

    ``releases`` lists the other directories of that kind, at most MAX_RELEASES of
    ``releases_total``, each ``{"entry", "name", "version"}``: a package of one of the project's
    own names in another version than the project states for it. That is no copy of the
    workspace's package. It is the registry's release of another moment, which the lock file
    installs under another name (``react-16-8``, for the tests that run against it) or below a
    package that needs it (``pretty-format/node_modules/react-is``), and it is lent with the
    rest. Where ``own`` gives names alone (no mapping to versions), nothing tells a release from
    a copy, and each is a copy."""
    top = Path(directory)
    versions = own if isinstance(own, dict) else None
    own = frozenset((name, frozenset(stated)) for name, stated in own.items()) if versions is not None else frozenset(own)
    names = frozenset(versions) if versions is not None else own
    base = PurePosixPath(path).parts
    others = tuple((PurePosixPath(other).parts, Path(where)) for other, where in beside if other != path)
    try:
        stamp = (os.stat(top).st_mtime_ns, os.stat(top).st_ino)
    except OSError:
        return {"entries": 0, "links": 0, "refused": [{"entry": ".", "why": "not_read"}], "releases": [],
                "releases_total": 0}
    stamps = []
    # A link of a directory beside this one decides too, by where that one stands and by what it holds: read
    # again when either is another.
    for parts, where in others:
        try:
            stamps.append((parts, str(where), os.stat(where).st_mtime_ns, os.stat(where).st_ino))
        except OSError:
            stamps.append((parts, str(where), None, None))
    key, valid = (path, directory), (stamp, own, tuple(sorted(stamps, key=repr)))  # whatever order they are told in
    with _READING:
        kept = _READ.get(key)
        if kept is not None and kept[0] == valid:
            return kept[1]
    installs = set(ecosystems.dependency_directories())
    counted, links, refused, releases, pending = 0, 0, [], [], [()]

    def package(here):
        """Whether the directory at ``here`` (its parts below the top) is where an install puts a package:
        directly in a directory an install leaves (the top is one), or in a scope (``@scope``) of one."""
        above = here[:-1]
        if above and above[-1].startswith("@"):
            above = above[:-1]
        return not above or above[-1] in installs

    def link_at(place):
        """Whether ``place`` (its parts from a tree's root) is a link of a lent directory, this one or one
        beside it: what stands there in a tree is what the directory holds there."""
        for parts, where in ((base, top), *others):
            if len(place) > len(parts) and tuple(place[:len(parts)]) == parts:
                return os.path.islink(where.joinpath(*place[len(parts):]))
        return False

    def way(parts, text):
        """Why the relative link with the text ``text``, in the directory at ``parts`` below the top, is not
        as it should be, or None. Its way is walked part by part from the tree's root: no part that is
        walked through is a link (that one is refused here), so each place is the one the kernel reaches."""
        place, left = [*base, *parts], False
        steps = [step for step in text.split("/") if step not in ("", ".")]
        for index, step in enumerate(steps):
            if step == os.pardir:
                if not place:
                    return "link_leaves_the_tree"
                place.pop()
            else:
                place.append(step)
                if index < len(steps) - 1 and link_at(place):
                    return "link_through_link"
            if tuple(place[:len(base)]) != base:
                left = True
            elif left:
                return "link_comes_back"
        return None
    while pending and counted <= MAX_ENTRIES:
        parts = pending.pop()
        try:
            listed = list(os.scandir(top.joinpath(*parts)))
        except OSError:
            refused.append({"entry": "/".join(parts) or ".", "why": "not_read"})
            continue
        for item in listed:
            counted += 1
            here = (*parts, item.name)
            if item.is_symlink():
                links += 1
                try:
                    text = os.readlink(item.path)
                except OSError:
                    text = os.sep  # unreadable: nothing says that it stays
                why = "absolute_link" if os.path.isabs(text) else way(parts, text)
                if why:
                    refused.append({"entry": "/".join(here), "why": why})
            elif item.is_dir(follow_symlinks=False):
                if names and package(here):
                    name, version = _named(Path(item.path) / "package.json")
                    if name in names:
                        if versions is None or version in versions[name]:
                            refused.append({"entry": "/".join(here), "why": "own_package"})
                        elif len(base) == 1 and here == tuple(name.split("/")):
                            # Another version under the package's own name, at the top of the directory at the
                            # tree's root: where an import of that name looks first, from every file of the tree.
                            refused.append({"entry": "/".join(here), "why": "shadows_own_package"})
                        else:
                            releases.append({"entry": "/".join(here), "name": name, "version": version})
                pending.append(here)
    if counted > MAX_ENTRIES:
        refused.append({"entry": ".", "why": "not_read"})
    if len(base) == 1:
        # What stands at the name of one of the project's own packages, at the top of the directory at the
        # tree's root: there every file of the tree finds the package it imports by that name. The place
        # decides, not what stands there says of itself: the workspace's own link into the tree is as it
        # should be, and anything else is in the tree's package's place (a real directory, whatever its
        # package.json names; a link that ends inside the directory, as a package manager's store is linked).
        told = {item["entry"] for item in refused}
        for name in sorted(names):
            parts, where = tuple(name.split("/")), None
            place = top.joinpath(*parts)
            if name in told:
                continue
            if os.path.islink(place):
                try:
                    text = os.readlink(place)
                except OSError:
                    continue
                if os.path.isabs(text):
                    continue  # told above, as a link to an absolute path
                where = [*base, *parts[:-1]]
                for step in text.split("/"):
                    if step == os.pardir:
                        del where[-1:]
                    elif step not in ("", "."):
                        where.append(step)
                if tuple(where[:len(base)]) != base:
                    continue  # out of the directory, into the tree: the workspace's package
            elif not os.path.isdir(place):
                continue
            refused.append({"entry": name, "why": "shadows_own_package"})
        shadowing = {item["entry"] for item in refused if item["why"] == "shadows_own_package"}
        releases = [item for item in releases if item["entry"] not in shadowing]
    releases.sort(key=lambda item: item["entry"])
    result = {"entries": counted, "links": links, "refused": refused[:10], "releases": releases[:MAX_RELEASES],
              "releases_total": len(releases)}
    if _settled([stamp[0], *(moment for *_, moment, _ in stamps)]):
        # Kept only of directories whose times have moved on (_settled): one that changed a moment ago could
        # change again without its time saying so.
        with _READING:
            _READ[key] = (valid, result)
    return result


_WHY = {"absolute_link": "is a link to an absolute path", "link_leaves_the_tree": "is a link that leads out of the tree",
        "link_through_link": "is a link whose way passes through another link",
        "link_comes_back": "is a link whose way leaves the directory and comes back into it",
        "own_package": "is a copy of one of the project's own packages (its name and its version)",
        "shadows_own_package": "stands under the name of one of the project's own packages and is not the workspace's "
                               "link into the tree, so every import of that name finds it before the tree's package",
        "not_read": "could not be read whole"}


KEPT = "nanolize-lent.json"  # beside an environment's receipt: what was read of its directories (reading)
MAX_KEPT_BYTES = 16 * 1024 * 1024  # of that file; a larger one is not believed
# How old the time of a directory (or of a file) must be before what was read of it is kept. A file system
# counts a directory's time in steps (whole seconds on a shared one): an entry that is added within the step of
# the last change leaves the time as it was, and a reading made within that step would be believed of a
# directory that has changed since. Seconds: more than such a step, and what two machines' clocks may differ by.
SETTLED = 3.0
READING = 3  # of what read looks for and how it says it: a record under another number is read again
_KEPT_READ = {}  # environment -> (what its record holds for, {path: what was read of the directory there})


def _stamp(place):
    """What a file or a directory is now, for a record that holds while it is that: [time, inode, size]."""
    try:
        found = os.stat(place)
    except OSError:
        return None
    return [found.st_mtime_ns, found.st_ino, found.st_size]


def _settled(times):
    """Whether what is read now of things whose times are ``times`` (nanoseconds; None for one that is
    not there) may be kept: each time is SETTLED seconds away from now, so a change after this
    moment moves it. A time that lies ahead of now by that much is at rest as well (an install
    unpacked with its archive's times, a clock that was wrong when it was made): a change brings
    it back to the present. Kept from the present are only the seconds around it, where a change
    could leave the time as it is; without this an install whose time lay ahead was never at
    rest, and every reading of it walked it again."""
    now = time.time_ns()
    return all(moment is None or abs(now - moment) >= SETTLED * 1e9 for moment in times)


def _is_reading(value):
    """Whether ``value`` has the form of what read returns: what a kept record must hold to be believed."""
    return (isinstance(value, dict) and all(type(value.get(key)) is int for key in ("entries", "links", "releases_total"))
            and isinstance(value.get("refused"), list) and isinstance(value.get("releases"), list)
            and all(isinstance(item, dict) and isinstance(item.get("entry"), str) and item.get("why") in _WHY
                    for item in value["refused"])
            and all(isinstance(item, dict) and isinstance(item.get("entry"), str) and isinstance(item.get("name"), str)
                    and (item.get("version") is None or isinstance(item["version"], str)) for item in value["releases"]))


def _examined(home, memo):
    """``(own, listed, state)`` of the prepared environment at ``home``, once for a caller's ``memo``:
    the project's own packages by the manifests it installed from (own_packages), the entries its
    receipt lists, and what a reading of its directories holds for: the receipt as it is, those
    packages, each listed directory as it is and what its install recorded of itself (RECORDS)."""
    key = str(home)
    if key not in memo:
        try:
            told = json.loads((home / RECEIPT).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            told = None
        listed = entries(told.get("dependencies") if isinstance(told, dict) else None)
        own = own_packages(home / PROJECT) if (home / PROJECT).is_dir() else {}
        state = {"reading": READING, "receipt": _stamp(home / RECEIPT),
                 "own": sorted([name, sorted("" if version is None else version for version in versions)]
                               for name, versions in own.items()),
                 "directories": sorted([path, directory, _stamp(directory), next(
                     ([name, *(_stamp(os.path.join(directory, name)) or [])] for name in RECORDS
                      if os.path.isfile(os.path.join(directory, name))), None)] for path, directory in listed)}
        memo[key] = (own, listed, state)
    return memo[key]


def reading(path, directory, memo=None):
    """What read says of a directory of a prepared environment, read as the environment gives it:
    against the project's own packages and with every directory its receipt lists standing beside
    it, whichever of them a check is lent. None where the entry is of no prepared environment.

    So what is read depends on the environment alone, and is read once for it: kept in this
    process, and beside the environment's receipt (KEPT) for every other. A check on a compute
    node, a comparison in a new process and a session's sandbox then read one small file, where
    each walked the install again (33 seconds for 87,816 entries on a shared file system). The
    record holds for the state it was made in (_examined): the receipt, the project's packages,
    every listed directory's own time and its install's own record. Anything else is read again,
    and nothing is kept of an environment that changed a moment ago (_settled): its directories'
    times could not yet tell a further change.
    It lies where the install lies, and is as much to be believed: whoever can write the one can
    write the other. A record that cannot be written is no failure: the next process reads again.
    ``memo``: a caller's, for the entries of one call (the state is looked at once for them)."""
    home = environment(path, directory)
    if home is None:
        return None
    own, listed, state = _examined(home, {} if memo is None else memo)
    key = str(home)
    # Kept only of an environment that has come to rest (_settled): its receipt, its directories and what
    # their installs recorded. One that changed a moment ago is read, and not kept.
    rests = _settled([state["receipt"] and state["receipt"][0],
                      *(moment for _, _, stamp, record in state["directories"]
                        for moment in (stamp and stamp[0], record[1] if record and len(record) > 1 else None))])
    with _READING:
        kept = _KEPT_READ.get(key)
        if kept is None or kept[0] != state:
            kept = (state, _saved(home, state) if rests else {})
            if rests:
                _KEPT_READ[key] = kept
        found = kept[1].get(path)
    if found is None:
        found = read(path, directory, own, listed)  # outside the lock: it may take long
        if rests:
            with _READING:
                kept[1][path] = found
                whole = dict(kept[1])  # what is written is this thread's own: another may add a path meanwhile
            try:
                written = home / (KEPT + "." + str(os.getpid()) + "." + str(threading.get_ident()))
                written.write_text(json.dumps({"state": state, "read": whole}, sort_keys=True), encoding="utf-8")
                os.replace(written, home / KEPT)
            except OSError:
                pass
    return found


def _saved(home, state):
    """What the record beside the receipt of the environment ``home`` holds for ``state``: ``{path: what
    was read of the directory there}``, or {} where there is none, it is of another state, it is larger
    than MAX_KEPT_BYTES, or something in it has not the form of a reading."""
    try:
        if (home / KEPT).stat().st_size > MAX_KEPT_BYTES:
            return {}
        saved = json.loads((home / KEPT).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not (isinstance(saved, dict) and saved.get("state") == state and isinstance(saved.get("read"), dict)
            and all(isinstance(path, str) and _is_reading(value) for path, value in saved["read"].items())):
        return {}
    return dict(saved["read"])


def homes(found):
    """The prepared environments that the entries ``found`` are of, as sorted paths."""
    return sorted({str(home) for path, directory in entries(found) if (home := environment(path, directory)) is not None})


def _unlendable(path, directory, memo=None):
    """Why the entry is not lent, as one sentence, or None: it is of no prepared environment, or
    the directory holds what would stand in for the code a check judges (reading; ``memo``: the
    caller's, for the entries of one call)."""
    found = reading(path, directory, memo)
    if found is None:
        return ("The directory " + directory + " is not lent at " + path + ": it lies in no prepared test environment "
                "whose receipt (" + RECEIPT + ") lists it among its dependencies, and nothing else is lent")
    found = found["refused"]
    if found:
        return ("The directory " + directory + " is not lent at " + path + ": " + "; ".join(
            item["entry"] + " " + _WHY[item["why"]] for item in found) + ". A check would run that code and not "
            "the code of the tree it runs in")
    return None


def listed(value, root=None):
    """The manifest's ``dependency_directories``, checked, as sorted ``{"path", "directory"}``.

    No path is named twice or lies below another (that one's content already holds it). With
    ``root`` (a manifest planned on this host) each directory is there, is its own real path (a
    link on the way could lead a mount anywhere), lies outside the repository and not around it
    (the tree a check runs in is a candidate's, and no lent directory may hold the original), is
    of a prepared environment and holds nothing that would stand in for the tree's code
    (_unlendable): what a check would be refused for is refused when the manifest is planned."""
    if value is None:
        return []
    names = " or ".join(ecosystems.dependency_directories())
    if not isinstance(value, list) or len(value) > MAX:
        raise ValueError("Manifest " + FIELD + " must list at most " + str(MAX) + " entries")
    found = []
    for item in value:
        entry = _entry(item) if isinstance(item, dict) and set(item) == {"path", "directory"} else None
        if entry is None:
            raise ValueError("Manifest " + FIELD + " entries are {\"path\", \"directory\"}: a relative path of the tree "
                             "that ends in " + names + ", written without '..', and the absolute directory that "
                             "holds its content, written as it is")
        found.append(entry)
    paths = [PurePosixPath(path) for path, _ in found]
    for index, path in enumerate(paths):
        if any(path == other or path.is_relative_to(other) for other in paths[:index] + paths[index + 1:]):
            raise ValueError("Manifest " + FIELD + " names a path twice, or one below another: " + str(path))
    if root is not None:
        top, memo = Path(root).resolve(), {}
        for path, directory in found:
            place = Path(directory)
            if not place.is_dir() or Path(os.path.realpath(place)) != place:
                raise ValueError("Manifest " + FIELD + " names no directory that is there and is its own real path "
                                 "(no symbolic link on the way to it): " + directory)
            if place.is_relative_to(top) or top.is_relative_to(place):
                raise ValueError("Manifest " + FIELD + " names a directory inside the repository or around it: "
                                 + directory)
            refusal = _unlendable(path, directory, memo)
            if refusal:
                raise ValueError("Manifest " + FIELD + ": " + refusal)
    return [{"path": path, "directory": directory} for path, directory in sorted(found)]


def of_check(check, told=()):
    """The entries that hold for ``check`` where it runs: its own, then what its job tells
    (``told``), one for a path."""
    return entries([*(check.get(ON_CHECK) or ()), *told])


def lendable(root, found, kept=(), mounted=True):
    """Those of the entries ``found`` that stand in the tree ``root``, as ``(place, directory)``.

    Left out, without a word: an entry whose directory is not there, is not its own real path, or
    is, holds or lies in the tree or one of ``kept`` (what a sandbox hides), and one whose place
    has no directory of the tree above it, reached through no link (a candidate without that
    package). Refused (Refused, which keeps the check from starting): a directory that is of no
    prepared environment or holds what would stand in for the tree's code (_unlendable); a
    place that is a link or a file; and, where nothing can be mounted (``mounted`` false), a
    place where the tree has a directory of its own with content: the lent one cannot stand
    over it there, and a check that ran with the tree's own would run with another install than
    the record says."""
    root, lent, found, memo = Path(os.path.realpath(root)), [], list(found), {}
    for path, directory in found:
        source, place = Path(directory), root.joinpath(*PurePosixPath(path).parts)
        try:
            if not source.is_dir() or os.path.realpath(source) != str(source):
                continue
            if any(source == other or source.is_relative_to(other) or other.is_relative_to(source)
                   for other in (root, *map(Path, kept))):
                continue
            if not place.parent.is_dir() or os.path.realpath(place.parent) != str(place.parent):
                continue
            taken = os.path.lexists(place) and (place.is_symlink() or not place.is_dir())
            own = not taken and os.path.lexists(place) and str(place) not in _COPIES and any(place.iterdir())
        except OSError:
            continue
        refusal = _unlendable(path, directory, memo)
        if refusal:
            raise Refused(refusal)
        if taken:
            raise Refused("The directory " + directory + " is not lent at " + path + ": the tree has a link or a "
                          "file there")
        if own and not mounted:
            raise Refused("The directory " + directory + " is not lent at " + path + ": the tree has a directory of "
                          "its own there, and on a machine without a sandbox program nothing can stand over it. "
                          "Remove the tree's own, or take the entry out of the manifest")
        lent.append((place, source))
    return lent


def bindings(lent, own):
    """What is mounted where for the directories ``lent`` (lendable), in the order to mount it:
    ``[(source, place, writable)]``. Each directory at its place, for reading, over whatever the
    tree has there, and over each directory of SCRATCH it holds an empty one of the check's own
    (below ``own``, which goes with the check). The place is made where the tree has none: an
    empty directory, which stays, since a check beside this one may be mounted on it."""
    found = []
    for index, (place, source) in enumerate(lent):
        place.mkdir(exist_ok=True)
        found.append((str(source), str(place), False))
        for name in SCRATCH:
            if (source / name).is_dir() and not (source / name).is_symlink():
                scratch = Path(own) / "lent" / str(index) / name
                scratch.mkdir(parents=True, exist_ok=True)
                found.append((str(scratch), str(place / name), True))
    return found


def mounts(lent, own):
    """The mounts of a sandbox program that put each directory of ``lent`` at its place (bindings),
    as its arguments."""
    binds = []
    for source, place, writable in bindings(lent, own):
        binds += ["--bind" if writable else "--ro-bind", source, place]
    return binds


def copied(root, found, kept=()):
    """Where no sandbox program can mount anything: the content of each entry of ``found`` that
    stands in the tree ``root`` (lendable, with what a sandbox would hide as ``kept``) is copied to
    its place, and the function that is returned (``copies``: how many stand there for this
    check) takes it away again when the last check that runs with it there has ended. A copy and not a link: a link from outside would lead a
    relative link inside the directory out of the tree. Never a hard link either: a check that
    rewrites a file would rewrite the install's. Each directory of SCRATCH is empty in the copy,
    as it is where the directory is mounted: what the install holds there is shown to no check.
    A copy that fails is taken away at once and the failure is raised: a part of an install left
    in the tree would be taken for the tree's own."""
    taken = []
    with _COPYING:
        try:
            for place, source in lendable(root, found, kept, mounted=False):
                key = str(place)
                if key not in _COPIES:
                    try:
                        place.mkdir(exist_ok=True)
                        cloned = subprocess.run(["cp", "-a", "--reflink=auto", str(source) + "/.", key],
                                                capture_output=True, check=False)
                        if cloned.returncode:
                            shutil.rmtree(key, ignore_errors=True)
                            shutil.copytree(source, place, symlinks=True)
                        for name in SCRATCH:  # as where it is mounted: what the install holds there is not shown
                            if (place / name).is_dir() and not (place / name).is_symlink():
                                shutil.rmtree(place / name)
                                (place / name).mkdir()
                    except BaseException:
                        shutil.rmtree(key, ignore_errors=True)
                        raise
                _COPIES[key] = _COPIES.get(key, 0) + 1
                taken.append(key)
        except BaseException:
            _release(taken)
            raise

    def done():
        with _COPYING:
            _release(taken)
    done.copies = len(taken)  # how many directories stand in the tree as copies for this check
    return done


def _release(taken):
    for key in taken:
        _COPIES[key] -= 1
        if not _COPIES[key]:
            del _COPIES[key]
            shutil.rmtree(key, ignore_errors=True)


def for_sessions():
    """What a runner of nanolize's own is told of the directories its job's checks are lent, as a
    variable of its environment (SESSION), or {} where the job that runs in this context lends
    none: the entries its checks are told (check_sandbox). The runner's sessions then find each
    directory at its path of their workspace (told)."""
    from . import check_sandbox
    found = (check_sandbox._now() or {}).get(ON_CHECK) or ()
    return {SESSION: json.dumps([list(entry) for entry in found])} if found else {}


def told(environment=None):
    """The entries a runner was told (SESSION in ``environment``, this process's when None), as
    ``(path, directory)``; [] where it was told none or something that is no list of entries."""
    try:
        return entries(json.loads((os.environ if environment is None else environment).get(SESSION) or "[]"))
    except (ValueError, RecursionError):
        return []


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def observed(checks):
    """What a baseline records of the directories its ``checks`` are lent, each once: the entry,
    how many names the directory holds at its top with their digest, the digest of what the
    install wrote of the tree it left (RECORDS: what it resolved, package by package), where it
    wrote one, and what was read of its links (read: how many entries and links, and what would
    refuse the lending). Enough to tell an install from the next: a package added, removed or
    resolved to another version changes it. A directory that cannot be listed says
    ``unavailable``. [] where no check is lent anything."""
    found, lent, memo = [], list(dict.fromkeys(entry for check in checks for entry in entries(check.get(ON_CHECK)))), {}
    for path, directory in lent:
        entry = {"path": path, "directory": directory}
        try:
            names = sorted(os.listdir(directory))
            record = next((name for name in RECORDS if os.path.isfile(os.path.join(directory, name))), None)
            home = environment(path, directory)
            # Read as a check's lending reads it: the one reading of the environment's directory (reading).
            said = reading(path, directory, memo) or read(path, directory)
            entry.update(entries=len(names), names_sha256=_digest("\0".join(names).encode("utf-8", "surrogateescape")),
                         record=None if record is None else {
                             "name": record, "sha256": _digest(Path(directory, record).read_bytes())},
                         environment=home is not None,
                         read={"entries": said["entries"], "links": said["links"], "refused": len(said["refused"]),
                               # The releases of the project's own packages that are lent with it (read), and
                               # the first of them by name: a reader of a result sees that they were there.
                               **({"releases": said["releases_total"],
                                   "released": [item["entry"] + " (" + item["name"] + " " + str(item["version"]) + ")"
                                                for item in said["releases"][:MAX_RELEASES_RECORDED]]}
                                  if said["releases_total"] else {})})
        except OSError:
            entry["status"] = "unavailable"
        found.append(entry)
    return found


def releases(found):
    """The releases of the project's own packages that the entries ``found`` lend (read's
    ``releases``), each with the ``path`` its directory stands at in a tree: ``{"path", "entry",
    "name", "version"}``. [] where no entry is of a prepared environment or none holds one."""
    listed, memo = [], {}
    for path, directory in entries(found):
        read_ = reading(path, directory, memo)
        if read_ is not None:
            listed += [{"path": path, **item} for item in read_["releases"]]
    return listed


def authored_reach(root, original, old, new, found):
    """The authored files of the tree ``root`` that reach for a release of one of the project's own
    packages that the entries ``found`` lend, or could: sorted paths, [] where none does or none is
    lent. The reading, what it sees and what it does not, is own_releases'."""
    from . import own_releases
    return sorted(own_releases.reach(root, original, old, new, found))
