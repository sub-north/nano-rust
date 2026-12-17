# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a confined check sees of a Git repository that the job keeps from it.

The tree a job's checks run in is often a worktree of the original checkout, and a build copy
borrows that checkout's object store. Tools that read a revision or a version from Git need both
(setuptools-scm, versioneer), so a check that finds no repository there fails where the same
check on the original passed. But the object store of the original holds every file of the
original as it was committed: a check that reads it has the original's source, whatever else
is hidden from it.

So a check gets neither that store nor that Git directory as they are. It gets a directory made
for the tree it runs in (store), mounted where the repository's Git directory lies (binds):

- an object store with every commit and tag of the repository, so that a revision, a
  description by tag and the names of the history read as they do outside; the directories of
  the commit the tree is at (the names of its files); and of that commit's files those the tree
  holds byte for byte. A file the tree does not hold is not in it, whatever commit the tree
  says it is at: asking Git for one fails.
- the names of the repository's references as they were when the store was made, and of its
  settings how the repository is stored (SETTINGS) and nothing else: not the addresses of its
  remotes, which may hold a token, not its hooks, and nothing of its other worktrees.

Two rules keep the code under test, which writes the tree, from deciding what this module does:

- Git is run only on the repository of a checkout that the job itself named as private (the
  original's), from inside that repository, never in the tree and never on a Git directory the
  tree names: a repository's settings can name programs that Git starts, and one in the tree
  would be the candidate's to write.
- What a tree says of its repository (its ``.git`` file) is taken only where that repository
  says the same of the tree (places), and nothing is mounted for a path that only the tree
  names.

A repository that is not private to the job and lies where a sandbox shows nothing (the
temporary directory) is shown as it is. So is one nanolize made for the tree alone and keeps
beside it (``<tree>.git``, a tree tests are designed in): it holds nothing the tree was not
made of.
"""
from __future__ import annotations

import atexit
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

from . import confinement
from .repository import GIT_LOCATION_VARIABLES, repository_beside

SETTINGS = ("core.", "extensions.")  # the settings a check's Git reads of a hidden repository: how it is stored
# Of those, the ones that name a program Git would start or a file elsewhere.
NOT_SETTINGS = frozenset({"core.sshcommand", "core.askpass", "core.editor", "core.pager", "core.gitproxy",
                          "core.fsmonitor", "core.hookspath", "core.alternaterefscommand", "core.attributesfile",
                          "core.excludesfile", "core.worktree"})
MADE = ("HEAD", "config", "packed-refs", "refs", "objects", "info", "shallow")  # what a made directory may hold
INFO_BYTES = 1024 * 1024  # of the repository's own ``info`` directory (ignore rules) no more than this is copied
SECONDS = 600  # one Git command of the verifier's own, on a large repository
KEPT = 4  # made directories this process keeps beside those a running check holds: a job makes one per candidate
COMMIT = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?\Z")
_MADE, _LOCK = {}, threading.Lock()  # by repository, commit and tree: {"path": the made directory or None, "holders", "used"}


def places(root):
    """(the tree's own Git directory, the Git directory of the repository it is a worktree of),
    each at its real place, or None. Only for a tree whose ``.git`` file names a directory
    ``<repository>/worktrees/<name>`` outside the tree, where that directory names the tree's
    ``.git`` file in turn (Git writes it there when it adds the worktree) and the repository
    looks like one. Code that runs in the tree can write the file; it cannot write the other
    side, so a path that only the file names is no repository of the tree's."""
    root = confinement.real(root)
    marker = root / ".git"
    try:
        if marker.is_symlink() or not marker.is_file():
            return None
        text = marker.read_text(encoding="utf-8", errors="replace")
        if not text.startswith("gitdir:"):
            return None
        own = confinement.real(Path(root, text[len("gitdir:"):].strip()))
        shared = own.parent.parent
        if own.parent.name != "worktrees" or confinement.under(shared, [root]) is not None:
            return None
        back = (own / "gitdir").read_text(encoding="utf-8", errors="replace").strip()
        # Written from the worktree's own Git directory where the links are relative (worktree.useRelativePaths).
        if not back or confinement.real(Path(own, back)) != marker:
            return None
        if not ((shared / "HEAD").is_file() and (shared / "objects").is_dir()):
            return None
    except OSError:
        return None
    return own, shared


def _git(directory, *arguments, data=None, output=None):
    """Run Git on the Git directory ``directory``, from inside it: no hooks, no file-system monitor,
    no optional locks, and no inherited variable that names another repository."""
    environment = {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARIABLES}
    done = subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull,
         "--git-dir", str(directory), *arguments],
        cwd=str(directory), input=data, stdout=subprocess.PIPE if output is None else output, stderr=subprocess.PIPE,
        timeout=SECONDS, env=environment)
    if done.returncode:
        raise RuntimeError("git " + arguments[0] + " failed: " + done.stderr.decode("utf-8", errors="replace")[:500])
    return done.stdout


def _held(tree, path, kind, name, size):
    """Whether the tree ``tree`` holds, at ``path``, the content Git names ``name`` (a file's, or a
    link's text for ``kind`` "link"). Through no link on the way: a directory of the tree that is
    a link leads wherever the code under test pointed it."""
    full = tree / path
    try:
        if confinement.real(full.parent) != full.parent:
            return False
        status = os.lstat(full)
        if kind == "link":
            data = os.readlink(full).encode("utf-8", "surrogateescape") if os.path.islink(full) else None
            if data is None:
                return False
            digest = hashlib.new("sha1" if len(name) == 40 else "sha256", b"blob %d\0" % len(data) + data)
            return digest.hexdigest() == name
        if not os.path.isfile(full) or os.path.islink(full) or status.st_size != size:
            return False
        digest = hashlib.new("sha1" if len(name) == 40 else "sha256", b"blob %d\0" % size)
        with open(full, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == name
    except (OSError, ValueError):
        return False


def _make(repository, head, tree):
    # A store holds the files of the commit a tree is at, tests among them: with the job's other trees.
    directory = Path(tempfile.mkdtemp(prefix="nanolize-objects-", dir=confinement.scratch()))
    atexit.register(shutil.rmtree, directory, True)
    try:
        (directory / "objects" / "pack").mkdir(parents=True)
        (directory / "objects" / "info").mkdir()
        (directory / "refs" / "heads").mkdir(parents=True)
        (directory / "refs" / "tags").mkdir()
        # Every commit; what the references name, as far as it is a commit or a tag's own object; the
        # directories of this one commit; and of its files those the tree holds.
        named = _git(repository, "rev-list", "--all", head).split()
        references = []
        listed = _git(repository, "for-each-ref", "--format=%(objecttype) %(objectname) %(refname)").decode(
            "utf-8", errors="surrogateescape")
        for line in listed.splitlines():
            kind, name, reference = line.split(" ", 2)
            if kind in {"commit", "tag"}:
                named.append(name.encode())
                references.append(name + " " + reference)
        named.append(_git(repository, "rev-parse", "--verify", head + "^{tree}").strip())
        entries = _git(repository, "ls-tree", "-r", "-t", "-z", "-l", "--full-tree", head)
        for entry in filter(None, entries.split(b"\0")):
            described, _, path = entry.partition(b"\t")
            mode, kind, name, size = described.decode("ascii").split()
            if kind == "tree" or (kind == "blob" and _held(tree, os.fsdecode(path), "link" if mode == "120000" else "file",
                                                          name, int(size))):
                named.append(name.encode())
        # Written by this process, not by Git into a file of its choosing: Git would make the pack inside the
        # repository's own store first, which is the original's, and a check's verifier writes nothing there.
        pack = directory / "objects" / "pack" / "made.pack"
        with pack.open("wb") as stream:
            _git(repository, "pack-objects", "--stdout", "-q", data=b"\n".join(named) + b"\n", output=stream)
        name = _git(repository, "index-pack", str(pack)).decode("ascii", errors="replace").split()[-1]
        for suffix in (".pack", ".idx"):
            pack.with_suffix(suffix).rename(pack.with_name("pack-" + name + suffix))
        # The references as they are now, in one file: a store that is kept names no commit it does not hold.
        (directory / "packed-refs").write_text("".join(line + "\n" for line in references), encoding="utf-8",
                                               errors="surrogateescape")
        shutil.copyfile(repository / "HEAD", directory / "HEAD")
        if (repository / "shallow").is_file():
            shutil.copyfile(repository / "shallow", directory / "shallow")
        rules = [path for path in (repository / "info").glob("*") if path.is_file() and not path.is_symlink()]
        if rules and sum(path.stat().st_size for path in rules) <= INFO_BYTES:
            (directory / "info").mkdir()
            for path in rules:
                shutil.copyfile(path, directory / "info" / path.name)
        if (repository / "config").is_file():
            listed = _git(repository, "config", "--file", str(repository / "config"), "--null", "--list").decode(
                "utf-8", errors="replace")
            for entry in filter(None, listed.split("\0")):
                key, _, value = entry.partition("\n")
                if key.startswith(SETTINGS) and key not in NOT_SETTINGS:
                    _git(repository, "config", "--file", str(directory / "config"), "--add", key, value)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        shutil.rmtree(directory, ignore_errors=True)
        return None
    return directory


def store(repository, tree, head=None, asked=None):
    """The directory made for a check in the tree ``tree`` in place of the Git directory
    ``repository``, which is a private checkout's own (see the module): its object store,
    references and settings as a check may read them. ``head`` is the commit the tree is at
    where the verifier knows it (a build copy's); else it is what ``asked`` says, the tree's own
    part of the repository (``<repository>/worktrees/<name>``).

    Made once in this process for a repository, a commit and a tree, and held for the caller until
    it is released (release); of those nobody holds the KEPT last used stay, and all go when the
    process ends. None when Git cannot say what the tree is at or the directory cannot be made:
    the check then finds no objects, and what it asks Git fails."""
    repository, tree = confinement.real(repository), confinement.real(tree)
    try:
        if head is None:
            head = _git(asked or repository, "rev-parse", "--verify", "--quiet", "HEAD^{commit}").decode(
                "ascii", errors="replace").strip()
        if not COMMIT.match(head or ""):
            return None
        _git(repository, "cat-file", "-e", head + "^{commit}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    key = (str(repository), head, str(tree))
    with _LOCK:
        entry = _MADE.get(key)
        if entry is None or (entry["path"] is not None and not entry["path"].is_dir()):
            entry = _MADE[key] = {"path": _make(repository, head, tree), "holders": 0}
        entry["used"] = time.monotonic()
        if entry["path"] is not None:
            entry["holders"] += 1
        idle = sorted((item for item in _MADE.items() if item[1]["path"] is not None and not item[1]["holders"]),
                      key=lambda item: item[1]["used"])
        for old, gone in idle[:max(0, len(idle) - KEPT)]:
            shutil.rmtree(gone["path"], ignore_errors=True)
            del _MADE[old]
        return entry["path"]


def release(stores):
    """The check that held ``stores`` (what binds named as made) has ended."""
    with _LOCK:
        for path in stores:
            for entry in _MADE.values():
                if entry["path"] == path and entry["holders"]:
                    entry["holders"] -= 1
                    break


def binds(root, private, hidden, unseen, borrowed=None):
    """The read-only mounts (source, target) that give a check in the tree ``root`` its repository,
    and the made directories among their sources, which the caller releases when the check has
    ended (release).

    ``private`` are the checkouts the job named as private, ``hidden`` what the sandbox hides and
    ``unseen`` where it shows nothing at all (hidden, and the temporary directories).
    ``borrowed`` is what the verifier knows of a build copy inside ``root``: (the copy, the object
    stores it borrows from, the commit it was made at).

    Where the repository of a worktree (places), or a borrowed store, is a private checkout's
    own, a made directory takes its place (store). Where it is no checkout the job named and
    only lies where the sandbox shows nothing, or is the one nanolize keeps beside the tree
    (repository.repository_beside), it is shown as it is. Anything else that is hidden stays
    hidden: a check's Git then finds no repository."""
    shown, held = [], []
    # The repository of a private checkout, and a Git directory that is private itself: the one a job's
    # original keeps its objects in where it is not the original's own .git (codex_boundary.repository_of).
    own_repositories = {confinement.real(path) / ".git" for path in private} | {
        place for place in map(confinement.real, private) if (place / "HEAD").is_file() and (place / "objects").is_dir()}
    found = places(root)
    if found is not None:
        own, shared = found
        if shared in own_repositories:
            made = store(shared, root, asked=own)
            if made is not None:
                held.append(made)
                shown += [(made / name, shared / name) for name in MADE if (made / name).exists()]
                shown.append((own, own))
        elif shared == repository_beside(confinement.real(root)):
            # A repository nanolize made for this tree alone and keeps beside it (a tree tests are
            # designed in): it holds what the tree was made of, and it is the other side of what
            # places read, which the tree's code cannot write. Shown as it is, where a job hides it.
            shown.append((shared, shared))
        elif confinement.under(shared, hidden) is None and confinement.under(shared, unseen) is not None:
            shown.append((shared, shared))
    if borrowed:
        copy, stores, head = (*borrowed, None)[:3]  # without a commit the verifier knows, no store is made
        for objects in map(confinement.real, stores):
            repository = objects.parent
            if objects.name != "objects" or not (repository / "HEAD").is_file():
                continue
            if repository in own_repositories:
                made = store(repository, copy, head=head) if head else None
                if made is not None:
                    held.append(made)
                    shown.append((made / "objects", objects))
            elif confinement.under(objects, hidden) is None and confinement.under(objects, unseen) is not None:
                shown.append((objects, objects))
    return shown, held
