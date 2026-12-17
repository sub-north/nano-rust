# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a check runs: inside bubblewrap, where this machine has a usable one.

A check runs the code under test, and for a candidate that is code its author wrote. Left to
itself it runs as the account: with the network, the account's home directory and logins, the
job's state beside it (the original's results, the control tokens of the local pages) and the
original checkout. Code that passes its checks by fetching the original, by reading it from
where it lies, or by asking the job's own pages for something has then not been checked at all.
So a check runs confined (confine):

- the machine read-only, with a /dev of its own that holds the basic devices and the machine's
  accelerators (DEVICES: a check may need a GPU) and none of the account's terminals or shared
  memory, and with a process and an IPC namespace where the machine lets bubblewrap make them
  (confinement.processes). In a process namespace what a check started ends with its main
  process, so nothing holds its output or writes to it later;
- no network but a loopback interface of its own, unless the check says ``"network": true``;
- a temporary directory and a home directory of its own, which go when the check has ended (on
  disk, not in memory: a test suite may write much there), and empty ones in place of the
  machine's and the account's other temporary directories (confinement.temporary), where
  programs keep sockets;
- nothing of what the job named as private (confinement.private: its state root, the original
  checkout) and nothing of what every sandbox keeps back (confinement.kept_back: logins, keys,
  agents' saved sessions, the account's and the machine's service sockets), with two exceptions
  that a check cannot run without. One is the Git repository of a hidden checkout, because
  the tree a check runs in may be a worktree of it and a build copy borrows its objects: a
  check reads the names of its commits and the files of the commit its tree is at, and no file
  of another commit (git_view). The other is the environment of the check's own interpreter
  when it lies under a hidden path or in a temporary directory (a ``.venv`` inside the original
  checkout, an environment a build made under /tmp);
- the tree it runs in, writable, and the verifier's private directories for the run's reports;
- what the manifest declares for its checks outside the repository (the check's ``assets`` and
  ``caches``, capabilities.CHECK_DIRECTORIES): an asset directory for reading, also where it lies
  in a temporary directory, which the sandbox replaces, and a cache directory for writing. Never
  one that is, holds or lies in what the sandbox hides: no manifest opens the account's logins
  or the job's state to the code under test. A check never writes into
  the cache directory itself, and never reads it. What it finds there is the directory of its
  side: everything a job runs on the original shares one, everything it runs on one candidate
  another, each knocked-out or slowed export has its own, and a check that nobody gave a side
  has an empty one that goes when it ends. A compile cache that the original filled is so
  never read by a candidate, which would then pass with a kernel its own source can no longer
  build, nor by a candidate after the one that filled it.

A check's side is said in one of three ways, the first that holds: the check carries it (SIDE:
a batch whose checks are sent as data, verification._for_side), the tree it runs in was given one
(place: an export a measurement makes for one of its arms), or the block it runs in names one
(sided: a comparison, the delivery and installation checks of a candidate, a knockout). The
block's word and what the job's manifest declares are in the environment the checks are started
from (TOLD, as the job's private paths are), so a pool's thread and a compute node have them
too, and every check of a job has the manifest's directories whether or not it carries them
itself: a benchmark file's check, the owner's delivery checks, an installation check.

That rule does not end where the sandbox does. A check that says ``"sandbox": "none"`` on a
machine with a usable bubblewrap runs as the account in everything but this: the directory of
its side is mounted over each cache directory, and nothing else is changed. On a machine without
one (or with NANOLIZE_CHECK_SANDBOX=none) nothing can stand in a directory's place, and a check
for which a cache directory is declared is not started at all: it would write, and read, the
one directory both sides have. Its result says so (the error of a check that could not be
launched), on the original and on a candidate alike.

The baseline of the original is captured the same way, so a check that needs what the sandbox
withholds fails on the original too and is no criterion; its owner gives it the network
(``"network": true``) or takes it out of the sandbox (``"sandbox": "none"``), per check. A check
that keeps the network shares the machine's: what listens on its loopback interface is reachable
from it, as from any process of the account.

What this does not do: it does not keep the code under test from changing the test runner's
report inside the check's own process. That is what the tripwire (tripwire) and the reading of
the candidate's source (test_machinery) are for. Without a usable bubblewrap (none installed, or
a machine that lets an account make no namespaces) checks run as they did, and the observed
environment of a baseline says which it was (verification._environment), so a baseline captured
one way is none for a comparison run the other way.

NANOLIZE_CHECK_SANDBOX=none in the environment of the process that runs the checks keeps every
check of that process out of the sandbox, for a machine whose checks cannot run in one. A job's
worker inherits it from the process that started the job.
"""
from __future__ import annotations

import contextlib
import errno
import functools
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import confinement, dependencies, git_view, runtime_guard
from .repository import git_worktree

SANDBOX = "bwrap"
SWITCH = "NANOLIZE_CHECK_SANDBOX"
MODES = ("bwrap", "none")  # what a check may say of itself ("sandbox"); "bwrap" is as if it said nothing
HOME = "home"  # in the check's own temporary directory: its home directory
# The device files of accelerators, which a check's own /dev holds beside the basic ones.
DEVICES = ("/dev/nvidia*", "/dev/dri", "/dev/kfd")
# In a declared cache directory: the directories the sides of comparisons write, STORES/<side> (side).
STORES = ".nanolize-checks"
SIDE = "_cache_side"  # on a check as a batch runs it: the side whose directory it writes (verification._for_side)
_SIDE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}(?:/[A-Za-z0-9][A-Za-z0-9_.-]{0,63})?\Z")
# In the environment a check is started from (runtime_guard.inherited): what its block is told (told,
# sided), one JSON object: the ``scope`` (a job's id, or what stands for one call outside a job), the
# ``side`` the block's checks belong to (None: none was named) and the ``caches`` and ``assets`` the
# manifest declares. No check's own environment holds it (runtime_guard.check_environment).
TOLD = "NANOLIZE_CHECK_SIDE"
_NAME = re.compile(r"[a-z]{1,24}\Z")  # what a caller calls a side: original, candidate, knockout, ...
_PLACED, _PLACING = {}, threading.Lock()  # tree -> the side its checks belong to (place), in this process


@functools.cache
def _usable(program):
    """Whether ``program`` can make the sandbox a check runs in on this machine, found by making one."""
    made = confinement.tried([program, "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-net", "--unshare-ipc",
                              "--tmpfs", "/tmp", "--", program, "--version"])
    if not made:
        # Said once, where the owner of the run reads it: from here on this process's checks run as the account.
        sys.stderr.write("nanolize: " + program + " cannot make a sandbox on this machine; checks run as the "
                         "account, with what it reaches\n")
    return made


def program():
    """The sandbox program when checks of this process run confined, else None: bubblewrap, found in
    the absolute directories of PATH, when it can make a sandbox here and nothing switched it off."""
    if os.environ.get(SWITCH) == "none":
        return None
    absolute = os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry))
    found = shutil.which(SANDBOX, path=absolute) if absolute else None
    return os.path.abspath(found) if found and _usable(os.path.abspath(found)) else None


def kind():
    """For the observed environment of a baseline or a comparison: "bwrap" where checks run
    confined, None where they run as the account."""
    return SANDBOX if program() is not None else None


# How a directory that is lent to a check stands in its tree where no sandbox program mounts it (lending).
NAMESPACE, COPY = "namespace", "copy"
MOUNTS = "NANOLIZE_CHECK_MOUNTS"  # "none": nanolize's own launcher mounts nothing either; what is lent is copied
LAUNCHER = Path(__file__).with_name("lent_mounts.py")  # started by its path, as a program of its own


def launched(mounts, argv):
    """The command that runs ``argv`` with ``mounts`` (dependencies.bindings) standing, by nanolize's
    own launcher: this interpreter, isolated from the check's environment, becomes the check's
    command once the mounts are made (lent_mounts)."""
    return [sys.executable, "-I", "-S", str(LAUNCHER), json.dumps([list(item) for item in mounts]), *argv]


RETRY = 60.0  # seconds after which a machine whose kernel refused the launcher's mounts is asked again
_PROBED = {"answer": None, "at": 0.0, "why": ""}  # what _mountable found, when, and the launcher's word where it could not


def _mountable():
    """Whether a process of the account can mount a directory for itself on this machine (a user
    namespace with a mount namespace of its own: lent_mounts), found by doing it. A yes holds for
    the process. A no is asked again after RETRY seconds: a kernel that never allows it costs one
    question a minute, and a machine that was out of namespaces for a moment (many checks at
    once) does not copy for the rest of its batch, whose results would then say ``copy`` where
    the baseline's said that the install was mounted."""
    with _PLACING:
        if _PROBED["answer"] or (_PROBED["answer"] is False and time.monotonic() - _PROBED["at"] < RETRY):
            return bool(_PROBED["answer"])
    answer, why = False, ""
    with tempfile.TemporaryDirectory(prefix="nanolize-mounts-", dir=confinement.scratch()) as place:
        command = launched([(place, place, False)], [sys.executable, "-I", "-S", "-c", "pass"])
        for _ in range(confinement.TRIES):
            try:
                tried = subprocess.run(command, cwd="/", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, timeout=confinement.PROBE)
            except (OSError, subprocess.TimeoutExpired) as error:
                why = type(error).__name__
                continue
            if tried.returncode == 0:
                answer = True
                break
            why = (tried.stderr.decode("utf-8", errors="replace").strip().splitlines() or ["status %d" % tried.returncode])[-1]
    with _PLACING:
        _PROBED.update(answer=answer, at=time.monotonic(), why="" if answer else why[:300])
    return answer


@functools.cache
def _said(how, why=""):
    # Once for each answer, where the owner of the run reads it: what a machine without a sandbox program does
    # with what is lent, and where it copies because the launcher could not mount, the launcher's own word.
    sys.stderr.write("nanolize: no sandbox program on this machine; checks run as the account, and a directory "
                     "that is lent to one is " + ("mounted in a namespace of the check's own" if how == NAMESPACE else
                                                  "copied into its tree for every run")
                     + (" (" + why + ")" if why else "") + "\n")


def lending():
    """How a directory that is lent to a check stands in its tree on this machine: "bwrap" where the
    sandbox program mounts it; NAMESPACE where there is none and nanolize's own launcher mounts it
    in a namespace of the check's process (lent_mounts: the kernel allows it, and nothing switched
    it off); COPY where neither can, and it is copied for the run. The first two are the same
    mount: what a check sees of its install is the same. A check's result says which of the
    three it was where no sandbox program mounted it (lent_by), and a comparison is of runs
    whose install was mounted, or of runs whose install was copied (verification.compare_result)."""
    if program() is not None:
        return SANDBOX
    asked = os.environ.get(MOUNTS) != "none"
    how = NAMESPACE if asked and _mountable() else COPY
    _said(how, _PROBED["why"] if asked and how == COPY else "")
    return how


def _program(argv, env, root):
    """Where the program of a check's command is, as the system would find it for a process started
    in ``root`` with ``env``: its path, or None when there is none."""
    named = argv[0]
    if os.sep in named:
        found = named if os.path.isabs(named) else str(Path(root) / named)
        return found if os.path.exists(found) else None
    # An entry of PATH that is no absolute path is one of the tree, where the process starts.
    entries = [entry if os.path.isabs(entry) else str(Path(root) / entry)
               for entry in env.get("PATH", os.defpath).split(os.pathsep)]
    return shutil.which(named, path=os.pathsep.join(entries))


def _interpreter(found, unseen):
    """What a check's command needs to see of its own program ``found`` where that lies out of a
    sandbox's sight (under one of ``unseen``): the virtual environment that holds it (the directory
    with pyvenv.cfg above its ``bin``) or the installation its path links to (the directory with
    ``lib`` above that ``bin``), else the program alone. Never a directory that is one of
    ``unseen`` or holds one: a program that lies at the top of a hidden checkout does not bring
    the checkout back. Found by the paths alone; nothing is run."""
    needed = []
    for path in (Path(os.path.abspath(found)), confinement.real(found)):
        if confinement.under(path, unseen) is None:
            continue
        holder = path.parent.parent
        whole = (holder / "pyvenv.cfg").is_file() or (holder / "lib").is_dir()
        if whole and not any(other == holder or other.is_relative_to(holder) for other in unseen):
            path = holder
        if path not in needed:
            needed.append(path)
    return needed


def side(scope, name):
    """The side ``name`` ("original", "candidate-...") of the comparisons of ``scope`` (a job's id,
    or what stands for one call outside a job), as a check carries it (SIDE) and as its directory
    is called below STORES in every declared cache directory."""
    return scope + "/" + name


def release(directories, kept):
    """Remove what the checks of ``kept`` (a side, or a scope with all its sides) wrote into the
    cache ``directories``, and the folders above it that are empty then. A directory that this
    machine does not see (a node's own disk) keeps what it has."""
    if not isinstance(kept, str) or not _SIDE.match(kept):
        return
    for directory in directories or ():
        stores = Path(directory) / STORES
        shutil.rmtree(stores / kept, ignore_errors=True)
        for folder in ((stores / kept).parent, stores):
            if folder != Path(directory):
                try:
                    folder.rmdir()  # only when nothing else is kept there
                except OSError:
                    pass


def _lists(manifest):
    """What ``manifest`` (a manifest, or any mapping with its two lists) declares for its checks:
    {"caches": [...], "assets": [...]}, absolute paths as they are written, each once."""
    def listed(name):
        value = manifest.get(name) if isinstance(manifest, dict) else None
        return list(dict.fromkeys(item for item in value if isinstance(item, str) and os.path.isabs(item))) \
            if isinstance(value, list) else []
    return {"caches": listed("cache_directories"), "assets": listed("asset_directories")}


def _lent(manifest):
    """What ``manifest`` declares of directories an install left outside the repository
    (dependencies.FIELD), as a job tells it to its checks: {dependencies.ON_CHECK: [[path,
    directory], ...]}, or {} where it declares none."""
    found = dependencies.entries(manifest.get(dependencies.FIELD) if isinstance(manifest, dict) else None)
    return {dependencies.ON_CHECK: [list(entry) for entry in found]} if found else {}


def _told(environment=None):
    """What the environment checks are started from says of their block (TOLD): {"scope", "side",
    "caches", "assets"}, or None where it says nothing or something no block wrote."""
    try:
        found = json.loads((runtime_guard.inherited() if environment is None else environment).get(TOLD) or "null")
    except (ValueError, RecursionError):
        return None
    if not isinstance(found, dict) or not isinstance(found.get("scope"), str) or not _SIDE.match(found["scope"]) \
            or "/" in found["scope"]:
        return None
    named = found.get("side")
    lists = _lists({"cache_directories": found.get("caches"), "asset_directories": found.get("assets")})
    return {"scope": found["scope"], **lists, dependencies.ON_CHECK: dependencies.entries(found.get(dependencies.ON_CHECK)),
            "side": named if isinstance(named, str) and _SIDE.match(named) and "/" not in named else None}


def told(config):
    """What the processes of the job ``config`` are told of its checks' directories (TOLD): the
    job's id as the scope, no side, and what its manifest declares. {} for a job whose manifest
    declares none. Every check the job runs then has them, here and on a compute node, which takes
    the worker's environment: a check that names no side finds an empty directory where a cache
    directory is, never the directory itself."""
    lists, job = _lists((config or {}).get("manifest")), (config or {}).get("job_id")
    lent = _lent((config or {}).get("manifest"))
    if not (lists["caches"] or lists["assets"] or lent) or not isinstance(job, str) or not _SIDE.match(job) or "/" in job:
        return {}
    return {TOLD: json.dumps({"scope": job, "side": None, **lists, **lent}, sort_keys=True)}


@contextlib.contextmanager
def declaring(config):
    """While the job ``config`` runs in this process: what its manifest declares for its checks,
    in the process's environment (told), as its private paths are (confinement.named). What stood
    there before is put back."""
    before, now = os.environ.get(TOLD), told(config)
    os.environ.pop(TOLD, None)
    os.environ.update(now)
    try:
        yield
    finally:
        os.environ.pop(TOLD, None)
        if before is not None:
            os.environ[TOLD] = before


def _now(environment=None):
    """What holds for the checks started from this context: what their environment is told (TOLD),
    else what the job whose tool runs in this process declares (check_executor's: a caller that
    runs a job's tool without the job's environment, as a test or a script does)."""
    found = _told(environment)
    if found is None:
        from . import check_executor
        config = check_executor._current() or {}
        job = config.get("job_id")
        if isinstance(job, str) and _SIDE.match(job) and "/" not in job:
            found = {"scope": job, "side": None, **_lists(config.get("manifest")),
                     dependencies.ON_CHECK: dependencies.entries(_lent(config.get("manifest")).get(dependencies.ON_CHECK))}
    return found


def declared():
    """What is declared for the checks started from this context, by their job or by the block
    they run in: {"caches": [...], "assets": [...]}."""
    now = _now() or {}
    return {kind: list(now.get(kind, ())) for kind in ("caches", "assets")}


def _next(now, name, key):
    """The side a block or a tree called ``name`` gets under what its context is told (``now``):
    (its name below the scope, whether it outlives the block). The context's own side where that
    has the same name and no ``key`` asks for another (a comparison inside the block of its
    candidate joins it); ``name`` with ``key`` where the caller knows what it runs on (a
    candidate's commit: every block on that candidate shares one); "original" as it is (the
    original is one tree for the whole scope); and for anything else a name of its own, which
    goes with the block."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError("A side is called by a short lower-case word")
    held = (now or {}).get("side")
    if key is None and held and held.split("-", 1)[0] == name:
        return held, True
    if key is not None:
        return name + "-" + (re.sub(r"[^A-Za-z0-9]", "", str(key))[:16] or uuid.uuid4().hex[:12]), True
    return (name, True) if name == "original" else (name + "-" + uuid.uuid4().hex[:12], False)


@contextlib.contextmanager
def sided(name, manifest=None, key=None):
    """For as long as the block runs, the checks started from this context belong to the side
    ``name``: "original" for what runs on the original's tree, "candidate" for a candidate's, and
    any other word for a tree that is neither (a knocked-out export, a scope's tree), which gets a
    directory nobody else has. All a caller has to say is that word.

    What is declared comes from the context: a job's worker has its manifest's lists in its
    environment (declaring), and so has a tool called by hand. Outside a job a caller that holds
    the manifest gives it (``manifest``: a manifest, or a mapping with ``cache_directories`` and
    ``asset_directories``); the block then also is the scope, and everything written under it goes
    when it ends. With nothing declared the block changes nothing.

    ``key`` names what a side runs on where the caller knows it (the commit of a job's
    candidate): every block with that name and key has the same directory, for as long as the
    scope lasts. Without one, "original" is one directory for the scope, a block inside a block
    of the same name joins it, and any other block has a directory of its own, removed when the
    block ends. A job's scope ends with its worker's launch (execution._pipeline).

    The word travels in the environment the context's children inherit (runtime_guard.inherited),
    so it holds in a pool's thread that was started with it (runtime_guard.inheriting) and on a
    compute node, whose request carries that environment. A check that carries a side itself
    (SIDE), and a tree that was given one (place), keep theirs. The block's value is the side as
    a check carries it, None where nothing is declared."""
    inherited = dict(runtime_guard.inherited())
    now, given = _now(inherited), _lists(manifest)
    lists = {kind: list(dict.fromkeys([*(now or {}).get(kind, ()), *given[kind]])) for kind in ("caches", "assets")}
    if not (lists["caches"] or lists["assets"]):
        yield None
        return
    scope = now["scope"] if now else "call-" + uuid.uuid4().hex
    label, kept = _next(now, name, key)
    # What the context is told of lent directories stays told inside the block, and the manifest's is added.
    lent = [list(entry) for entry in dict.fromkeys([
        *(now or {}).get(dependencies.ON_CHECK, ()), *dependencies.entries(_lent(manifest).get(dependencies.ON_CHECK))])]
    inherited[TOLD] = json.dumps({"scope": scope, "side": label, **lists,
                                  **({dependencies.ON_CHECK: lent} if lent else {})}, sort_keys=True)
    try:
        with runtime_guard.inheriting_environment(inherited):
            yield side(scope, label)
    finally:
        if now is None:
            release(lists["caches"], scope)
        elif not kept:
            release(lists["caches"], side(scope, label))


def place(tree, name, key=None):
    """From now on the checks that run in ``tree`` belong to the side ``name``, whatever block
    they are started from, until leave(tree): for a function that makes trees of several sides
    and runs checks in them in turns (a performance measurement: two exports of the original and
    one of what is judged). The side is found as a block's is (sided: the scope and the context's
    own side of that name, ``key``, "original", or a directory of its own). Kept in this process:
    such a function makes its trees where it runs its checks, on a node too."""
    now = _now()
    label, kept = _next(now, name, key)
    scope = now["scope"] if now else "call-" + uuid.uuid4().hex
    with _PLACING:
        _PLACED[str(confinement.real(tree))] = {"side": side(scope, label), "used": set(),
                                                "ends": scope if now is None else None if kept else side(scope, label)}


def leave(tree):
    """``tree`` (see place) is gone: its side is no tree's any more, and what the checks wrote
    under a side that was the tree's alone is removed."""
    with _PLACING:
        entry = _PLACED.pop(str(confinement.real(tree)), None)
    if entry is not None and entry["ends"]:
        release(sorted(entry["used"]), entry["ends"])


def _declared(names, kept, replaced):
    """Those of the directories ``names`` (what a check and its job declare of one kind) that a sandbox may
    mount: one that is there, is its own real path, neither is, holds nor lies in one of ``kept``
    (what the sandbox hides, the tree and the verifier's own directories: mounted, it would show
    a hidden place again or stand over the tree), and neither is nor holds one of ``replaced``
    (the temporary directories, where the check has its own; one inside them is mounted into
    the check's). The manifest's own rules say as much of the repository where the manifest is
    planned (capabilities._check_directories); this is asked where the check runs, of the machine
    it runs on and of what the job keeps private there. Anything else is left as the sandbox
    shows it."""
    found = []
    for name in dict.fromkeys(names):
        path = Path(name) if isinstance(name, str) else None
        if (path is not None and path.is_absolute() and path.is_dir() and confinement.real(path) == path
                and not any(path == other or path.is_relative_to(other) or other.is_relative_to(path) for other in kept)
                and not any(path == other or other.is_relative_to(path) for other in replaced)):
            found.append(path)
    return found


def _launched(check, env, root):
    """Where the program of ``check`` is (_program), or the error that starting the command would
    raise: a mount program in front of it would start and then fail, and a check that could not
    be launched would read as one that ran and failed."""
    launched = _program(check["argv"], env, root)
    if launched is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), check["argv"][0])
    if not os.access(launched, os.X_OK) or os.path.isdir(launched):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), check["argv"][0])
    return launched


def _stores(caches, check, root, now, own):
    """The mounts that put a directory of the check's side where each of ``caches`` is. The side
    is the one the check carries (SIDE), else the one the tree ``root`` was given (place), else
    the one its block names (``now``: what the context is told); without any, and where the
    side's directory cannot be made, an empty directory of the check's own (below ``own``), which
    goes when the check ends."""
    named = check.get(SIDE)
    if not (isinstance(named, str) and _SIDE.match(named)):
        with _PLACING:
            entry = _PLACED.get(str(root))
            if entry is not None:
                entry["used"].update(str(path) for path in caches)  # what leave removes of a side of its own
        named = entry["side"] if entry is not None else side(now["scope"], now["side"]) if now.get("side") else None
    binds = []
    for index, path in enumerate(caches):
        store = own / "caches" / str(index)
        if named:
            try:
                (path / STORES / named).mkdir(parents=True, exist_ok=True)
                store = path / STORES / named
            except OSError:
                pass
        store.mkdir(parents=True, exist_ok=True)
        binds += ["--bind", str(store), str(path)]
    return binds


def _for_reading(lent):
    """The mounts of the sandbox program that make each environment the entries ``lent`` are of
    (dependencies.homes) read-only at its own place, for a check that runs outside the sandbox
    with the whole machine in view: without them it could write the install it is lent, and what
    is kept of its reading, by their real paths. A confined check has them for reading already."""
    return [word for home in dependencies.homes(lent) for word in ("--ro-bind", home, home)]


def _lent_as(done, how):
    """``done`` (what takes a check's places away again), saying how the directories the check is
    lent were put into its tree: ``done.lent`` is SANDBOX, NAMESPACE or COPY, and None where
    nothing of them stands there. Decided once, where the places are put in order: what the
    machine can do may be another thing by the time the check has ended (lending asks a machine
    that could not mount again), and a run that had its install copied is not to be recorded as
    one that had it mounted."""
    done.lent = how
    return done


def lent_as(done):
    """How the check whose places ``done`` takes away was lent its install (_lent_as), or None."""
    return getattr(done, "lent", None)


def refusal(command, status, output):
    """The launcher's own word where ``command`` was started through it (launched) and it could not
    make its mounts: the line it printed, or None. The check's command was then never started,
    and its status and output are the launcher's."""
    from . import lent_mounts
    if status != lent_mounts.FAILED or list(command[:4]) != [sys.executable, "-I", "-S", str(LAUNCHER)]:
        return None
    return next((line for line in str(output or "").splitlines() if line.startswith(lent_mounts.SAID)), None)


def _unconfined(root, check, env, names, now):
    """How ``check`` runs outside the sandbox: as its command and environment are, and ``done``
    does nothing, where no cache directory is declared for it (``names``) or none of them is
    there. Where one is, the rule of the sides holds all the same: with a usable sandbox program
    the check runs as the account in everything but one thing, the directory of its side mounted
    over each cache directory (the machine's whole tree as it is, devices, network and processes
    included). Without one, or for a cache directory that no mount may stand over (_declared),
    the check is not started: OSError, with the directories, as for a command that cannot be
    launched. It would have written the directory the other side reads."""
    there = [name for name in dict.fromkeys(names) if isinstance(name, str) and os.path.isabs(name) and os.path.isdir(name)]
    lent = dependencies.of_check(check, now.get(dependencies.ON_CHECK, ()))
    if not there:
        if not lent:
            return list(check["argv"]), env, lambda: None
        # Directories an install left outside the tree (dependencies): mounted at their paths of the tree
        # where a sandbox program can do that and nothing else, copied there for the check's run where none can.
        # Never one that is, holds or lies in what a sandbox hides, mounted or copied.
        root, outer = confinement.real(root), program()
        hidden = confinement.outermost([*confinement.kept_back(),
                                        *map(confinement.real, confinement.private(runtime_guard.inherited()))])
        how = SANDBOX if outer is not None else lending()  # asked once for this check: it is put in order so
        if how == COPY:
            copied = dependencies.copied(root, lent, hidden)
            return list(check["argv"]), env, _lent_as(copied, COPY if copied.copies else None)
        standing = dependencies.lendable(root, lent, hidden)
        if not standing:
            return list(check["argv"]), env, lambda: None
        _launched(check, env, root)
        own = Path(tempfile.mkdtemp(prefix="nanolize-check-", dir=confinement.scratch()))
        if outer is None:
            # No sandbox program, and a kernel that lets the account mount for itself: the same mounts, made
            # by nanolize's own launcher for the check's process alone (lending).
            # The environment an install lies in is for reading too, at its own place: the check runs as the
            # account, and without this it could write the install it is lent, or what is kept of its reading.
            command = launched([*((home, home, False) for home in dependencies.homes(lent)),
                                *dependencies.bindings(standing, own)], check["argv"])
        else:
            command = [outer, "--dev-bind", "/", "/", *_for_reading(lent), *dependencies.mounts(standing, own),
                       "--chdir", str(root), "--die-with-parent", "--", *check["argv"]]
        return command, env, _lent_as(lambda: shutil.rmtree(own, ignore_errors=True), how)
    root, outer = confinement.real(root), program()
    hidden = confinement.outermost([*confinement.kept_back(),
                                    *map(confinement.real, confinement.private(runtime_guard.inherited()))])
    caches = _declared(there, [*hidden, root], confinement.temporary()) if outer is not None else []
    if len(caches) != len(there):
        raise PermissionError(errno.EPERM, "This check runs outside the sandbox, where "
                              + ("no sandbox program can put" if outer is None else "nothing may put")
                              + " a directory of its side in the place of a declared cache directory ("
                              + ", ".join(there) + "); it is not started with a cache both sides would write",
                              check["argv"][0])
    _launched(check, env, root)
    standing = dependencies.lendable(root, lent, hidden)  # before the check's own directory is made: it may refuse
    own = Path(tempfile.mkdtemp(prefix="nanolize-check-", dir=confinement.scratch()))
    command = [outer, "--dev-bind", "/", "/", *_stores(caches, check, root, now, own),
               *_for_reading(lent), *dependencies.mounts(standing, own),
               "--chdir", str(root), "--die-with-parent", "--", *check["argv"]]
    return command, env, _lent_as(lambda: shutil.rmtree(own, ignore_errors=True), SANDBOX if standing else None)


def confine(root, check, env, writable=(), borrowed=None):
    """How ``check`` runs in the tree ``root`` with the environment ``env``: (command, environment,
    done). ``done()`` is called when the process has ended; it removes the check's own temporary
    directory. ``writable`` are the verifier's directories for this run's reports, which the
    process writes; ``borrowed`` is what the verifier itself knows of a build copy inside
    ``root``: (the copy, the object stores it borrows from, the commit it was made at), of which
    the check sees what a check may see of a repository (git_view).

    Outside a sandbox (none usable here, switched off, or the check says ``"sandbox": "none"``)
    the command and the environment are the check's own and ``done`` does nothing, unless a cache
    directory is declared for the check (_unconfined).

    A command whose program is not there, or cannot be run, raises the error that starting it
    would raise (OSError): inside the sandbox the sandbox program would start and then fail, and a
    check that could not be launched would read as one that ran and failed."""
    # What is declared for the check: by itself, and by the job its block belongs to (TOLD).
    now = _now() or {}
    assets, caches = ([*(check.get(kind) or ()), *now.get(kind, ())] for kind in ("assets", "caches"))
    found = None if check.get("sandbox") == "none" else program()
    if found is None:
        return _unconfined(root, check, env, caches, now)
    root = confinement.real(root)
    checkout = git_worktree(root)
    launched = _launched(check, env, root)
    # What the job named as private, in the environment its checks are started from: a worker's own, or
    # the one a tool called by hand runs its checks in (runtime_guard.inherited).
    private = confinement.private(runtime_guard.inherited())
    hidden = confinement.outermost([*confinement.kept_back(), *map(confinement.real, private)])
    # Not what holds the tree itself or a report: a mount over it would be the tree's own again anyway.
    shown = [confinement.real(path) for path in writable]
    # What an install left outside the tree and this check finds at its paths (dependencies), found before
    # anything is made for the check: a directory that may not be lent keeps the check from starting.
    lent = dependencies.lendable(root, dependencies.of_check(check, now.get(dependencies.ON_CHECK, ())), [*hidden, *shown])
    # The check's temporary directories are its own: the machine's and the account's are not there.
    temporary = confinement.temporary()
    unseen = [*hidden, *temporary]
    needed = [path for path in _interpreter(launched, unseen) if confinement.under(path, [root, *shown]) is None]
    # What the manifest declares for its checks. An asset directory is mounted only where the sandbox would
    # replace it (a temporary directory): every other one is read through the machine's own mount.
    assets = [path for path in _declared(assets, [*hidden, root, *shown], temporary)
              if confinement.under(path, temporary) is not None]
    caches = _declared(caches, [*hidden, root, *shown], temporary)
    # Of a Git repository the tree belongs to or borrows from: what a check may read of it (git_view).
    repository, stores = git_view.binds(checkout, private, hidden, unseen, borrowed)
    # What the check writes as its temporary files, beside the job's other trees (confinement.scratch).
    own = Path(tempfile.mkdtemp(prefix="nanolize-check-", dir=confinement.scratch()))
    (own / HOME).mkdir()
    command = [found, "--ro-bind", "/", "/", "--dev", "/dev"]
    for device in sorted(path for pattern in DEVICES for path in glob.glob(pattern)):
        command += ["--dev-bind", device, device]
    command += [*confinement.PROCESSES[confinement.processes(found)], "--unshare-ipc", "--bind", str(own), "/tmp"]
    for path in temporary:
        if path != confinement.real("/tmp") and path != Path(path.anchor) and path.is_dir():
            command += ["--tmpfs", str(path)]
    if check.get("network") is not True:
        command.append("--unshare-net")
    covers = [path for path in hidden if path.is_dir()]
    for path in hidden:
        if path in covers:
            command += ["--tmpfs", str(path)]
        elif path.exists():
            command += ["--ro-bind", os.devnull, str(path)]
    for path in sorted({*needed, *assets}, key=lambda item: (len(item.parts), str(item))):
        command += ["--ro-bind", str(path), str(path)]
    if checkout != root:
        command += ["--ro-bind", str(checkout), str(checkout)]
    for source, target in sorted(set(repository), key=lambda item: (len(item[1].parts), str(item[1]))):
        command += ["--ro-bind", str(source), str(target)]
    command += ["--bind", str(root), str(root)]
    for path in shown:
        command += ["--bind", str(path), str(path)]
    command += _stores(caches, check, root, now, own)  # the directory of the check's side, where each cache directory is
    # What an install left outside the tree, at its paths of this tree (dependencies): over the tree, for reading.
    command += dependencies.mounts(lent, own)
    for path in covers:  # what stands over a hidden directory stays empty
        if path not in {root, *needed, *shown}:
            command += ["--remount-ro", str(path)]
    command += ["--chdir", str(root), "--die-with-parent", "--", *check["argv"]]
    # The check's own values stand; what it inherited of the account's places does not.
    stated = check.get("env", {})
    made = {name: value for name, value in env.items() if name not in confinement.OUTSIDE or name in stated}
    if "HOME" not in stated:
        made["HOME"] = "/tmp/" + HOME
    if "TMPDIR" not in stated:
        made["TMPDIR"] = "/tmp"
    def done():
        shutil.rmtree(own, ignore_errors=True)
        git_view.release(stores)

    return command, made, _lent_as(done, SANDBOX if lent else None)
