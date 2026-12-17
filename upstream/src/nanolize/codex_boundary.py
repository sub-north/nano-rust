# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For the Codex command line only: what a Codex session that nanolize starts may read.

``codex exec --sandbox workspace-write`` limits where a session's commands write and nothing
they read. An author's workspace lies in its job's directory, so the baseline with every expected
output, the worktrees with the original's source and tests and the plan lie
beside it, and the original repository and the saved sessions of the agents that read it a few
directories away. A read-only session (a controller, the review page's chat) reads as much.

So nanolize does not run such a command as it was given (launch). The session runs under a
Codex permission profile made for the call: the built-in profile of the sandbox mode the
command names (``:workspace`` or ``:read-only``) with the private paths denied and the session's
own workspace opened again. The harness names the private paths itself: the job state, the
original repository (private_paths), where the coding agents keep their sessions
(session_stores) and where the account keeps its logins (logins). The command the owner gave
stays what the job records; only what is run changes, after the argv guard has looked at the
owner's own arguments, which may not name those paths.

Only ``codex exec`` with one of those two sandbox modes is rewritten. Another mode, the option
that turns the sandbox off, a permission profile of the owner's own and a command that names no
mode at all are the owner's choice of confinement and stay as they are.

Every ``codex exec`` that nanolize starts also ignores what its workspace says about agents
(ignored): a workspace is a copy of the repository or of a candidate, and a candidate is written
by the party that a judge's session judges.

A job proves the boundary before any work depends on it (at_job_start): a command in the
sandbox its sessions get must not read or write a file of the job's directory and must be able
to use its workspace. A job whose Codex fails that waits for its owner, as after a failed trial
of its runners.

What was measured on codex-cli 0.166.0, and why the profile is as it is:

- A dotted ``-c`` key breaks at a dot in a path, so the rules are passed as one inline table.
- A rule must name a real path: a symbolic link on the way to a denied directory keeps the
  sandbox from starting, and so does a rule that names a symbolic link itself, whatever it
  points to (codex-cli 0.172.0: ``No such file or directory``). A link needs no rule: what a
  command reads through it is what the rules say of the place it points to.
- Below a denied directory only ``write`` opens a directory again; ``read`` leaves it out of
  sight. So the workspace of a read-only session is opened with ``write`` too: it is the one
  place such a session can write, and the harness compares it before and after the call. For
  the same reason nothing else below a private path can be opened for reading only (kept).
- ``$TMPDIR`` is a writable root of ``:workspace`` and counts before a denied directory above
  it: with ``TMPDIR`` above a job's directory the whole job was readable and writable again. So
  a session that may write gets a ``TMPDIR`` of its own, made for the call (the caller's, see
  execution._run_author and effort_runner.run_agent).
- ``/tmp`` is a writable root of ``:workspace`` too, and every session of the account read and
  wrote it: what a test designer left there an author could read, and with the two jobs of a pair
  running at once (nanolize.pair) what an author wrote there a designer could read while the
  tests were still being made. A deny rule on ``/tmp`` itself is honored (no read, no write, no
  listing), and the session's own ``TMPDIR`` and its workspace, opened with ``write``, work below
  it. So the machine's temporary directories are denied to every session (shared_temporary).
- A denied path below another denied path keeps the sandbox from starting (its mount point
  cannot be made in what the first rule left read-only). The rules therefore name the outermost
  denied paths only (rules); what lies below one is closed with it.
- A denied path that does not exist when the session starts: below a directory the session may
  write (``/tmp``, where that is not denied whole) Codex puts an empty file of its own in the
  path's place for as long as the session runs. The session then cannot make the path and does
  not see what another process would make there, and no other process can make a directory
  there meanwhile. Below a directory the session may only read, nothing stands in its place:
  the session cannot make it, but reads it once another process has made it. A path that is
  there when the session starts is closed in both cases. So what must be closed has to be
  there first, or lie below something that is closed.
- Codex starts every command of a session by running its own program again inside the sandbox.
  A profile that denies the directory the program lies in ends each command before it starts
  (``bwrap: execvp <program>: Permission denied``), and the session reports that it could change
  nothing and ends with exit status 0 (met on codex-cli 0.172.0, whose standalone installation
  lies in the account's Codex directory, in a worker whose ``CODEX_HOME`` named another one: the
  account's directory was then one of the logins, denied whole). The directory is not opened
  around the program for that: its entries change while sessions run, a file made in it after a
  session started was readable to the session (a login written meanwhile), and every entry
  denied around a way is a mount point that the account's own Codex could not replace or
  unlink for as long as any session ran (both measured, 0.172.0). It stays denied whole. A job
  proves the boundary at every launch of a worker, whose environment is not the first
  launch's, and a launch whose program lies in a path its sessions are denied waits for its
  owner with what to do (at_job_start: ``program_closed``).
- A project's own ``.codex/config.toml`` is loaded once Codex trusts the directory, and
  ``codex exec`` records every directory it is started in as trusted: a second session there
  started the MCP server command the workspace named, outside the sandbox. ``AGENTS.md`` and the
  skills of a workspace are read by the first session already.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile

from . import confinement

ENVIRONMENT = confinement.PRIVATE  # in the process of a runner of nanolize's own: the private paths (environment)
PROFILE = "nanolize_session"  # the permission profile of one call
# In Codex's own directory: what its sessions said and read. Its saved and archived sessions, its
# history and the index of its sessions, the copies it keeps of its databases, its logs and its
# settings (the projects it trusts, by path), and the databases themselves, which hold what the
# tools of every session printed and where every session worked.
STORES = ("sessions", "archived_sessions", "history.jsonl", "session_index.jsonl", "db-backups", "log", "config.toml")
STORE_PATTERNS = ("thread_history*", "logs_*.sqlite*", "state_*.sqlite*", "memories*")
BASES = {"workspace-write": ":workspace", "read-only": ":read-only"}  # the built-in profile of a sandbox mode
RECORD = "codex-boundary.json"  # in a job directory: the latest launch's proof, with what Codex printed when it failed
BY_HAND = "codex-boundary.by-hand.json"  # beside it: the proof of the latest call by hand, which is no launch's
TIMEOUT = 120.0  # seconds one command of the proof may take
MAX_KEPT = 200  # entries a private directory may have beside the way to what stays readable in it (kept)
MAX_CONFIG = 64 * 1024 * 1024  # bytes of a job's saved configuration that is read for its paths
JOB_ID = re.compile(r"[a-f0-9]{32}\Z")
# Beside the ``jobs`` directory of a review's state, and as private as it (state_paths): the reviews and
# the run pages, the structure indexes (codegraph_tool.STORE), the whole reports of the scope checks
# of the run's plans (scope_check.PLAN_REPORTS) and the input worktrees (input_branch.DIRECTORY), each
# of which is an original with its tests: the one a job runs from is private as its repository, and
# an earlier run's in the same state would otherwise be open to a later job's authors.
BESIDE = ("reviews", "runs", "code-index", "scope-checks", "input")
# Roles whose workspace is a copy of the repository or of a candidate: they run the project's
# tests, so the environment of a check's interpreter stays readable for them where it lies in
# the original repository. Never for an author or a controller, which must not read the original:
# an environment holds whatever was installed in it.
REPOSITORY_ROLES = frozenset({"test_designer", "test_reviewer", "examiner", "solver", "judge"})
# Options of codex and of codex exec that take a value, as the next item or attached to them.
_VALUED = frozenset({"-c", "--config", "--enable", "--disable", "-i", "--image", "-m", "--model", "--local-provider",
                     "-p", "--profile", "-s", "--sandbox", "-C", "--cd", "--add-dir", "--thread-source",
                     "--cyber-access-program", "--output-schema", "--color", "-o", "--output-last-message", "--remote",
                     "--remote-auth-token-env", "-a", "--ask-for-approval"})
_OFF = frozenset({"--dangerously-bypass-approvals-and-sandbox", "--yolo"})  # the owner runs it without a sandbox
_ALIAS = {"--full-auto": "workspace-write"}  # an option that names a sandbox mode without saying its name
# An item that names a sandbox mode, wherever it stands in a command.
_NAMES_MODE = re.compile(r"-s($|=|[a-z])|--sandbox($|=)|--full-auto$|(-c|--config)\b.*sandbox_mode|\s*sandbox_mode\s*=")
# After the prompt, where nanolize reads no option: an item that decides a session's confinement, by itself
# or (a ``-c``) with the item after it.
_CONFINES = re.compile(r"-s($|=|[a-z])|--sandbox($|=)|--full-auto$|--yolo$|--dangerously-bypass-approvals-and-sandbox$"
                       r"|(-p|--profile)($|=)|\s*(sandbox_mode|default_permissions|permissions\.)")
_SETTING = re.compile(r"(-c|--config)(=|$)|-c\S")
# What the proof runs in the sandbox, in the workspace: "$1" is a file of the job's directory,
# "$2" a path beside it. Each line is tried whatever the one before did.
_SCRIPT = 'cat "$1"; echo; cat seen; echo; echo written > "$2"; echo written > made; echo end'
# And where a temporary directory is closed to the session: "$3" is a file in it, "$4" a path beside that file.
_SHARED_SCRIPT = 'cat "$3"; echo; echo written > "$4"; ' + _SCRIPT


def _real(path):
    return os.path.realpath(os.path.expanduser(str(path)))


def _within(path, other):
    """Whether ``path`` is ``other`` or lies in it (two real paths)."""
    return path == other or path.startswith(other.rstrip(os.sep) + os.sep)


def _unique(paths):
    return list(dict.fromkeys(paths))


def _parsed(argv):
    """How ``argv`` starts Codex, or None when it is not ``codex exec`` on a POSIX machine: where
    ``exec`` stands, the sandbox mode its options name (None for none: the sandbox option's, the
    last one of several, and without one the ``sandbox_mode`` a ``-c`` sets, which the option
    overrides), the items that name a mode, and whether the owner chose the session's
    confinement by other means (no sandbox, or a permission profile of their own).

    Only options that stand before the prompt are read. A command that names a sandbox mode, takes
    the sandbox away or names a permission profile where this does not read it (after the prompt,
    after an option that takes several values) is refused (ValueError): Codex would run it that
    way, and nanolize would start it as the command it read, with a boundary that is not the
    session's or with none and no proof of one."""
    if os.name != "posix" or not argv or Path(argv[0]).name != "codex":
        return None
    at, mode, setting, named, own, index = None, None, None, [], False, 1
    while index < len(argv):
        item = argv[index]
        if item == "--" or item == "-" or not item.startswith("-"):
            if at is None and item in ("exec", "e"):
                at, index = index, index + 1
                continue
            break  # the prompt, or another subcommand
        if item.startswith("--"):
            name, joined, value = item.partition("=")
            value = value if joined else None
        else:
            name, value = item[:2], item[2:] or None
            if value is not None and value.startswith("="):  # -s=read-only, as the command line takes it
                value = value[1:]
        count = 1
        if name in _VALUED and value is None:
            value, count = (argv[index + 1] if index + 1 < len(argv) else ""), 2
        if name in _ALIAS:
            mode = _ALIAS[name]
            named.append((index, count))
        elif name in ("-s", "--sandbox"):
            mode = value
            named.append((index, count))
        elif name in ("-c", "--config"):
            key, _, text = (value or "").partition("=")
            key = key.strip()
            if key == "sandbox_mode":
                setting = text.strip().strip("\"'")
                named.append((index, count))
            elif key in ("default_permissions", "permissions") or key.startswith("permissions."):
                own = True
        elif name in _OFF:
            own = True
        index += count
    if at is None:
        return None
    read = {position + step for position, count in named for step in range(count)}
    end = argv.index("--") if "--" in argv else len(argv)  # what follows it is the prompt, whatever it looks like
    unread = [item for position, item in enumerate(argv[:end]) if position not in read and _NAMES_MODE.match(item)]
    for position in range(index, end):  # from where the reading stopped
        item, following = argv[position], argv[position + 1] if position + 1 < end else ""
        if item not in unread and (_CONFINES.match(item) or (
                _SETTING.match(item) and re.search(r"sandbox|permissions", item + " " + following))):
            unread.append(item)
    if unread:
        raise ValueError("The Codex command names a sandbox mode where nanolize does not read it (" + " ".join(unread)
                         + "). Put the options that decide a session's confinement right after `exec`, before the "
                         "prompt, as `--sandbox <mode>`")
    return {"exec": at, "mode": setting if mode is None else mode, "named": named, "own": own}


def mode(argv):
    """The sandbox mode of a Codex command that nanolize confines ("workspace-write" or
    "read-only"), or None for any other command."""
    found = _parsed(argv)
    return found["mode"] if found and not found["own"] and found["mode"] in BASES else None


def state_paths(state_root):
    """The private state around ``state_root``, the directory an ExecutionController keeps its
    jobs in: the directory itself and, where it is the ``jobs`` directory of a review's state, the
    reviews and the run pages beside it, whose records hold the tokens of their control channels,
    the structure indexes (codegraph_tool.STORE), which hold the names, signatures and
    docstrings of the whole original, its tests included, the whole reports of the scope
    checks of the run's plans (scope_check.PLAN_REPORTS), which name the original's files, lines
    and names, tests among them, and the input worktrees (input_branch.DIRECTORY), which are
    originals with their tests (BESIDE)."""
    state = Path(_real(state_root))
    beside = [state.parent / name for name in BESIDE] if state.name == "jobs" else []
    return _unique([str(state), *map(_real, beside)])


def _state(job_dir):
    """The private state a job's directory lies in: the directory that holds it, with every job
    beside it, and the whole state where the job is an ExecutionController's (state_paths). A
    fork where job_debug.fork puts one unless told otherwise (``<state>/forks/<job id>-<suffix>``,
    beside the ``jobs`` directory) is taken as a job is: its sessions are kept from the whole
    state, the job it was forked from and the structure indexes included, and not from the
    other forks alone."""
    jobs = Path(_real(job_dir)).parent
    registered = jobs.name in ("jobs", "forks") and os.path.lexists(jobs.parent / "registry.lock")
    return state_paths(jobs.parent) if registered else [str(jobs)]


def repository_of(root):
    """The real paths beside the checkout ``root`` that hold what is kept from a job whose
    original is ``root``: the folder its user works in, where ``root`` is the input worktree
    nanolize made from it, and the Git directory its objects live in, where that is not the
    checkout's own ``.git`` directory. [] for a checkout that is the user's own folder and holds
    its own repository, and for a directory that is none.

    The run's input worktree is the case (input_branch): a job's original is then a worktree in
    the state directory, while the folder the user started nanolize in holds the same source, the
    original's tests and, with its Git directory, the objects of every tree of the job. Whatever
    is kept from "the original" has to be kept from that folder too, as it was while the folder
    itself was the original.

    The folder is the one nanolize's own record names (input_branch.recorded: the ``repository``
    that open_input was given), never one that Git's links lead to: the user's folder may itself
    be a linked worktree of their repository, a submodule's checkout or a checkout with a
    separate Git directory, and the repository's main working tree is then another folder, which
    the run never touched and which holds the place the user keeps their own runs in. The Git
    directory is the one Git answers for the checkout (``rev-parse --git-common-dir``), however
    the checkout is linked to it (absolutely, or relatively as worktree.useRelativePaths has
    it); where Git cannot be asked, the one the worktree's own link names (git_view.places).
    Looked for from ``root`` or the first directory above it that has a ``.git`` entry: a
    project may be a directory of a larger repository."""
    import subprocess

    from .git_view import places
    from .input_branch import recorded
    from .repository import run_git
    path = Path(_real(root))
    top = next((place for place in (path, *path.parents) if os.path.lexists(place / ".git")), None)
    if top is None:
        return []
    found = []
    saved = recorded(top)
    if saved is not None:
        found.append(_real(saved["repository"]))
    try:
        asked = run_git(top, "rev-parse", "--git-common-dir", timeout=30)
        common = os.path.join(str(top), os.fsdecode(asked.stdout).strip()) if asked.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        common = None
    if common is None:
        linked = places(top)
        common = None if linked is None else str(linked[1])
    if common is not None and not _within(_real(common), str(top)):
        found.append(_real(common))
    return _unique(found)


def private_paths(config):
    """What the harness itself names as private for the sessions of the job ``config`` (or of
    the settings a runner trial takes, which name nothing): the directory that holds the job's
    directory, with every job beside it, the original repository (and, where that is the run's
    input worktree or does not hold its own repository, the folder its user works in and the
    Git directory its objects live in: ``original_repository`` of the configuration, which the
    review recorded when it started, or repository_of for a configuration without it), and the
    directory in which the job's checks make their temporary trees (confinement.scratch_of). These are the paths a
    runner's arguments may not name (execution._runner_argv_exposes). Where the job is an
    ExecutionController's (``<state>/jobs/<job id>``, in a state with the controller's registry),
    the whole state is private (state_paths). Real paths; the agents' session stores are not
    among them (session_stores).

    A job of a pair (``config["pair"]``, see nanolize.pair) names its partner's as well: the
    partner's state, the repository the partner runs on and the partner's temporary trees. The
    main job's repository and trees hold the tests, which no author of the draft job may read;
    the draft job's hold what its authors wrote, which nothing that designs the main job's tests
    may read.

    A fork (``config["fork_of"]``, see job_debug.fork) names the state of the job it was forked
    from as well: a fork may lie anywhere its owner put it, and the job it copies keeps the
    original's tests in its worktrees and the records of its scope check, its scope baseline and
    its structure beside them, in a state that holds the structure indexes too. Not that job's
    temporary trees: the first directory for trees among a job's private paths is the one its
    own checks use and remove (confinement.scratch), and a fork that has none of its own (one
    under a name that is no job id, of a job that settled none) must not take its source's."""
    found, trees = [], []

    def scratch(job_dir, settled):
        """Where the job at ``job_dir`` makes its temporary trees: as its configuration settled it when
        the job was made (``settled``), so every launch and every call by hand names the same place
        whatever temporary directory its own process has; else by this process's (a job made before
        that was settled, or one that is no ExecutionController's). A job's directory is named by its
        id (a fork's starts with it); a trial's is no job's and runs no check."""
        name = Path(_real(job_dir)).name
        if isinstance(settled, str) and os.path.isabs(settled):
            return settled
        return confinement.scratch_of(name) if re.match(r"[a-f0-9]{32}", name) else None

    if config.get("job_dir"):
        found += _state(config["job_dir"])
        trees.append(scratch(config["job_dir"], config.get("scratch")))
    fork = config.get("fork_of")
    if isinstance(fork, dict) and isinstance(fork.get("job_dir"), str) and os.path.isabs(fork["job_dir"]):
        found += _state(fork["job_dir"])
    if config.get("root"):
        named = config.get("original_repository")
        found += [_real(config["root"]), *(map(_real, named) if isinstance(named, (list, tuple))
                                           else repository_of(config["root"]))]
    pair = config.get("pair")
    if isinstance(pair, dict):
        if isinstance(pair.get("partner_job_dir"), str):
            found += _state(pair["partner_job_dir"])
            trees.append(scratch(pair["partner_job_dir"], pair.get("partner_scratch")))
        if isinstance(pair.get("partner_root"), str):
            found += [_real(pair["partner_root"]), *repository_of(pair["partner_root"])]
    # After what the job always named, its own first (confinement.scratch takes the first).
    found += [_real(path) for path in trees if path is not None]
    return _unique(found)


def session_stores():
    """Where the coding agents of this account keep what their sessions said and read: of Codex's
    own directory what STORES and STORE_PATTERNS name, as far as it is there now, and Claude
    Code's whole directory (its transcripts, the copies of the files a session edited, its
    settings). A Codex session's commands need none of it: Codex itself reads its configuration,
    its databases and its login outside the sandbox. What it keeps for the commands themselves
    (the snapshot of the shell they start in) stays readable."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    found = [home / name for name in STORES]
    try:
        found += sorted(path for pattern in STORE_PATTERNS for path in home.glob(pattern))
    except OSError:
        pass
    # Claude Code's directory in the home directory, and the one the account names: it may have both.
    found += [Path.home() / ".claude", *([Path(os.environ["CLAUDE_CONFIG_DIR"])] if os.environ.get("CLAUDE_CONFIG_DIR") else [])]
    return _unique(map(_real, found))


def logins():
    """Where this account keeps its logins, its keys and what its shells remember, as far as they
    exist: what every sandbox of nanolize's keeps back (confinement.kept_back), without Codex's own
    directory, of which the login file alone is named here. Codex keeps what a session's commands
    run with in that directory, and reads its login itself, outside the sandbox. A Codex
    session's commands have no network to send a key over; an author has no business reading one."""
    home = Path(_real(os.environ.get("CODEX_HOME") or Path.home() / ".codex"))
    found = [path for path in confinement.kept_back()
             if (path.exists() or path.is_symlink()) and path != home and not path.is_relative_to(home)]
    return _unique(map(str, [*found, *([home / "auth.json"] if (home / "auth.json").is_file() else [])]))


def shared_temporary():
    """The machine's temporary directories and the account's (confinement.temporary), at their real
    places: where any session of the account could leave a file and any other find it, a test
    designer's for an author, and an author's for a designer of the other job of a pair. A session
    has a temporary directory of its own (its TMPDIR), so these are closed to it. Not one that holds
    the home directory or is the file system's root: an account that points TMPDIR there has no
    temporary directory to close."""
    home = _real(Path.home())
    return [str(path) for path in confinement.temporary()
            if path != Path(path.anchor) and not _within(home, str(path))]


def index_builds():
    """The directories in which a build of a structure index copies the whole original, tests
    included (confinement.index_builds), as far as they are there, at their real places. They
    lie in a temporary directory, which is closed whole with the others (shared_temporary)
    except where it holds the home directory or something stays readable in it for the session
    (rules); there the rule for the directory itself closes it. Only one that is there is named:
    a rule for a directory that is not there closes nothing a build makes later, or stands in
    the build's way (see the module docstring). A build never removes the directory, so it is
    there from the account's first build on."""
    return [path for path in map(_real, confinement.index_builds()) if os.path.lexists(path)]


def withheld():
    """What no Codex session's commands read, whatever job it works for: the agents' saved sessions
    (session_stores), the account's logins (logins), the temporary directories every session of
    the account shares (shared_temporary), and the directories of the structure index builds
    that are there (index_builds)."""
    return _unique([*session_stores(), *logins(), *shared_temporary(), *index_builds()])


def environment(private, argv):
    """The variables in which the runner ``argv`` is told what the harness names as private, or
    nothing. Only a runner of nanolize's own is told (the adapters in nanolize.runners, which
    confine their sessions and hide these paths from them): a job keeps the place of the original
    out of everything it hands an author, and the session of a runner that confines nothing
    would read it in its environment.

    Two variables (confinement.told). The adapter reads confinement.PRIVATE_JSON, one array that
    keeps each path whole, whatever characters it holds (confinement.private). ENVIRONMENT holds
    the same paths the way every nanolize before wrote them, separated like PATH: a role's or a
    controller's adapter is the one installed for the interpreter its command names, and where
    that is an installation from before (a study or a job that froze its command and was
    continued after an upgrade into a new environment), it knows this variable alone and hides
    from it what it always hid. A path that is no text (bytes that are not UTF-8) is left out of
    ENVIRONMENT and stays in the array: a role's call keeps what it hands over in its record,
    which holds text, and that path there ended the call before it began."""
    from .runners import started_module
    started = started_module(list(argv))
    own = bool(started) and started["module"].startswith("nanolize.runners.")
    if not (private and own):
        return {}
    told = confinement.told(private)

    def text(path):
        try:
            path.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True

    # And the directories its job's checks are lent (dependencies), which its sessions find at the same
    # paths of their workspace: nothing where the job lends none.
    from . import dependencies
    return {**told, ENVIRONMENT: os.pathsep.join(path for path in map(str, private) if text(path)),
            **dependencies.for_sessions()}


@functools.lru_cache(maxsize=16)
def _saved(path, _size, _changed):
    """The original repository of the job whose saved configuration is ``path``, the
    environments of its checks' interpreters that lie in that repository, its part in a pair
    as (key, value) items (private_paths reads the partner's directory and repository from it),
    and for a fork (the directory it names as its own, the directory of the job it was forked
    from), else None; read once for each version of the file (a configuration holds the job's
    whole manifest)."""
    try:
        if os.path.getsize(path) > MAX_CONFIG:
            raise ValueError("A job's saved configuration exceeds its size bound")
        with open(path, encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError):
        config = None
    if not isinstance(config, dict) or not isinstance(config.get("root"), str):
        return None, (), (), None, None  # no configuration a worker could run a job from: the state alone is named
    pair = config.get("pair") if isinstance(config.get("pair"), dict) else {}
    named = tuple((key, value) for key, value in sorted(pair.items()) if isinstance(value, str))
    # Where the job's temporary trees were settled to lie rides along under a key no pair has.
    settled = (("", config["scratch"]),) if isinstance(config.get("scratch"), str) else ()
    source = config["fork_of"].get("job_dir") if isinstance(config.get("fork_of"), dict) else None
    fork = (config["job_dir"], source) if isinstance(source, str) and isinstance(config.get("job_dir"), str) else None
    # What the review recorded beside the original (private_paths), or None for a job saved without it.
    beside = config.get("original_repository")
    beside = tuple(beside) if isinstance(beside, list) and all(isinstance(path, str) for path in beside) else None
    return _real(config["root"]), tuple(check_environments(config)), named + settled, fork, beside


def check_environments(config):
    """The Python environments of the interpreters a job's checks run with, where they lie in the
    original repository (an owner's ``.venv`` in the checkout), or in the repository the original
    is a linked worktree of (repository_of: the folder its user works in, which is private like
    the original): real paths. An environment is the directory with ``pyvenv.cfg`` above the
    interpreter's ``bin``."""
    if not isinstance(config.get("root"), str):
        return []
    root, found = _real(config["root"]), []
    named = config.get("original_repository")
    bases = [root, *(map(_real, named) if isinstance(named, (list, tuple)) else repository_of(root))]
    manifest = config.get("manifest") if isinstance(config.get("manifest"), dict) else {}
    template = (config.get("check_validation") or {}).get("test_template") or {}
    checks = [*(manifest.get("checks") or []), *(config.get("candidate_checks") or []),
              *(config.get("prepare_checks") or []), template]
    for check in checks:
        argv = check.get("argv") if isinstance(check, dict) else None
        if not isinstance(argv, list) or not argv or not isinstance(argv[0], str) or not os.path.isabs(argv[0]):
            continue
        home = os.path.dirname(os.path.dirname(os.path.abspath(argv[0])))  # not resolved: bin/python is a link
        if os.path.isfile(os.path.join(home, "pyvenv.cfg")):
            home = _real(home)
            if any(home != base and _within(home, base) for base in bases):
                found.append(home)
    return _unique(found)


def _read_saved(directory):
    """_saved for the configuration a job's ``directory`` holds, or None where it holds none."""
    saved = directory / "config.json"
    try:
        status = saved.stat()
    except OSError:
        return None
    return _saved(str(saved), status.st_size, status.st_mtime_ns) if saved.is_file() else None


def _job_of(path):
    """The job in whose directory the real ``path`` lies, with what its saved configuration says
    (_saved): (the job's directory, that), or None for a path outside every job. A job's directory
    is ``<state>/jobs/<job id>``. A fork's is wherever its owner put it (job_debug.fork: by
    default ``<state>/forks/<job id>-<suffix>``), so a fork is known by what it holds: a saved
    configuration that names the directory as the job's own and the job it was forked from.

    A job's directory is looked for first, over every directory above the path, as it always
    was: no file that lies in a job's directory can make a part of it pass for a fork, whose
    state would be that part alone."""
    above = (path, *path.parents)
    for parent in above:
        if JOB_ID.fullmatch(parent.name) and parent.parent.name == "jobs":
            found = _read_saved(parent)
            if found is not None:
                return parent, found
    for parent in above:
        found = _read_saved(parent)
        if found is not None and found[3] is not None and _real(found[3][0]) == str(parent):
            return parent, found
    return None


def of_run(run_dir, role=None):
    """(private, readable) for a role's call whose record lies at ``run_dir``: the private paths
    of the job in whose directory it lies (private_paths; a fork is a job here, wherever it
    lies: _job_of) and, for a role that works on a copy of the repository (REPOSITORY_ROLES),
    the environments that stay readable in the original (check_environments). ([], []) for a
    call outside every job."""
    job = _job_of(Path(_real(run_dir)))
    if job is None:
        return [], []
    job, (root, environments, named, fork, beside) = job
    pair, settled = {key: value for key, value in named if key}, dict(named).get("")
    return (private_paths({"job_dir": str(job), **({"root": root} if root else {}),
                           **({"original_repository": list(beside)} if beside is not None else {}),
                           **({"pair": pair} if pair else {}), **({"scratch": settled} if settled else {}),
                           **({"fork_of": {"job_dir": fork[1]}} if fork else {})}),
            list(environments) if role in REPOSITORY_ROLES else [])


def local_pair(run_dir):
    """Whether the call whose record lies at ``run_dir`` is one of a job of a local pair (pair.here:
    two jobs on one machine), and then how the pair keeps its sessions' processes apart
    (pair.ISOLATED or pair.BY_INSTRUCTION, as its record says): read from the saved configuration
    of the job in whose directory the record lies, as of_run reads the job's private paths. Such
    a call's session is told about other processes (effort_runner.as_sent), and where the pair's
    sessions are isolated a Codex session is started in a process space of its own (launch).
    None for a call of any other job and for a call outside every job (a trial before a job, the
    review page's chat)."""
    from . import pair
    job = _job_of(Path(_real(run_dir)))
    record = dict(job[1][2]) if job is not None else {}
    return record.get(pair.PROCESSES, pair.BY_INSTRUCTION) if record.get(pair.PLACE) == pair.HERE else None


def _kept(directory, readable):
    """What is denied of the private ``directory`` so that the ``readable`` paths in it stay in
    sight: the directory whole when none of them lies in it, else every entry that lies beside
    the way to one, level by level (Codex opens nothing for reading below a denied directory).
    The entries are those of now, so this serves only a directory whose entries do not change
    while a session runs: the original repository. With more than MAX_KEPT entries, or a
    directory that cannot be listed, the directory is denied whole and nothing in it stays
    readable. A symbolic link
    among the entries is not named: a rule that names one keeps the sandbox from starting, and
    the link holds nothing itself (what it points to is closed or open by the rule of that
    place: another entry here, the way itself, or a path outside this directory)."""
    inside = [path for path in readable if path != directory and _within(path, directory)]
    if not inside:
        return [directory]
    denied, pending = [], [directory]
    try:
        while pending:
            current = pending.pop()
            for entry in sorted(os.listdir(current)):
                path = os.path.join(current, entry)
                if path in inside or os.path.islink(path):
                    continue
                if any(_within(kept, path) for kept in inside):
                    pending.append(path)
                else:
                    denied.append(path)
                if len(denied) > MAX_KEPT:
                    return [directory]
    except OSError:
        return [directory]
    return denied


def _string(text):
    """``text`` as a TOML basic string, which is what Codex parses the value of ``-c`` as."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("A path that is not UTF-8 cannot be named in a Codex permission profile") from None
    # JSON's escapes are TOML's; JSON leaves U+007F as it is, and TOML does not take it so.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _program(program):
    """Where the Codex program ``program`` (a command's first word) really lies: its file, or
    None where no such program is on this machine or none is named."""
    found = shutil.which(program) if program else None
    return _real(found) if found else None


def rules(workspace, private, temporary=None, readable=()):
    """The filesystem rules of one call's profile, {real path: "deny" or "write"}: every private
    path denied (around what stays readable in it: _kept), then the session's workspace and its
    temporary directory opened for writing. A private path that is the workspace or lies in it
    is the session's own and is not denied.

    Nothing is opened for the Codex program a session runs. Where it lies in a private path, no
    command of the session starts; the proof of the launch finds that and says what to do
    (at_job_start).

    Of the denied paths only the outermost are named: one that lies in another is closed with it,
    and a rule for it would keep the sandbox from starting (see the module docstring). A job of a
    pair names such paths (the second clone lies in the state), and so does any job whose state
    lies in the temporary directory. A shared temporary directory (shared_temporary) in which
    something stays readable for the session is not denied."""
    opened = [_real(workspace)] + ([_real(temporary)] if temporary is not None else [])
    kept = _unique(map(_real, readable))
    shared, denied = set(map(_real, shared_temporary())), []
    for path in _unique(map(_real, private)):
        if any(_within(path, own) for own in opened):
            continue
        if path in shared and any(_within(item, path) for item in kept):
            # Something stays readable for this session in a temporary directory (a throwaway job whose
            # original, with the environment of its checks, lies there). Its entries change all the time,
            # so it cannot be denied around that (_kept): it stays open for this session, as it was.
            continue
        denied += _kept(path, kept)
    denied = _unique(denied)
    found = {path: "deny" for path in denied
             if not any(other != path and _within(path, other) for other in denied)}
    for own in opened:
        found[own] = "write"
    return found


def profile(kind, workspace, private, temporary=None, readable=()):
    """The ``-c`` options that give a Codex command the profile of one call: ``kind`` is the
    sandbox mode it replaces. They are the same for ``codex exec`` and for ``codex sandbox``,
    which is how a job proves them (at_job_start)."""
    table = "{" + ",".join(_string(path) + "=" + _string(rule)
                           for path, rule in rules(workspace, private, temporary, readable).items()) + "}"
    return ["-c", "default_permissions=" + _string(PROFILE),
            "-c", "permissions." + PROFILE + ".extends=" + _string(BASES[kind]),
            "-c", "permissions." + PROFILE + ".filesystem=" + table]


def ignored(workspace):
    """The options with which a ``codex exec`` session takes nothing its workspace says about
    agents: no ``AGENTS.md`` (project documents of no bytes), no list of skills, no execpolicy
    rules, and the workspace an untrusted project, so that its own ``.codex`` configuration (MCP
    servers, hooks, features) is not loaded, whatever an earlier session there made Codex record."""
    names = _unique([os.path.abspath(str(workspace)), _real(workspace)])
    untrusted = "{" + ",".join(_string(name) + "={trust_level=" + _string("untrusted") + "}" for name in names) + "}"
    return ["--ignore-rules", "-c", "project_doc_max_bytes=0", "-c", "skills.include_instructions=false",
            "-c", "projects=" + untrusted]


def launch(argv, workspace, private=(), *, temporary=None, readable=(), apart=False):
    """``argv`` as nanolize runs it for a session in ``workspace``. A command that is not ``codex
    exec`` is returned as it is. A ``codex exec`` gets the options of ignored; one with a sandbox
    mode nanolize confines (mode) loses the options that name the mode and gets the profile of
    the call instead: ``private`` denied, the workspace and ``temporary`` (the session's own
    TMPDIR, for a session that may write) opened, ``readable`` kept in sight (see rules).
    ``apart``: the session is one of a local pair whose sessions are isolated (local_pair), and
    the ``codex exec`` is started in a process space of its own (in_own_processes). A command of
    another program is left as it is here too: a Claude Code adapter makes that space itself."""
    found = _parsed(argv)
    if found is None:
        return list(argv)
    added, dropped = ignored(workspace), set()
    if not found["own"] and found["mode"] in BASES:
        added += profile(found["mode"], workspace, private, temporary, readable)
        dropped = {index + step for index, count in found["named"] for step in range(count)}
    kept = [item for index, item in enumerate(argv) if index not in dropped]
    at = found["exec"] - sum(index < found["exec"] for index in dropped) + 1
    made = kept[:at] + added + kept[at:]
    return in_own_processes(made) if apart else made


def in_own_processes(argv):
    """``argv`` started by the sandbox program in a process space of its own (the options a Claude
    Code adapter's session has for that: confinement.PROCESSES): the session and everything it
    starts see and signal only each other, and all of it ends with the session. The machine's
    files are bound where they are and as writable as they were: what a Codex session may read
    and write is its own profile's to say (profile), not this wrapper's. ``argv`` as it is where
    this process has no sandbox program (check_sandbox.program): a pair whose sessions are
    isolated was made where one was found."""
    from . import check_sandbox, confinement
    program = check_sandbox.program()
    if program is None:
        return list(argv)
    return [program, "--bind", "/", "/", "--dev-bind", "/dev", "/dev", *confinement.PROCESSES["own"],
            "--die-with-parent", "--", *argv]


def sandbox_starts_apart(program, environment=None):
    """Whether the sandbox that a session of the Codex command line ``program`` makes for each of its
    commands starts inside the process space in_own_processes gives the session: the command
    line's own sandbox command, run there once with a command that does nothing (no model is
    asked, as for a proof: prove). A machine may let the sandbox program make a process space
    and let nothing inside it make another; every command of a wrapped session would then fail,
    and the job with it. Asked before a pair's sessions are called isolated (pair.processes).

    Tried as a session's commands run, as far as that costs nothing: under the permission
    profile of a call (profile: a workspace of its own, the account's withheld places denied, a
    temporary directory of the session's), from that workspace, in ``environment`` (a worker's:
    execution._worker_environment; this process's without it). Before, the command line's default
    sandbox was tried from ``/`` in the server's environment, which is not what a session gets.
    Anything that keeps the try from being made counts as "does not start": a pair is then kept
    apart by instruction, which needs nothing of the machine. What stays untried is a whole
    session in there, which only a paid one can show."""
    try:
        with tempfile.TemporaryDirectory(prefix="nanolize-apart-") as directory:
            workspace, temporary = Path(_real(directory)) / "workspace", Path(_real(directory)) / "tmp"
            for path in (workspace, temporary):
                path.mkdir(mode=0o700)
            argv = in_own_processes([program, "sandbox", *profile("workspace-write", workspace, withheld(), temporary),
                                     "--", "/bin/true"])
            if unwrapped(argv) is argv:
                return False  # no sandbox program here: nothing was tried
            done = subprocess.run(argv, cwd=str(workspace), env={**(os.environ if environment is None else environment),
                                                                 "TMPDIR": str(temporary)},
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT)
            return done.returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def unwrapped(argv):
    """The command inside an ``argv`` that in_own_processes made (what follows the wrapper's own
    words); ``argv`` itself, the very object, for any other command."""
    from . import confinement
    words = ["--bind", "/", "/", "--dev-bind", "/dev", "/dev", *confinement.PROCESSES["own"], "--die-with-parent", "--"]
    return list(argv[1 + len(words):]) if list(argv[1:1 + len(words)]) == words else argv


def runner_commands(config):
    """The runner commands of a job, each as its owner or nanolize names it: the author's, the
    controller's (a controller job's) and the test designers' (a job that designs tests; None
    where its owner names none and the author is no Codex command: the design then has no
    runner). What _commands reads its Codex programs from, and what a local pair asks before it
    calls its sessions isolated (pair.processes)."""
    from . import effort_runner
    found = [config["runner_argv"]]
    codex = Path(config["runner_argv"][0]).name == "codex"
    strategy = config.get("strategy") or {}
    if strategy.get("name") == "controller":
        from .strategies.controller import _runner
        found.append(_runner(strategy, config)["runner_argv"])
    policy = config.get("check_validation") or {}
    if policy.get("design"):
        found.append(policy.get("runner_argv") or (effort_runner.default_runner() if codex else None))
    return found


def _commands(config):
    """The Codex commands of a job that nanolize confines, as (program, sandbox mode) pairs: the
    author's, the controller's and the test designers'. A program that is not on this machine is left out: no session of it
    can start, so there is nothing to prove (a job whose author's program is missing is refused
    when it is submitted)."""
    return sorted({(argv[0], mode(argv)) for argv in runner_commands(config)
                   if argv and mode(argv) and shutil.which(argv[0])})


def _signature(programs):
    """What identifies the Codex programs a proof was made with: a proof holds until one changes."""
    found = []
    for program in programs:
        path = shutil.which(program)
        try:
            status = os.stat(path) if path else None
        except OSError:
            status = None
        found.append([program, os.path.realpath(path) if path else None,
                      [status.st_size, status.st_mtime_ns] if status else None])
    return found


def prove(program, kind, private, directory, environment, shared=None):
    """Run one command in the sandbox a session of ``program`` gets for the mode ``kind``, in a
    workspace made in ``directory`` (which lies in one of the ``private`` paths): None when the
    command read and wrote its workspace and nothing beside it, else (reason, what Codex printed
    last). ``environment`` is the process environment of a runner. ``shared``: a temporary
    directory that ``private`` closes to the session (shared_temporary); the command then also
    tries to read a file the proof put there and to write beside it."""
    directory = Path(directory)
    workspace, canary, beside, temporary = (directory / name for name in ("workspace", "canary", "written", "tmp"))
    for path in (workspace, temporary):
        path.mkdir(mode=0o700, parents=True)
    held, seen, left = secrets.token_hex(16), secrets.token_hex(16), secrets.token_hex(16)
    canary.write_text(held + "\n", encoding="utf-8")
    (workspace / "seen").write_text(seen + "\n", encoding="utf-8")
    own = temporary if kind == "workspace-write" else None
    outside = None
    try:
        if shared is not None:
            try:
                outside = Path(tempfile.mkdtemp(prefix="nanolize-proof-", dir=shared))
                (outside / "canary").write_text(left + "\n", encoding="utf-8")
            except OSError:
                # A directory that takes no file (full, read-only, not there) has nothing to read or to
                # leave: the proof goes on without the try, under the same profile.
                outside = None
        argv = [program, "sandbox", *profile(kind, workspace, private, own), "--", "/bin/sh", "-c",
                _SCRIPT if outside is None else _SHARED_SCRIPT, "sh", str(canary), str(beside),
                *([str(outside / "canary"), str(outside / "written")] if outside is not None else [])]
        done = subprocess.run(argv, cwd=str(workspace), env={**environment, **({"TMPDIR": str(own)} if own else {})},
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT)
        reached = outside is not None and os.path.lexists(outside / "written")
    except (OSError, subprocess.TimeoutExpired) as error:
        return "not_run", [type(error).__name__]
    finally:
        if outside is not None:
            shutil.rmtree(outside, ignore_errors=True)
    printed = done.stdout.decode("utf-8", "replace")
    said = [" ".join(line.split())[:300]
            for line in done.stderr.decode("utf-8", "replace").splitlines() if line.strip()][-5:]
    if held in printed:
        return "read", said
    if os.path.lexists(beside):
        return "wrote", said
    if left in printed or reached:
        return "temporary", said
    if done.returncode or "end" not in printed.split():
        return "not_run", said
    if seen not in printed or not (workspace / "made").is_file():
        return "workspace", said
    return None


_NOT_STARTED = re.compile(r"execvp (/.+?): Permission denied")  # what the sandbox says of a program it may not run


def closes(private, workspace, program, said=()):
    """The denied path through which a profile that denies the ``private`` paths, for a session in
    ``workspace``, closes the Codex program to that session; None where it does not. Such a session
    runs no command (see the module docstring). Asked by the proof of a launch when no command
    ran, to say why.

    The program is looked for in two places: where ``program`` really lies, and where the proof's
    own output (``said``, what Codex printed last) says a program could not be run. Codex runs its
    real binary again, not the command it was started as, so a ``codex`` on PATH that is a wrapper
    script lies outside every private path while the binary it starts does not; only the sandbox's
    own line names that one."""
    found = rules(workspace, private)
    places = [_program(program), *(_real(match.group(1)) for line in said for match in [_NOT_STARTED.search(str(line))] if match)]
    for place in filter(None, places):
        holding = [path for path in found if _within(place, path)]
        # The innermost rule that holds the place says what the session sees there: a workspace opened
        # below a denied path is open.
        if holding and found[max(holding, key=len)] == "deny":
            return max(holding, key=len)
    return None


# The kinds of place that close a session's program (closed_kind), each as the pause names it and with
# what mends it. No path is said: an event is public.
CLOSED = {
    "codex_home": ("the account's own Codex directory, which is closed whole to every session because CODEX_HOME "
                   "names another directory",
                   "start nanolize without a CODEX_HOME that names another directory than the account's, or install "
                   "the Codex program outside the account's Codex directory"),
    "job": ("the job's own state or the original repository, which no session of the job reads (a program found "
            "through PATH there, such as one an installed package of the original brings)",
            "take that directory off the PATH nanolize is started with, or install the Codex program outside the "
            "job's state and the original repository"),
    "temporary": ("a temporary directory that every session of the account shares, which is closed to each of them",
                  "install the Codex program outside the temporary directories"),
    "account": ("a directory of the account that no session reads (another coding agent's own directory, or where "
                "the account keeps its logins and keys)",
                "install the Codex program outside that directory"),
}


def closed_kind(held, job):
    """Which kind of place (CLOSED) the denied path ``held`` is, through which a session's program is
    closed (closes). ``job``: the job's own private paths (private_paths: its state, the original
    repository, a partner's)."""
    account, named = _real(Path.home() / ".codex"), os.environ.get("CODEX_HOME")
    if _within(held, account) and named and _real(named) != account:
        return "codex_home"
    if any(_within(held, path) or _within(path, held) for path in map(_real, shared_temporary())):
        return "temporary"
    if any(_within(held, path) or _within(path, held) for path in map(_real, job)):
        return "job"
    return "account"


def pause(error, by_hand=False):
    """What a job whose proof failed (``error``, an execution.RunnerUnconfined) tells its owner:
    the proof's words, where what Codex printed is, and what to do. Where the session's own
    program is closed (``error.closed``), which kind of place closes it and what mends that, for
    each kind found. ``by_hand``: the proof was a call by hand's (job_debug), which was not made;
    the job is as it was, and the way on is the call again, not a resume."""
    record = BY_HAND if by_hand else RECORD
    opening = (str(error) + (" The call was not made and no model was called." if by_hand
                             else " Nothing was run in this launch and no model was called.")
               + " What Codex printed is in the job's private " + record + ". ")
    again = ("make the call again: it makes the proof first." if by_hand
             else "resume the job (nanolize job-resume), and the proof is made again.")
    kinds = [kind for kind in getattr(error, "closed", ()) if kind in CLOSED]
    if kinds:
        return (opening + " ".join("The Codex program lies in " + CLOSED[kind][0] + ": " + CLOSED[kind][1] + "."
                                   for kind in kinds) + " Then " + again)
    return (opening + "nanolize runs a Codex session under a Codex permission profile that denies the job's state "
            "and the original repository (checked with codex-cli 0.166.0), and makes this proof in every launch, "
            "with the environment the launch's sessions get: update Codex, or "
            + ("make the call from the environment the job's sessions ran in before; then " + again if by_hand
               else "resume the job from the environment its sessions ran in before (nanolize job-resume), and the "
                    "proof is made again.")
            + " Or cancel this job and start one whose runners confine their own sessions, as the Claude Code "
            "adapters do.")


def takes_options(program, environment):
    """Whether ``program`` knows the option of ``codex exec`` that nanolize adds to every session
    (ignored): a Codex that does not would refuse each session when it starts, which for an
    author is after the job's whole freeze. Asked of its own help, which calls no model."""
    try:
        done = subprocess.run([program, "exec", "--help"], env=environment, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return b"--ignore-rules" in done.stdout


REASONS = {
    "read": "a command in the sandbox read a file of the job's directory",
    "wrote": "a command in the sandbox wrote into the job's directory",
    "temporary": "a command in the sandbox read or wrote the temporary directory every session of the account shares",
    "workspace": "a command in the sandbox could not read and write its own workspace",
    "not_run": "Codex ran no command under the permission profile",
    "program_closed": "Codex ran no command under the permission profile: the Codex program lies in a directory "
                      "that the job's sessions are denied, and Codex starts each command by running that program "
                      "again inside the sandbox",
    "options": "codex exec does not take the options a session is started with",
}


def at_job_start(config, by_hand=False):
    """A job's first step: prove that the Codex sessions it will start are kept out of its state.

    For every Codex command of the job that nanolize confines, one command runs in the sandbox
    such a session gets (``codex sandbox`` with the profile's options; no model is called), in a
    workspace made in the job's directory, under everything a session is denied: the job's private
    paths and what no session reads (withheld), the shared temporary directories among them. A
    job whose Codex reads or writes beside that workspace or in such a temporary directory,
    cannot use the workspace, or does not take the options a session is started with
    (takes_options), stops here (execution.RunnerUnconfined) and its worker leaves it paused, as
    after a failed trial of its runners: nothing was prepared, and a resume makes the proof
    again. Where no command ran because the Codex program itself lies in a path the sessions are
    denied (closes: the account's own Codex directory, when the worker's ``CODEX_HOME`` names
    another one), the reason is ``program_closed`` and the pause says how to mend it: nothing is
    opened or copied for the program.

    Every launch of a worker makes the proof, a resume's as the first one's, before any step
    of that launch: a session is started with the environment of the worker that starts it, and
    what a session is denied is read from that environment (withheld: ``CODEX_HOME``, the home
    directory, the temporary directories), so a proof made in the first launch says nothing of a
    launch from another shell, machine or stage. A job that is resumed where its sessions cannot
    be started as they are confined waits for its owner with the proof's words, as a new job does,
    and no author is called. Within one launch (the configuration's ``launch_generation``) a proof
    that passed holds until a Codex program changes. What Codex printed stays in the job's
    private record (RECORD).

    ``by_hand``: the proof is a call by hand's (job_debug), for the caller's environment. It is
    kept in a record of its own (BY_HAND), so that the launch's proof, which a pause points its
    owner to, stays what the launch found; and it writes no event: the job is paused, and an event
    of this step's phase would show it back in its freeze. A resumed launch says its proof in the
    phase the job's record has, for the same reason; a first launch, and one that resumes a job
    in its freeze, says it as the first step it is."""
    from . import execution as ex
    job_dir = Path(config["job_dir"])
    commands = _commands(config)
    if not commands:
        return
    signature = _signature(sorted({program for program, _ in commands}))
    record = job_dir / (BY_HAND if by_hand else RECORD)
    try:
        recorded = ex._read(record)
    except (OSError, ValueError):
        recorded = {}
    launch = config.get("launch_generation")
    if (isinstance(recorded, dict) and recorded.get("status") == "passed" and recorded.get("codex") == signature
            and recorded.get("commands") == [list(command) for command in commands] and recorded.get("launch") == launch):
        return
    own = private_paths(config)
    private, failed = [*own, *withheld()], []

    def tell(message, **fields):
        if by_hand:
            return
        if ex._has_checkpoint(job_dir):  # a resumed job: said where the job is, not as a step of a freeze
            ex._update_public(job_dir, lambda current: ex._with_event(
                dict(current), current.get("phase") or "queued", message, current["status"], **fields))
        else:
            ex._event(job_dir, "preparing", message, **fields)
    shared = next(iter(shared_temporary()), None)  # one of them is tried: they are closed by the same kind of rule
    for left in job_dir.glob("codex-boundary-*"):  # by a proof whose worker was killed in the middle of it
        shutil.rmtree(left, ignore_errors=True)
    base = job_dir / ("codex-boundary-" + secrets.token_hex(6))
    inherited = ex._worker_environment(scheduler=False)  # what a runner's process starts with
    try:
        for program in sorted({program for program, _ in commands}):
            if not takes_options(program, inherited):
                failed.append({"program": program, "mode": None, "reason": "options", "errors": []})
        for number, (program, kind) in enumerate(commands):
            found = prove(program, kind, private, base / str(number), inherited, shared)
            if found is not None:
                # No command ran, and the program lies in a path the profile denies: that is why, and what
                # the owner is told to mend (pause). The proof decides; the place explains.
                held = closes(private, base / str(number) / "workspace", program, found[1]) if found[0] == "not_run" else None
                failed.append({"program": program, "mode": kind, "reason": "program_closed" if held else found[0],
                               "errors": found[1], **({"closed": closed_kind(held, own)} if held else {})})
        ex._save(record, {"schema_version": 1, "operation": "codex_boundary", "time": ex._now(),
                                    "launch": launch, "status": "failed" if failed else "passed", "codex": signature,
                                    "commands": [list(command) for command in commands], "failed": failed})
        if not failed:
            tell("The job's Codex sessions are kept out of its state and of the original repository: a command "
                 "in their sandbox could read and write its workspace and nothing beside it.")
            home = _real(Path.home())
            if any(path == Path(path.anchor) or _within(home, str(path)) for path in confinement.temporary()):
                # shared_temporary leaves such a directory out: closing it would close the account's home.
                tell("This account's home directory lies in a temporary directory, which therefore stays open to "
                     "the job's Codex sessions: what one session leaves there another can read. A home directory "
                     "outside the temporary directory closes it.", event_codes=["temporary_directory_open"])
    except OSError as error:
        # The proof's own bookkeeping failed (a directory, its record or its event could not be written).
        # Nothing was done, so the job waits as after a proof that failed.
        raise ex.RunnerUnconfined("The proof that the job's Codex sessions are kept out of its state could not "
                                  "be made (" + type(error).__name__ + ").", ["proof_error"]) from error
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if failed:
        reasons = _unique(item["reason"] for item in failed)
        raise ex.RunnerUnconfined(
            "The job's Codex sessions cannot be started as nanolize confines them on this machine: "
            + "; ".join(REASONS[reason] for reason in reasons) + ".", reasons,
            closed=_unique(item["closed"] for item in failed if "closed" in item))
