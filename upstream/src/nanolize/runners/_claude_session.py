# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Claude Code only: what nanolize's three Claude Code adapters share (claude_author,
claude_controller, claude_role).

An adapter runs headless Claude Code for one call of nanolize's harness and translates the
session's event stream into what the harness reads. Nothing of one host or one run is in this
package: the model and the effort when they are not the package's defaults (MODEL, EFFORT), what a
session must not see and what it may read, where a call's record goes and each adapter's limits
come from one settings file (load). What makes an adapter one stays in the code: a headless
session without a saved conversation, no settings, instructions or hooks of the owner or of the
workspace, a strict MCP configuration, no slash commands, a tool list without a way to delegate
to another agent, and the sentences that tell the model how to hand in its answer.

The settings file is one JSON object; an unknown key is refused by name:

    {"model": "...",              MODEL unless written otherwise; null: the command line's own
     "effort": "low" ... "max",   how hard a session reasons (EFFORTS): EFFORT unless written otherwise;
                                  null: the command line's own
     "sandbox": "bwrap" | "none", "bwrap" unless written otherwise
     "hide": [paths],             not visible in the sandbox, beside what every sandbox keeps back (withheld)
     "expose": [paths],           mounted read-only
     "record_dir": path,          where each call's prompt, events and result go
     "path": [directories],       first on a session's PATH
     "author": {"effort", "sandbox", "path", "timeout", "attempts", "retry_pause", "tools", "prompt_prefix",
                "base_python", "dependencies", "forbidden_in_dependencies"},
     "controller": {"effort", "sandbox", "path", "timeout", "tools", "prompt_prefix"},
     "role": {"effort", "sandbox", "path", "tools"}}

A path is absolute or starts with ``~/``. ``effort`` and ``sandbox`` in an adapter's block override the
file's; ``path`` in an adapter's block comes before the file's.

One rule holds everywhere in the package: nothing a session can write is run or followed
outside its sandbox. A sandboxed session writes its workspace, a home directory of its own that
goes with it, and the one file in which Claude Code keeps the account's login (sandbox); nothing
of the account's own home directory. An adapter's working directory is the session's workspace,
so it must be started with ``python -P`` (started_safely); the programs it runs are found before
the session's PATH exists (programs); it runs no program of the workspace and follows no link
there; and the session's output reaches the adapter through a socket, which no command of the
session can open by its path (run).
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import ctypes
import errno
import glob
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .. import confinement, records
from ..check_sandbox import DEVICES  # the machine's accelerators, by the patterns of their device nodes (sandbox)
from . import _claude_login as login
from ..execution_backends import KILL_WAIT, descendant_identities, process_identity, terminate_owned_processes

CLI = "claude"
SANDBOX = "bwrap"
REFUSED = 2  # an adapter's exit status when it did not start a session
# What an author's and a controller's session are told (a role's instructions say it in their last sentence):
# the sandbox leaves the network open, because a session reaches its model through it.
OFFLINE = "Do not use the network in this session: fetch, download and install nothing.\n"
STOPPED = 124  # a session's exit status when it was stopped at its deadline (execution.TIME_LIMITED)
# What the harness names as private to a job (its state, the original checkout) is hidden as if
# ``hide`` listed it (load). It tells the adapter in two variables (confinement.told), and no
# session gets either. What every sandbox keeps back, and the variables a sandboxed session
# does not get, are confinement's, which a check's sandbox shares.
PRIVATE, PRIVATE_JSON, OUTSIDE = confinement.PRIVATE, confinement.PRIVATE_JSON, confinement.OUTSIDE
LOGIN = login.LOGIN  # in Claude Code's own directory: the account's login, where it is kept in a file
STALE = 7 * 86400  # seconds after which what a killed adapter left in the adapters' directory is removed
# Set for every session: the command line then loads none of what an account or a workspace adds to it
# (instructions, hooks, skills, plugins, connectors). A command line that does not know it ignores it;
# the empty list of setting sources on the command (command) says the same in the older way.
PLAIN = "CLAUDE_CODE_SAFE_MODE"
MODEL = "claude-fable-5-2"  # every session's model, unless the settings name another
EFFORT = "high"  # how hard every session reasons (the command line's --effort), unless the settings say otherwise
# What --effort takes. The command line only warns about another value and runs its own default,
# so a setting outside these is refused here.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
SETTINGS = {"model": MODEL, "effort": EFFORT, "sandbox": SANDBOX, "hide": [], "expose": [], "record_dir": None,
            "path": []}
BLOCKS = {
    "author": {"effort": None, "sandbox": None, "path": [], "timeout": None, "attempts": 3, "retry_pause": 180,
               "tools": "Bash,Read,Edit,Write", "prompt_prefix": [], "base_python": None, "dependencies": None,
               "forbidden_in_dependencies": []},
    "controller": {"effort": None, "sandbox": None, "path": [], "timeout": None, "tools": "Bash,Read",
                   "prompt_prefix": []},
    "role": {"effort": None, "sandbox": None, "path": [], "tools": "Bash,Read,Write"},
}
# The tools a session may be given. None of them hands work to another agent, which the names
# Task and Agent would, and so would "default" (the command line's whole tool set).
TOOLS = ("Bash", "Read", "Edit", "Write", "Glob", "Grep", "NotebookEdit", "TodoWrite")
# The command line's own tool for stopping a background command of the session, by the id the shell tool
# gave it: given with Bash to every session that has Bash (command), whatever its settings list. A
# command that outlives the shell tool's time limit goes on in the background, and a session without this
# tool had nothing to stop it with but the machine's process table: recorded sessions then stopped
# processes by name (pkill -f), which also stops the other jobs' processes of that name on the machine.
# The name is the one of Claude Code 2.1 (earlier versions called it KillShell, before that KillBash;
# 2.1 still knows those as other names of this tool). It hands no work to another agent.
STOP = "TaskStop"
# The names that tool has had, newest first. A session is given the first one that the installed command
# line holds as a name of its own (stop_tool), and none where it holds neither: what a command line does
# with a tool name it does not know is not known (it may refuse to start), and no session's start is
# risked for it.
STOPS = (STOP, "KillShell")
_COUNTS = ("input", "cache_creation", "cache_read", "output")
_SAID = 500  # characters kept of what the command line said when a session failed, and of what a refusal quotes
LEFT = 0.3  # seconds what a finished session left running gets to end by itself
POLL = 0.1  # seconds between two looks at a process that is waited for
STREAM = 1.0  # seconds a session's output may still arrive after its keeper has exited


class Refused(ValueError):
    """The adapter cannot start a session as its settings and this machine are; the text says why."""


def started_safely():
    """Refuse to run in an interpreter that imports from its working directory.

    The harness starts an adapter in the session's workspace. Without ``-P`` Python puts that
    directory first on its module path, so a file a session left there (or a module of the project
    itself that has a standard library module's name) would be imported by the next call, outside
    the sandbox. That import comes before this check can run, so the command is refused first
    where it is given (runners.require_safe_start); this is the second line, for an adapter started
    by hand: the first call in a workspace comes before any session wrote there."""
    if not getattr(sys.flags, "safe_path", False):
        raise Refused("Start this adapter with python -P (python -P -m nanolize.runners.<name> ...): without it "
                      "Python imports modules from the working directory, which is the session's workspace")


def _path(value, name):
    """``value`` as an absolute normalized path: it is absolute already or starts with ``~/``."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise Refused(name + " must be a path")
    expanded = str(Path.home()) + value[1:] if value == "~" or value.startswith("~/") else value
    if not os.path.isabs(expanded):
        raise Refused(name + " must be an absolute path or start with ~/: " + value)
    return os.path.normpath(expanded)


def _paths(value, name):
    if not isinstance(value, list):
        raise Refused(name + " must be a list of paths")
    return [_path(item, name) for item in value]


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise Refused("%s must be a number from %s to %s" % (name, low, high))
    return value


def _tools(value, name):
    """A session's tool list: names of TOOLS separated by commas."""
    names = value.split(",") if isinstance(value, str) else []
    if not names or not all(tool in TOOLS for tool in names):
        raise Refused(name + " must be names separated by commas out of " + ", ".join(TOOLS)
                      + ": a session gets no other tool, so that it cannot delegate to another agent")
    return value


def _sandbox(value, name):
    if value not in (SANDBOX, "none"):
        raise Refused(name + ' must be "' + SANDBOX + '" or "none"')
    return value


def _effort(value, name):
    """A session's effort: one of EFFORTS, or None for the command line's own."""
    if value is not None and not (isinstance(value, str) and value in EFFORTS):
        raise Refused(name + " must be one of " + ", ".join(EFFORTS) + ", or null for the command line's own")
    return value


def _block(value, name):
    """One adapter's settings over its defaults; unknown keys are refused by name."""
    if not isinstance(value, dict):
        raise Refused(name + " must be an object")
    unknown = sorted(set(value) - set(BLOCKS[name]))
    if unknown:
        raise Refused("Unknown " + name + " settings: " + ", ".join(unknown))
    block = {**BLOCKS[name], **value}
    block["tools"] = _tools(block["tools"], name + ".tools")
    block["path"] = _paths(block["path"], name + ".path")
    if "sandbox" in value:
        _sandbox(block["sandbox"], name + ".sandbox")
    _effort(block["effort"], name + ".effort")
    if block.get("timeout") is not None:
        block["timeout"] = _number(block["timeout"], name + ".timeout", 1, 604800)
    if "prompt_prefix" in block:
        block["prompt_prefix"] = _paths(block["prompt_prefix"], name + ".prompt_prefix")
    if name == "author":
        if type(block["attempts"]) is not int or not 1 <= block["attempts"] <= 10:
            raise Refused("author.attempts must be an integer from 1 to 10")
        block["retry_pause"] = _number(block["retry_pause"], "author.retry_pause", 0, 86400)
        for key in ("base_python", "dependencies"):
            if block[key] is not None:
                block[key] = _path(block[key], "author." + key)
        if block["dependencies"] and not block["base_python"]:
            raise Refused("author.dependencies needs author.base_python: the dependencies are linked into "
                          "the environment the adapter makes from it")
        names = block["forbidden_in_dependencies"]
        if not isinstance(names, list) or not all(
                isinstance(item, str) and item and item not in {".", ".."} and "/" not in item and "\x00" not in item
                for item in names):
            raise Refused("author.forbidden_in_dependencies must be a list of file or directory names")
    return block


def load(path, adapter=None):
    """The settings of the three adapters from the file at ``path``, checked and with every default.

    For ``adapter`` (author, controller or role) the returned ``sandbox`` and ``effort`` are that
    adapter's: its block's when the block names one, else the file's. A block that writes
    ``effort`` as null names one too: the command line's own, for that adapter. ``hide`` also holds
    what the harness named in the adapter's environment (confinement.private). Checked here is the file's
    form. What a path names is looked at by the adapter that uses it, when it uses it: one
    adapter's missing file does not stop the other two."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refused("Settings file not found: " + str(path)) from None
    except (OSError, ValueError):
        raise Refused("Settings file cannot be read as JSON: " + str(path)) from None
    if not isinstance(value, dict):
        raise Refused("Settings file must hold one JSON object")
    unknown = sorted(set(value) - set(SETTINGS) - set(BLOCKS))
    if unknown:
        raise Refused("Unknown settings: " + ", ".join(unknown))
    settings = {**SETTINGS, **{key: value[key] for key in SETTINGS if key in value}}
    model = settings["model"]
    if model is not None and (not isinstance(model, str) or not model.strip() or len(model) > 200 or "\x00" in model):
        raise Refused("model must be a model name, or null for the command line's own")
    _effort(settings["effort"], "effort")
    _sandbox(settings["sandbox"], "sandbox")
    for key in ("hide", "expose", "path"):
        settings[key] = _paths(settings[key], key)
    if settings["record_dir"] is not None:
        settings["record_dir"] = _path(settings["record_dir"], "record_dir")
    for name in BLOCKS:
        settings[name] = _block(value.get(name, {}), name)
    # What the harness named as private to the job is hidden whatever the file lists.
    settings["hide"] += [item for item in confinement.private() if item not in settings["hide"]]
    if adapter is not None and settings[adapter]["sandbox"] is not None:
        settings["sandbox"] = settings[adapter]["sandbox"]
    if adapter is not None and "effort" in value.get(adapter, {}):
        settings["effort"] = settings[adapter]["effort"]
    return settings


def programs(settings):
    """Where the Claude Code command and the sandbox program are: {"claude": path, "bwrap": path}.

    They are found once, in the absolute directories of the adapter's own PATH, and run by these
    absolute paths: a session's PATH may begin in its workspace, where a file named like one of
    them must never be run.
    Refused when the command, or the sandbox the settings ask for, is missing."""
    # An empty or relative PATH entry means the working directory, which is the session's workspace.
    absolute = os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry))
    found = {name: shutil.which(name, path=absolute) if absolute else None for name in (CLI, SANDBOX)}
    if found[CLI] is None:
        raise Refused("The " + CLI + " command (Claude Code) is not on PATH; this adapter runs Claude Code only")
    if settings["sandbox"] != "none" and found[SANDBOX] is None:
        raise Refused("The sandbox program " + SANDBOX + " (bubblewrap) is not on PATH. Install it, or write "
                      '"sandbox": "none" in the settings file to run sessions without a sandbox')
    if settings["sandbox"] == "none":
        # On the harness's own record of every call as well (its runner log or the call's stderr).
        print('nanolize Claude adapter: this session runs without a sandbox ("sandbox": "none" in its '
              "settings file)", file=sys.stderr, flush=True)
    return {name: os.path.abspath(path) if path else None for name, path in found.items()}


def private():
    """The directory in which the adapters keep what is theirs alone during a call: a role's
    handoff directory, the record of a call that is not kept. One for the account, which nobody
    else enters, in the temporary directory. Every sandbox covers it (sandbox), wherever the
    temporary directory is: the harness passes TMPDIR on, and outside /tmp one session would
    otherwise read what another call keeps there."""
    path = confinement.adapters()
    try:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        status = os.lstat(path)
    except OSError as error:
        raise Refused("The adapters' private directory " + str(path) + " cannot be made (" + type(error).__name__ + ")") from None
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid() or status.st_mode & 0o077:
        raise Refused(str(path) + " is not a private directory of this account; remove it")
    return path


def prefix(files, name):
    """The text of the owner's prompt prefix files, each ending its line."""
    text = ""
    for path in files:
        try:
            part = Path(path).read_text(encoding="utf-8")
        except (OSError, ValueError):
            raise Refused(name + ".prompt_prefix names a file that cannot be read: " + path) from None
        text += part if not part or part.endswith("\n") else part + "\n"
    return text


_real = confinement.real


_under = confinement.under


_outermost = confinement.outermost


def _links(path):
    """Where the symbolic links are that ``path`` goes through, each at its own real place."""
    found, current = [], Path("/")
    for part in Path(path).parts[1:]:
        step = current / part
        if step.is_symlink():
            found.append(step)
        current = _real(step)
    return found


config = confinement.claude_config


def home():
    """A sandboxed session's home directory, as the session sees it: one of its own at a path inside
    the adapters' directory, with the call's own directory behind it (lodging). Claude Code keeps
    what it writes for the session there (``.claude``), beside the session's copy of the account's
    login (run)."""
    return _real(private()) / "home"


_LODGED = {}  # of this call: the directory behind its sessions' home ("home"), the command line of a sandboxed one ("cli")


def lodging():
    """The directory on disk behind the home directory of this call's sandboxed sessions: one of
    the call's own in the adapters' directory, made at first use and removed when the adapter ends.
    On disk, not in memory: what a session's programs keep in their home directory (caches, what
    they download) does not count against the memory the machine gives the job. What an adapter
    that was killed left there (a home directory, a role's handoff) is removed once it is STALE."""
    if "home" not in _LODGED:
        own = private()
        # Other adapters of the account work in that directory at the same time, and each removes what is its
        # own when it ends: an entry that is gone by the time it is looked at was no leftover.
        with contextlib.suppress(OSError):
            for entry in list(os.scandir(own)):
                with contextlib.suppress(OSError):
                    if (entry.name.startswith(("home-", "answer-")) and entry.is_dir(follow_symlinks=False)
                            and entry.stat(follow_symlinks=False).st_mtime < time.time() - STALE):
                        discard(entry.path)
        try:
            made = Path(tempfile.mkdtemp(prefix="home-", dir=own))
        except OSError as error:
            raise Refused("A session's home directory cannot be made in " + str(own) + " (" + type(error).__name__
                          + ")") from None
        atexit.register(discard, made)
        _LODGED["home"] = made
    return _LODGED["home"]


def discard(path):
    """Remove a directory that a session wrote in, with whatever it left there. A session can take
    its own right to write a directory away, and what lies in such a directory (its copy of the
    login) would outlast an ordinary removal. No link is followed."""
    def opened(directory):
        with contextlib.suppress(OSError):
            os.chmod(directory, 0o700)
        with contextlib.suppress(OSError):
            for entry in os.scandir(directory):
                if entry.is_dir(follow_symlinks=False):
                    opened(entry.path)

    if os.path.isdir(path) and not os.path.islink(path):
        opened(path)
    shutil.rmtree(path, ignore_errors=True)


def withheld():
    """What every sandbox hides from its session whatever ``hide`` lists (confinement.kept_back):
    the account's logins, keys and histories, other agents' own directories, Claude Code's own
    directory (config: only the login in it is put into the session's home directory) and the
    directories of the account's service sockets. A session has the network, so what it can read it
    can send, and an agent's saved sessions may hold the original. An ``expose`` entry that names
    one of them exactly gives it back."""
    return confinement.kept_back()


_PROCESSES, processes = confinement.PROCESSES, confinement.processes


def apart(settings, found):
    """For a call's record: how its session's processes are kept apart (confinement.processes); None
    without a sandbox."""
    return None if settings["sandbox"] == "none" else processes(found[SANDBOX])


def visible(path, settings, *, itself=False):
    """Whether a sandboxed session finds ``path`` where it is, by the mounts of the settings alone (a
    workspace is not looked at): the last mount over it decides. What is exposed is there; else
    what is hidden is not (``hide``, the record directory, what every sandbox keeps back:
    withheld); else nothing under /tmp or another temporary directory is (confinement.temporary);
    and everything else of the machine is, read-only, the account's home directory too.
    ``itself`` asks for the place of a link, not for what it names."""
    path = Path(path) if itself else _real(path)
    hidden = [_real(item) for item in (*settings["hide"], *filter(None, [settings["record_dir"]]))] + withheld()
    if _under(path, [_real(item) for item in settings["expose"]]) is not None:
        return True
    if _under(path, hidden) is not None:
        return False
    return _under(path, confinement.temporary()) is None


def unseen_interpreter(settings, workspace, shown=()):
    """The directories a sandboxed session would have to see, and will not, to start the interpreter
    this adapter runs in: the environment it runs in and the installation that was made from, each
    named once and only where something of it is out of sight. Empty when a session can start it,
    and without a sandbox.

    A session finds an interpreter by the mounts alone: the program at the path it was started by
    and what that path links to, the configuration of its environment (pyvenv.cfg) and the standard
    library. One of them is out of sight where it lies under /tmp or a hidden path and is neither
    exposed (``expose``, or ``shown`` by the adapter) nor in the workspace: a tool environment
    inside a hidden working root, for one."""
    if settings["sandbox"] == "none":
        return []
    seen = {**settings, "expose": [*settings["expose"], *map(str, shown)]}
    roots = list(dict.fromkeys(os.path.normpath(root) for root in (sys.prefix, sys.exec_prefix, sys.base_prefix,
                                                                    sys.base_exec_prefix)))
    needed = [(_real(sys.executable), False), *((link, True) for link in _links(sys.executable)),
              (_real(os.path.dirname(os.__file__)), False)]
    if sys.prefix != sys.base_prefix:
        needed.append((_real(os.path.join(sys.prefix, "pyvenv.cfg")), False))
    unseen = []
    for place, itself in needed:
        if _under(place, [_real(workspace)]) is None and not visible(place, seen, itself=itself):
            # By the environment or the installation that holds it, which is what an owner exposes.
            holder = next((root for root in roots if _under(place, [Path(root), _real(root)]) is not None), str(place))
            if holder not in unseen:
                unseen.append(holder)
    return unseen


def environment(settings, adapter, workspace, first=()):
    """A session's environment: the adapter's own, with these directories first on PATH, in this
    order: ``first`` (an author's environment), the adapter's ``path`` list, the file's. Every
    session is told to load nothing that an account or a workspace adds to the command line
    (PLAIN), and none gets what the harness told the adapter alone (PRIVATE, PRIVATE_JSON). A sandboxed session's
    home directory is its own (home), where Claude Code then keeps what it writes, and it gets no
    variable that names a place its sandbox does not hold (OUTSIDE). An account whose login is an
    API key in Claude Code's own files gets that key in the session's environment (login.key).

    The lists are how a role finds the interpreter the project's checks run with: a test
    designer or a task solver that types ``python -m pytest`` gets the test environment's, not
    the machine's. Only the session's PATH changes, never the adapter's own (programs). An entry
    is refused when it is no directory, or when a sandboxed session would not find it: it, or a
    link on the way to it, lies under /tmp or a hidden path and is neither exposed nor in the
    workspace."""
    entries = []
    for entry in (*settings[adapter]["path"], *settings["path"]):
        if not os.path.isdir(entry):
            raise Refused("path names a directory that does not exist: " + entry)
        if settings["sandbox"] != "none":
            places = [(_real(entry), False), *((link, True) for link in _links(entry))]
            if not all(_under(place, [_real(workspace)]) is not None or visible(place, settings, itself=itself)
                       for place, itself in places):
                raise Refused("path names " + entry + ", which a session will not find: it lies under /tmp or a "
                              "hidden path. Expose it (expose), or name a directory the session sees")
        if entry not in entries:
            entries.append(entry)
    entries = [*map(str, first), *entries]
    made = {name: value for name, value in os.environ.items() if name not in (PRIVATE, PRIVATE_JSON)}
    if entries:
        made["PATH"] = os.pathsep.join([*entries, *filter(None, [os.environ.get("PATH")])])
    made[PLAIN] = "1"
    if settings["sandbox"] != "none":
        for name in OUTSIDE:
            made.pop(name, None)
        made.update(HOME=str(home()), CLAUDE_CONFIG_DIR=str(home() / ".claude"))
        # An account that pays by the key a Console login left in Claude Code's own files: a session
        # does not see those files, so it gets the key the way an account that exports one gives it.
        if not any(made.get(name) for name in login.GIVEN) and login.read(config() / LOGIN) is None:
            key = login.key()
            if key:
                made["ANTHROPIC_API_KEY"] = key
    return made


def sandbox(settings, workspace, found, *, writable=True, shown=(), handoff=None, covered=(), devices=False):
    """The bubblewrap command in front of a session's own, or [] for sandbox "none".

    The order is the order of the mounts, and a later one covers an earlier one: the whole machine
    read-only, the account's home directory with it; a fresh /dev (with ``devices``: and in it the
    machine's accelerators, the device nodes a check's sandbox has too, check_sandbox.DEVICES, so
    that a test designer who runs a draft with the checks' command sees the GPU the file's trial
    will see; a role's session only, never an author's or a controller's) and /tmp and an empty directory
    in place of every other temporary one (confinement.temporary), a process namespace where the
    machine lets the sandbox make one (processes), and no shared memory or message queue of the
    account's; an empty directory over everything hidden, which stays empty (it is made
    read-only once everything is mounted); the session's own home directory (home, with the
    call's directory behind it: lodging), in which the adapter keeps the session's copy of the
    account's login (run); what is exposed, read-only, and what the settings expose of the
    account's home directory also at the same place in the session's, where the programs that look
    for it there find it (an owner gives a session ``.gitconfig`` or a login that way); then the
    workspace (read-only unless ``writable``) and last ``handoff``, the directory in which a
    session leaves its answer. So a session writes its workspace, its own home directory and /tmp,
    which go with it, and nothing of the account's; an exposed path may lie under a hidden
    directory (a test environment in a hidden working root), and the workspace under either or
    under /tmp.

    Hidden is what the settings list (``hide``, with what the harness named: load), what every
    sandbox keeps back (withheld), ``covered`` (paths the adapter hides by itself: the harness's
    record of the call), the adapters' own directory (private) and the record directory: the
    records of other calls hold what this session must not read. ``shown`` are paths the adapter
    exposes by itself. ``found`` is where the programs are (programs).

    Refused, because the mounts would not do what the settings say: an exposed path or a workspace
    that holds a hidden one (its mount would show it again; an exposed path may not be one that
    the settings hide either, but it may be one that every sandbox keeps back, which is how an
    owner gives a session a login it needs); the Claude Code command under a hidden path (no
    session could start; a command installed inside Claude Code's own directory is exposed by
    itself); and an exposed path that goes through a link the session would not find (visible: the
    link would not exist in the sandbox, only its target).

    Refused as well, because a path that is to be hidden would stay readable: when what the
    harness named as private holds something that is no absolute path (confinement.misnamed);
    and when a hidden path cannot be looked at (a directory on the way to it that is closed, a
    file system that does not answer), so that no mount can be put over it. A hidden path that
    is not there needs no mount: a session finds nothing there. Nor does one that lies inside
    another hidden path, whose mount covers it whatever can be seen of it.

    What is no absolute path comes about in two ways, and the refusal says which. PRIVATE_JSON,
    which nanolize writes as one array of absolute paths, was set to something else by hand. Or
    the adapter was told in PRIVATE alone, by a nanolize from before the two variables (a job's
    worker that was started before an upgrade and still runs): the list is separated like PATH
    there and broke at a path with the separator in it, and the path that was meant is not on
    it any more. That job is stopped and resumed, under the nanolize that names every path whole.
    """
    if settings["sandbox"] == "none":
        return []
    workspace = Path(workspace)
    unnamed = confinement.misnamed()
    if unnamed:
        held = ", ".join(json.dumps(item) for item in unnamed)[:_SAID]
        if confinement.taken() == PRIVATE_JSON:
            raise Refused(PRIVATE_JSON + " must be one JSON array of absolute paths and holds " + held + ": what it was "
                          "to name as private cannot be hidden from a session, so none is started. nanolize writes "
                          "this variable itself for the runners it starts: leave it unset, or write such an array")
        raise Refused("What the harness named as private (" + PRIVATE + ") holds " + held
                      + ", which is no absolute path: the path that was meant cannot be hidden from a session, so none "
                      "is started. The list was written by a nanolize from before an upgrade (a job's worker that "
                      "was started before it), which separates the paths by " + json.dumps(os.pathsep) + " and so "
                      "breaks a path that holds that character. Stop the job and resume it under the upgraded "
                      "nanolize, which names every path whole")
    hidden = [_real(path) for path in settings["hide"]] + [_real(path) for path in covered]
    for path in _outermost(hidden):  # what lies inside another hidden path is covered with it, seen or not
        try:
            os.stat(path)
        except OSError as error:
            # Not there (or a link that leads nowhere): nothing to cover, and nothing a session could read.
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise Refused("The hidden " + str(path) + " cannot be looked at (" + type(error).__name__ + "), so it "
                              "cannot be covered and a session might read it; no session is started. Make it "
                              "reachable for this account, or do not name it") from None
    own, place, temporary = _real(private()), home(), confinement.temporary()
    other_adapters = {_real(path) for path in (confinement.agy_adapters(),)
                      if path is not None and _under(_real(path), temporary) is not None}
    kept = [item for item in withheld() if item != own and item not in other_adapters]
    # In a temporary directory the sandbox's empty one covers it already.
    if _under(own, temporary) is None:
        hidden.append(own)
    if settings["record_dir"]:
        # It is made now, before the first call writes into it: only a directory that exists is covered.
        os.makedirs(settings["record_dir"], mode=0o700, exist_ok=True)
        hidden.append(_real(settings["record_dir"]))
    exposed = []
    for path in settings["expose"]:
        if not os.path.exists(path):
            raise Refused("expose names a path that does not exist: " + path)
        for link in _links(path):
            others = [item for item in settings["expose"] if item != path]
            if not visible(link, {**settings, "hide": hidden, "expose": others}, itself=True):
                raise Refused("expose names " + path + " through the link " + str(link) + ", which a session will "
                              "not find (it lies under /tmp or a hidden path); name what it points to: " + str(_real(path)))
        exposed.append(_real(path))
    exposed += [_real(path) for path in shown]
    started = {Path(found[CLI]), _real(found[CLI])}
    for inside in dict.fromkeys([_real(config()), _real(Path.home() / ".claude")]):
        for program in sorted(started):
            # The command line installed inside Claude Code's own directory, which is kept back whole.
            if program != inside and program.is_relative_to(inside) and _under(program, exposed) is None:
                exposed.append(inside / program.relative_to(inside).parts[0])
    # The temporary directories and the adapters' own: the sandbox puts empty ones in their place, and a
    # mount that is or holds one would show the real one again (other calls' answers, an agent's socket) and
    # cover the session's own home directory, which lies there.
    for path in (*exposed, workspace):
        for item in (*temporary, own):
            if item == path or item.is_relative_to(path):
                what = "The workspace " if path == workspace else "A session would get the exposed "
                raise Refused(what + str(path) + (" is or holds " if path == workspace else ", which is or holds ")
                              + str(item) + ", a temporary directory or the adapters' own: a session gets empty ones "
                              "of its own there. " + ("Work elsewhere" if path == workspace else "Expose less")
                              + ", or name another temporary directory (TMPDIR)")
    for path in exposed:
        for item in hidden:
            if item == path or item.is_relative_to(path):
                raise Refused("A session would see " + str(item) + ", which is hidden from it (hide, or the record "
                              "directory), through the exposed " + str(path) + "; expose less or hide the whole of it")
        for item in kept:
            if item != path and item.is_relative_to(path) and (item.exists() or item.is_symlink()):
                raise Refused("A session would see " + str(item) + ", which every sandbox keeps from its session (the "
                              "account's logins, keys and agents' sessions), through the exposed " + str(path)
                              + "; expose less, or expose " + str(item) + " itself when a session is to read it")
    # Of what every sandbox keeps back only what is there: a path of the list that an account does
    # not have is nothing a workspace's mount could show.
    for item in (*hidden, *(item for item in kept if item.exists() or item.is_symlink())):
        if item != workspace and item.is_relative_to(workspace):
            raise Refused("A session would see " + str(item) + ", which is hidden from it (hide, the record directory, "
                          "or what every sandbox keeps back), in its workspace " + str(workspace)
                          + "; it cannot lie inside a workspace")
    for program in sorted(started):
        if _under(program, hidden + kept) is not None and _under(program, exposed) is None:
            raise Refused("The " + CLI + " command (" + str(program) + ") lies under the hidden "
                          + str(_under(program, hidden + kept)) + ": no session could start it. Expose it or hide less")
    argv = [found[SANDBOX], "--ro-bind", "/", "/", "--dev", "/dev"]
    if devices:
        # The machine's accelerators, as a check's sandbox has them: nanolize hides no device from what runs
        # a test, so a designer's draft and the file's trial see the same.
        for device in sorted(path for pattern in DEVICES for path in glob.glob(pattern)):
            argv += ["--dev-bind", device, device]
    argv += [*_PROCESSES[processes(found[SANDBOX])], "--unshare-ipc", "--tmpfs", "/tmp"]
    # The machine's and the account's other temporary directories: programs keep sockets there too.
    for path in temporary:
        if path != _real("/tmp") and path != Path(path.anchor) and path.is_dir():
            argv += ["--tmpfs", str(path)]
    covers = [path for path in _outermost(hidden + kept) if path.is_dir()]
    for path in _outermost(hidden + kept):
        if path in covers:
            argv += ["--tmpfs", str(path)]
        elif path.exists():  # a file: the null device takes its place, so its text cannot be read
            argv += ["--ro-bind", os.devnull, str(path)]
    argv += ["--bind", str(lodging()), str(place)]
    _LODGED["cli"] = found[CLI]
    for path in sorted(set(exposed), key=lambda item: (len(item.parts), str(item))):
        argv += ["--ro-bind", str(path), str(path)]
    # What the owner exposes of the account's home directory, where a program looks for it: below the
    # session's own. Not over the directory in which Claude Code keeps what is the session's.
    around, kept_there = _real(Path.home()), place / ".claude"
    for path in sorted({_real(item) for item in settings["expose"]}, key=lambda item: (len(item.parts), str(item))):
        if path != around and path.is_relative_to(around):
            there = place / path.relative_to(around)
            if not there.is_relative_to(kept_there) and not kept_there.is_relative_to(there):
                argv += ["--ro-bind", str(path), str(there)]
    argv += ["--bind" if writable else "--ro-bind", str(workspace), str(workspace)]
    # What an install left outside the tree and the job's checks are lent (dependencies): the session finds
    # it at the same paths of its workspace, for reading, so what it runs there resolves what a check will.
    # Never one that is, holds or lies in what the sandbox hides, and none that may not be lent to a check.
    from .. import dependencies
    told = dependencies.told()
    if told:
        try:
            argv += dependencies.mounts(dependencies.lendable(workspace, told, hidden + kept), Path(lodging()) / "lent")
        except dependencies.Refused as error:
            raise Refused(error.strerror) from None
    if handoff is not None:
        argv += ["--bind", str(handoff), str(handoff)]
    # What stands over a hidden directory stays empty. Not where a mount of the session's own lies
    # exactly there (a workspace that the file hides from the other adapters' sessions): the last
    # mount at a path is the one that would be made read-only.
    theirs = {_real(workspace), place, *exposed, *([_real(handoff)] if handoff is not None else [])}
    for path in covers:
        if path not in theirs:
            argv += ["--remount-ro", str(path)]
    return argv + ["--chdir", str(workspace), "--die-with-parent"]


def stop_tool(found):
    """The name the installed Claude Code command line (``found[CLI]``) has for its tool that stops a
    background command of the session: the first of STOPS that stands in the command line's own
    file as a quoted name, or None where none does (an older command line, a wrapper script that
    starts one elsewhere). Read from the file, which asks no model: one look at a session's start
    (well under a second for the file of a few hundred megabytes that a command line is), and
    nothing is kept of it. Anything that goes wrong finds no name."""
    import mmap
    try:
        real = os.path.realpath(found[CLI])
        if not os.path.getsize(real):
            return None
        with open(real, "rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return next((name for name in STOPS if data.find(b'"' + name.encode() + b'"') >= 0), None)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def command(settings, tools, found):
    """One headless Claude Code session with ``tools``: no saved conversation, no setting source at
    all, a strict MCP configuration and no slash commands. Without a setting source the command
    line takes neither the owner's hooks, memory and connectors nor anything the working directory
    holds: its settings and hooks, its instruction files. A session's working directory is often a
    copy of code that the party being judged wrote, and a hook there would run in place of the
    command the session asked for. The prompt arrives on stdin and the events leave on stdout.
    A session with the shell tool also gets the tool that stops its own background commands, by
    the name the installed command line has for it (stop_tool), where it has one."""
    stop = stop_tool(found) if "Bash" in tools.split(",") else None
    tools = tools + "," + stop if stop else tools
    return ([found[CLI], "-p"] + (["--model", settings["model"]] if settings["model"] else [])
            + (["--effort", settings["effort"]] if settings["effort"] else [])
            + ["--output-format", "stream-json", "--verbose", "--setting-sources", "", "--strict-mcp-config",
               "--disable-slash-commands", "--no-session-persistence", "--dangerously-skip-permissions",
               "--tools", tools])


try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
except OSError:  # no C library to ask (not Linux): the keeper of a session then adopts nothing
    _LIBC = None


class _Stop(BaseException):
    """The keeper of a session was told to end it."""


def _told(*_):
    raise _Stop()


def _collect(but=None):
    """Collect every process this one adopted that has ended, except the one with the id ``but`` (the
    session itself, whose exit status its own handle takes). An ended process nobody collects
    stays in the process table for as long as the session runs."""
    while True:
        try:
            ended = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except (AttributeError, OSError):
            return
        if ended is None or ended.si_pid == but:
            return
        try:
            os.waitpid(ended.si_pid, os.WNOHANG)
        except ChildProcessError:
            pass


def _end_what_is_left(grace):
    """End every process below this one: asked first, killed after ``grace`` seconds; and again for
    what was started meanwhile. (Four rounds: a program that starts a new process faster than
    these find and kill it escapes; see "What the sandbox does not do".)"""
    own = process_identity(os.getpid())
    for wait in (grace, 0, 0, 0):
        if own is None or not descendant_identities(own):
            break
        terminate_owned_processes(own, include_root=False, grace=wait)
        _collect()


def _feed(stream, data):
    """Give a session its prompt on stdin; a session that ended without reading it all is no error."""
    try:
        stream.write(data)
        stream.close()
    except (OSError, ValueError):
        pass


def _keep(argv, workspace, data, env, output, grace, adapter):
    """Run a session and end everything it started; the body of the keeper, a process forked from
    the adapter that never returns.

    The keeper leads a process session of its own, so whoever kills the adapter's process group
    (nanolize stops an author's runner that way) does not kill it, and it adopts what the
    session's processes leave behind (a child subreaper). It ends all of that when the session
    has ended, when the adapter asks (SIGTERM, at the deadline), and when the adapter is gone
    (the kernel then sends the same signal; what is left is then killed at once). So a shell
    command a session started in the background, or one that ignores a signal or has a process
    group of its own, does not outlive the call. While the session runs it collects the adopted
    processes that have ended. Its exit status is the session's, or STOPPED when it was told to
    end it. Where the machine lets it adopt nothing, it says so in the session's output."""
    code = 1
    try:
        os.setsid()
        signal.signal(signal.SIGTERM, _told)
        # Not ignored: a signal a process ignores stays ignored in the program it starts, and a session
        # must start with SIGINT as every program does.
        signal.signal(signal.SIGINT, lambda *_: None)
        null = os.open(os.devnull, os.O_RDWR)
        for descriptor in (0, 1, 2):  # the adapter's own stdout is the harness's, never the keeper's
            os.dup2(null, descriptor)
        adopts = False
        if _LIBC is not None:
            try:
                adopts = _LIBC.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
                _LIBC.prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG
            except AttributeError:
                pass
        if not adopts:
            os.write(output, b"nanolize: this machine lets the adapter adopt no process; what a session's "
                             b"commands leave running may outlive the call\n")
        if os.getppid() != adapter:
            raise _Stop()
        try:
            process = subprocess.Popen(argv, cwd=str(workspace), env=env, stdin=subprocess.PIPE, stdout=output,
                                       stderr=output)
        except OSError as error:  # the program could not be started: the adapter reads why
            os.write(output, (type(error).__name__ + ": " + str(error) + "\n").encode("utf-8", "replace"))
            code = 127
        else:
            threading.Thread(target=_feed, args=(process.stdin, data), daemon=True).start()
            while process.poll() is None:
                _collect(process.pid)
                time.sleep(POLL)
            code = process.returncode if process.returncode >= 0 else 128 - process.returncode
            grace = LEFT
    except _Stop:
        code = STOPPED
        if os.getppid() != adapter:  # nobody waits for the session's last words any more
            grace = LEFT
    except BaseException:
        code = 1
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            _end_what_is_left(grace)
        finally:
            os._exit(code)


def _copy(source, stream, done, failed, keeper):
    """Write everything that arrives on the socket ``source`` to ``stream``, until its other end is
    closed; then say so (``done``). When the log cannot be written (a full disk), the error is
    kept in ``failed``, the keeper is told to end the session, which would only run on unread,
    and what still arrives is taken off the socket so that nothing blocks on it."""
    try:
        while True:
            data = source.recv(1 << 16)
            if not data:
                break
            if not failed:
                try:
                    left = memoryview(data)
                    while left:  # the log is not buffered: what a full disk refuses is not tried again when it closes
                        left = left[stream.write(left) or len(left):]
                except (OSError, ValueError) as error:
                    failed.append(error)
                    try:
                        os.kill(keeper, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        pass
    except OSError:  # the socket was shut by an adapter that is ending
        pass
    finally:
        done.set()


def _gone(keeper, until):
    """Wait for the keeper to exit, at most until the monotonic time ``until`` (for ever, for None);
    its wait status, or None when it has not exited by then."""
    while True:
        try:
            found, status = os.waitpid(keeper, os.WNOHANG)
        except ChildProcessError:
            return 256  # collected elsewhere: counts as exit status 1
        if found:
            return status
        if until is not None and time.monotonic() >= until:
            return None
        time.sleep(POLL)


def run(argv, workspace, text, log, seconds, *, grace=20, env=None):
    """Run one session with ``text`` on its stdin and everything it prints in the file ``log``.

    Returns (exit status, stopped): the session is stopped ``seconds`` after its start (never, for
    None) and then counts as exit status STOPPED. ``env`` is the session's environment (the
    adapter's own when None). The session's stdout and stderr are a socket, which the adapter
    copies into the log: a shell command of the session cannot open a socket by its path under
    /proc and so cannot write events into the stream from which its commands and its usage are
    read, as it could with a file or a pipe. A keeper process between the adapter and the session
    (_keep) ends the session and everything it started, also when the adapter itself is killed.

    A sandboxed session (``env`` names the session's own home: environment) gets its copy of the
    account's login before it starts, and the adapter keeps the copy for as long as the session
    runs (login.Keeper): the session holds an access token and nothing to renew it with.

    The log is opened before anything starts: without it no session runs. The call ends when the
    keeper has exited; a process that got away from it and still holds the stream does not make
    the call wait. A log that cannot be written ends the session and the call (Refused)."""
    try:
        stream = Path(log).open("wb", buffering=0)
    except OSError as error:
        raise Refused("A session's output cannot be written to " + str(log) + " (" + type(error).__name__
                      + "); no session was started") from None
    with stream:
        os.chmod(log, 0o600)
        kept = None
        if env is not None and "cli" in _LODGED and env.get("CLAUDE_CONFIG_DIR") == str(home() / ".claude"):
            own = {name: value for name, value in os.environ.items() if name not in (PRIVATE, PRIVATE_JSON)}
            own[PLAIN] = "1"
            kept = login.Keeper(config() / LOGIN, lodging(), _LODGED["cli"], private() / "renewal", own)
            try:
                if not kept.hand():
                    kept = None
            except OSError as error:
                raise Refused("A session's copy of the account's login cannot be written (" + type(error).__name__
                              + "); no session was started") from None
        ours, theirs = socket.socketpair()
        adapter = os.getpid()
        keeper = os.fork()
        if keeper == 0:
            try:
                ours.close()
                _keep(argv, workspace, text.encode("utf-8", "replace"), env, theirs.fileno(), grace, adapter)
            finally:
                os._exit(1)
        theirs.close()
        done, failed, status, stopped = threading.Event(), [], None, False
        threading.Thread(target=_copy, args=(ours, stream, done, failed, keeper), daemon=True).start()
        if kept is not None:  # after the keeper's process is made: a process is not forked with a second thread running
            kept.watch()
        try:
            status = _gone(keeper, None if seconds is None else time.monotonic() + seconds)
            if status is None:
                stopped = True
                try:
                    os.kill(keeper, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                status = _gone(keeper, time.monotonic() + grace + 2 * KILL_WAIT)
        finally:
            # The keeper did not end its session in time, or the adapter itself is being ended: it is asked
            # (again), given the time it gives its session, and then killed with its process group.
            for sent, wait in ((signal.SIGTERM, grace + 2 * KILL_WAIT), (signal.SIGKILL, None)):
                if status is not None:
                    break
                try:
                    os.killpg(keeper, sent)
                except (ProcessLookupError, PermissionError):
                    pass
                status = _gone(keeper, None if wait is None else time.monotonic() + wait)
            if kept is not None:
                kept.end()
            if not done.wait(STREAM):  # something still holds the stream: it is not waited for
                try:
                    ours.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                done.wait(STREAM)
            ours.close()
    if failed:
        raise Refused("A session's output could not be written to " + str(log) + " (" + type(failed[0]).__name__
                      + ": " + str(failed[0]) + "); the session was ended")
    code = os.waitstatus_to_exitcode(status)
    return (STOPPED, True) if stopped else (code if code >= 0 else 128 - code, False)


def _ended(*_):
    raise SystemExit(128 + signal.SIGTERM)


def end_with_session():
    """From here on a termination signal ends the adapter the ordinary way, so that the session it
    is running is ended first (run)."""
    signal.signal(signal.SIGTERM, _ended)


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _counts(event):
    """The tokens a result event reports: every model's (modelUsage), else the session's own block."""
    counts = dict.fromkeys(_COUNTS, 0)
    rows = event.get("modelUsage")
    if isinstance(rows, dict) and rows:
        names = ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens", "outputTokens")
        rows = list(rows.values())
    else:
        names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
        rows = [event.get("usage")]
    for row in rows:
        if isinstance(row, dict):
            for key, name in zip(_COUNTS, names):
                counts[key] += _count(row.get(name))
    return counts


def add(total, counts):
    for key in _COUNTS:
        total[key] += counts[key]
    return total


def no_tokens():
    return dict.fromkeys(_COUNTS, 0)


def usage(counts, written=False):
    """Token counts in the form of a nanolize.usage event: cached input is part of the input, and so
    is what was written to the cache. ``written`` names that part by itself as well
    (cache_write_tokens), for a role call: the harness counts the input and the output as before,
    and a task-effort study reads the categories apart."""
    return {"input_tokens": counts["input"] + counts["cache_creation"] + counts["cache_read"],
            "output_tokens": counts["output"], "cached_input_tokens": counts["cache_read"],
            **({"cache_write_tokens": counts["cache_creation"]} if written else {})}


def _text(content):
    """A tool result's text: it is a string or a list of text parts."""
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content or [] if isinstance(part, dict) and isinstance(part.get("text"), str))


def _events(log):
    """Every line of a session's output, one at a time (a long session's stream is large): the
    event it holds (a dict), or its text when it holds none."""
    with Path(log).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                yield line.strip()
                continue
            yield event if isinstance(event, dict) else ""


# The tools that show a session what files hold, and where each names the file or the directory. A shell
# command is read as one (runners.named_references); a tool that only lists names (Glob) shows nothing of a file.
READING = {"Read": ("file_path",), "Grep": ("path",)}


def read(log, lent=()):
    """What a session's event stream says.

    ``result``: its last result event, None when the session never finished. ``counts``: the tokens
    that event reports; without one (``from_result`` false), what the messages reported until the
    session ended and, for the output, the thinking the stream counted (``thought``). A message's
    own usage in the stream is the one of its start: its input as it was read, and a few output
    tokens whatever it then wrote. What a session that was stopped had thought until then is only
    in the stream's thinking_tokens events, an estimate in steps; without them a reviewer stopped
    after 855 seconds of work was on record with 86 output tokens, and a job's token budget counted
    that. The count stays a lower bound: what a message wrote beside its thinking is in no event
    before the result. ``model``: the model the session says it runs. ``commands``: one
    nanolize.command event for every shell command that came back, with the exit status the stream
    shows (none for a command started in the background). ``calls``: those events and, between
    them in the order the results came back, one nanolize.tool event for every call of another
    tool that came back, with the tool's name and whether its result was no error (``ok``) and
    nothing else of the call: what a tool was given and what it answered may name or hold what
    is private. A session that worked with file tools alone is then on record as one that
    worked. ``said``: what the command line said when the session failed (an error result's text,
    else its last line that is no event), shortened. ``opened``: the files of ``lent`` (the original
    files the call was lent, runners.lent_references) that the session named to something that
    shows what they hold: a file or a directory a reading tool was given, a command it ran, read
    with the working directory the session's shell keeps from one command to the next
    (runners.named_references, which says what counts and what the count is not).
    """
    from . import named_references
    result, model, asked, commands, plain, opened = None, None, {}, [], None, set()
    used, calls = {}, []  # the tool calls that are no shell command, by their id, until their result comes back
    shell = {}  # where the session's shell stands: it keeps its working directory between commands
    messages, thought = {}, 0
    for event in _events(log):
        if isinstance(event, str):
            plain = event or plain
            continue
        kind, message = event.get("type"), event.get("message")
        message = message if isinstance(message, dict) else {}
        if kind == "system" and event.get("subtype") == "init" and isinstance(event.get("model"), str):
            model = event["model"]
        if kind == "result":
            result = event
        if kind == "system" and event.get("subtype") == "thinking_tokens":
            thought += _count(event.get("estimated_tokens_delta"))
        if kind == "assistant" and isinstance(message.get("usage"), dict):
            # One message arrives in several events; the last one carries what it used.
            messages[message.get("id")] = message["usage"]
        content = message.get("content")
        for item in content if isinstance(content, list) else []:
            if not isinstance(item, dict):
                continue
            if lent and kind == "assistant" and item.get("type") == "tool_use":
                given = item.get("input") if isinstance(item.get("input"), dict) else {}
                if item.get("name") == "Bash":
                    named_references(given.get("command"), lent, opened, shell)
                for key in READING.get(item.get("name"), ()):
                    named_references(given.get(key), lent, opened, command=False)
            if kind == "assistant" and item.get("type") == "tool_use" and item.get("name") == "Bash":
                given = item.get("input") if isinstance(item.get("input"), dict) else {}
                # A command started in the background answers at once and without an exit status of its own:
                # it is no evidence that anything ran to its end.
                asked[item.get("id")] = None if given.get("run_in_background") else given.get("command")
            elif kind == "assistant" and item.get("type") == "tool_use" and isinstance(item.get("id"), str):
                used[item["id"]] = item.get("name")
            elif kind == "user" and item.get("type") == "tool_result" and item.get("tool_use_id") in asked:
                run_command = asked[item["tool_use_id"]]
                status = 0
                if item.get("is_error"):
                    found = re.search(r"Exit code (\d+)", _text(item.get("content")))
                    status = int(found.group(1)) if found and int(found.group(1)) else 1
                if isinstance(run_command, str) and run_command and isinstance(item["tool_use_id"], str):
                    commands.append({"type": "nanolize.command", "schema_version": 1, "command_id": item["tool_use_id"],
                                     "exit_code": status, "command": run_command})
                    calls.append(commands[-1])
            elif kind == "user" and item.get("type") == "tool_result" and item.get("tool_use_id") in used:
                name = used.pop(item["tool_use_id"])  # one event for a call, however often its result is repeated
                if isinstance(name, str) and name:
                    calls.append({"type": "nanolize.tool", "schema_version": 1, "tool": name,
                                  "ok": not item.get("is_error")})
    if result is not None:
        counts = _counts(result)
    else:
        counts = no_tokens()
        for row in messages.values():
            add(counts, _counts({"usage": row}))
        counts["output"] += thought
    said = None
    if result is not None and result.get("is_error") and isinstance(result.get("result"), str):
        said = result["result"]
    elif result is None:
        said = plain
    return {"result": result, "counts": counts, "from_result": result is not None, "model": model,
            "thought": 0 if result is not None else thought, "opened": opened,
            "commands": commands, "calls": calls, "said": " ".join(said.split())[:_SAID] if said else None}


def totals(sessions):
    """What a call's record (result.json) says of the call as a whole, in the same fields whatever the
    adapter wrote it: ``cost_usd``, what Claude Code said the call's sessions cost together (None
    when none of them said, which is not a cost of zero), ``cost_complete``, whether every session
    said what it cost (one that was stopped has no result and so no cost: Claude Code names a
    session's cost in its result alone, so the total is then a lower bound, and nothing here makes
    one up), and ``turns``, added up in the same way. ``sessions`` holds one entry for each session
    of the call, with ``cost_usd`` and ``turns`` as its result reported them.

    The record is for whoever reads a run's calls afterwards; nanolize's own reports count tokens
    and use no cost. A role call has one session, an author or a controller call may have several,
    and a reader that adds up the top-level field of every record must not miss those."""
    costs = [entry.get("cost_usd") for entry in sessions]
    costs = [cost for cost in costs if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0]
    turns = [entry.get("turns") for entry in sessions]
    turns = [count for count in turns if type(count) is int and count >= 0]
    return {"cost_usd": sum(costs) if costs else None, "cost_complete": bool(sessions) and len(costs) == len(sessions),
            "turns": sum(turns) if turns else None}


def finished(code, result):
    """Whether a session ended by itself with a successful result."""
    return code == 0 and bool(result) and result.get("subtype") == "success" and not result.get("is_error")


def say(event):
    """One event on the adapter's stdout, which the harness reads."""
    print(json.dumps(event), flush=True)


def say_usage(counts, cost=None, written=False):
    """The one aggregate of everything a call used. A role call also says what was written to the
    cache (``written``, see usage) and, as ``cost``, what Claude Code said the call cost."""
    say({"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls", "complete": True,
         "usage": usage(counts, written), **({"cost_usd": cost} if type(cost) in (int, float) else {})})


def say_opened(count):
    """How many of the original files the call was lent its sessions named to a command or a tool that
    shows what a file holds (read's ``opened``)."""
    from . import REFERENCE_OPENED
    say({"type": REFERENCE_OPENED, "schema_version": 1, "opened": count})


def say_counted(counts):
    """What one session of a call used, when the call's count is not whole (a session of it was
    stopped, so its tokens are those its messages reported until then). An aggregate would claim
    every call; this is the form in which the harness takes single counts, and with the error
    event of such a call it records the usage as partial."""
    say({"type": "turn.completed", "usage": usage(counts)})


def answering(argv, prog, description, adapter, call):
    """The command line of an adapter whose call answers with one JSON object (the controller's and a role's):
    ``--settings FILE RESULT_PATH SCHEMA_PATH``. Returns what ``call(settings, result path, schema path)`` returns
    with the settings loaded for ``adapter``, or a refusal's status."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--settings", required=True, help="the adapters' settings file (JSON)")
    parser.add_argument("result_path", help="where the answer is saved")
    parser.add_argument("schema_path", help="the JSON schema of the answer")
    options = parser.parse_args(argv)
    try:
        started_safely()
        return call(load(options.settings, adapter), Path(os.path.abspath(options.result_path)), Path(options.schema_path))
    except Refused as error:
        return refuse(error)


def refuse(error):
    """Say why no session started; returns the adapter's exit status."""
    say({"type": "error", "message": str(error)})
    return REFUSED


def failed(reason, said=None):
    """The error event of a call that brought no answer, with what the command line said (a usage
    limit, a refused login), which is how the harness tells a runner that could not run."""
    say({"type": "error", "message": reason + (": " + said if said else "")})


def write(path, text):
    """A private file of a call's record."""
    Path(path).write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)


@contextlib.contextmanager
def record(settings, beside=None):
    """The directory of one call's record: a new one under record_dir; without that setting, a new
    one in ``beside`` (the harness's own record of the call) or, without that either, a temporary
    one that goes when the call ends."""
    if settings["record_dir"]:
        directory = Path(settings["record_dir"]) / uuid.uuid4().hex
        directory.mkdir(mode=0o700, parents=True)
        yield directory
    elif beside is not None:
        directory = Path(beside) / "claude-session"
        directory.mkdir(mode=0o700, exist_ok=True)
        yield directory
    else:
        with tempfile.TemporaryDirectory(prefix="record-", dir=private()) as name:
            yield Path(name)


def describe(directory, settings, **fields):
    """What is known when a call starts (metadata.json): the model and the effort asked for (null: left to
    the command line); the sandbox setting is part of every record, and the adapters add how the
    sandbox keeps the session's processes apart (apart)."""
    write(Path(directory) / "metadata.json", json.dumps({
        "cli": CLI, "model": settings["model"], "effort": settings["effort"], "sandbox": settings["sandbox"],
        "started": time.time(), **fields}))


def request(result_path):
    """The harness's request beside a result path (effort_runner.run_agent writes request.json
    there: the role it calls, the time limit of the call), or {} when there is none."""
    return records.read_object(Path(result_path).parent / "request.json", {})


def limit(value, default):
    """A request's run_timeout as seconds, or ``default`` when it names none."""
    seconds = value.get("run_timeout")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        return default
    return float(seconds)


def reserve(limit, most):
    """How long before a limit of ``limit`` seconds a session is stopped, so that its call can still
    report: ``most`` seconds, and never more than a fifth of the limit. A call given four hours
    keeps all but ``most`` of them; one given five minutes (a trial of the runner) keeps four."""
    return min(most, max(0, limit) / 5)


def within(seconds):
    """A time span in the words of a prompt: whole minutes, or seconds when it is short."""
    return "%d minutes" % round(seconds / 60) if seconds >= 120 else "%d seconds" % max(1, seconds)
