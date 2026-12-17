# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Antigravity CLI (agy) only: what nanolize's three agy adapters share
(agy_author, agy_controller, agy_role).

An adapter runs headless Antigravity CLI (``agy --input-format stream-json --output-format
stream-json``) for one call of nanolize's harness and translates its event stream into what
the harness reads. Every session uses an isolated per-call home directory containing a
stripped copy of the OAuth token (no refresh token) and a custom agent definition
(``nanolize-runner``) with ``inheritMcp: false``, ``inheritCustomizations: false``, and an
explicit non-delegating tool allowlist. When ``sandbox`` is ``"bwrap"`` (the default), the
session also runs inside bubblewrap with the same filesystem and process confinement as the
Claude Code adapters.

The settings file is one JSON object; an unknown key is refused by name:

    {"model": "...",              MODEL unless written otherwise; null: the CLI's own
     "effort": "low" ... "max",   EFFORT unless written otherwise (omitted when model carries
                                  an effort suffix like -high or -xhigh); null: the CLI's own
     "sandbox": "bwrap" | "none", "bwrap" unless written otherwise
     "hide": [paths],             not visible in the sandbox, beside what every sandbox keeps back
     "expose": [paths],           mounted read-only
     "record_dir": path,          where each call's prompt, events and result go
     "path": [directories],       first on a session's PATH
     "author": {"effort", "sandbox", "path", "timeout", "attempts", "retry_pause", "tools", "prompt_prefix",
                "base_python", "dependencies", "forbidden_in_dependencies"},
     "controller": {"effort", "sandbox", "path", "timeout", "tools", "prompt_prefix"},
     "role": {"effort", "sandbox", "path", "tools"}}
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
from pathlib import Path

from .. import confinement, records
from ..check_sandbox import (
    DEVICES,  # the machine's accelerators, by the patterns of their device nodes (sandbox)
)
from ..execution_backends import (
    KILL_WAIT,
    descendant_identities,
    process_identity,
    terminate_owned_processes,
)
from . import _agy_login as login

CLI = "agy"
SANDBOX = "bwrap"
AGENT_NAME = "nanolize-runner"
REFUSED = 2
OFFLINE = "Do not use the network in this session: fetch, download and install nothing.\n"
STOPPED = 124
PRIVATE, PRIVATE_JSON, OUTSIDE = confinement.PRIVATE, confinement.PRIVATE_JSON, confinement.OUTSIDE
STALE = 7 * 86400
MODEL = "gemini-4-neon"
EFFORT = "xhigh"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
SETTINGS = {"model": MODEL, "effort": EFFORT, "sandbox": SANDBOX, "hide": [], "expose": [], "record_dir": None,
            "path": []}
DEFAULT_RW_TOOLS = "run_command,view_file,write_to_file,replace_file_content,multi_replace_file_content"
DEFAULT_RO_TOOLS = "run_command,view_file"
BLOCKS = {
    "author": {"effort": None, "sandbox": None, "path": [], "timeout": None, "attempts": 3, "retry_pause": 180,
               "tools": DEFAULT_RW_TOOLS, "prompt_prefix": [], "base_python": None, "dependencies": None,
               "forbidden_in_dependencies": []},
    "controller": {"effort": None, "sandbox": None, "path": [], "timeout": None, "tools": DEFAULT_RO_TOOLS,
                   "prompt_prefix": []},
    "role": {"effort": None, "sandbox": None, "path": [], "tools": DEFAULT_RW_TOOLS},
}
# Built-in Antigravity agent tool allowlist names (none delegates to another agent or reaches the web).
TOOLS = (
    "run_command", "manage_task",
    "read_file", "write_file", "edit_file",
    "view_file", "write_to_file", "replace_file_content",
    "multi_replace_file_content", "grep_search", "find_by_name", "list_dir",
    "sed_file", "notebook_edit",
)
# Canonical tool names as reported in stream-json step_update events that inspect file contents.
READING = {
    "read_file": ("Path", "path", "file_path", "AbsolutePath"),
    "view_file": ("AbsolutePath", "Path", "path", "file_path"),
    "grep_search": ("SearchPath", "Path", "path"),
}
_COUNTS = ("input", "cache_read", "output", "thinking")
_SAID = 500
LEFT = 0.3
POLL = 0.1
STREAM = 1.0
_EXIT_CODE = re.compile(r"(?:^|\n)Command exited with code (\d+)\.")
_UNFINISHED_REASONS = frozenset({"print_timeout", "error", "canceled", "cancelled", "interrupted"})
_TOKEN_EXPIRED = re.compile(r"oauth2:\s*token expired|refresh token is not set", re.IGNORECASE)
_AUTH_PROMPT = re.compile(r"Authentication required\.\s*Please visit the URL to log in:", re.IGNORECASE)
_AUTH_REQUIRED = re.compile(r"authentication required", re.IGNORECASE)
_TRANSIENT_API = re.compile(
    r"INVALID_ARGUMENT|UNAVAILABLE|DEADLINE_EXCEEDED|INTERNAL|response may be truncated|stream error",
    re.IGNORECASE,
)
_AUTH_REFRESH_WAIT = 12.0
MAX_EXPIRED_RETRIES = 12


def token_expired(said):
    """Whether ``said`` indicates an in-process OAuth access-token expiry mid-session."""
    return isinstance(said, str) and bool(_TOKEN_EXPIRED.search(said))


def can_retry_transient(said):
    """Whether ``said`` indicates a transient backend or truncated-output error worth retrying."""
    return isinstance(said, str) and bool(_TRANSIENT_API.search(said))


def token_stamp():
    """State fingerprint of the account's OAuth token file before a session starts."""
    return login.stamp(config() / login.CONFIG_SUB / login.LOGIN)


def can_retry_auth(said, before_stamp, wait=_AUTH_REFRESH_WAIT):
    """Whether a failed session should retry with a refreshed OAuth token.

    Mid-session token expiry (``token_expired``) happens because ``agy`` caches its access token in
    memory at startup while ``Keeper`` renews the account token on disk in the background; verify
    that the account token on disk is still valid or rotated within ``wait`` seconds before retrying.
    A startup ``Authentication required`` failure retries only if the account token file existed
    before the call and is replaced with a fresh token within ``wait`` seconds.
    """
    expired_mid_session = token_expired(said)
    if not expired_mid_session and not (isinstance(said, str) and _AUTH_REQUIRED.search(said) and before_stamp is not None):
        return False
    if before_stamp is None:
        return False
    account_token = config() / login.CONFIG_SUB / login.LOGIN
    deadline = time.monotonic() + max(0.0, wait)
    while time.monotonic() <= deadline:
        now = login.stamp(account_token)
        if now is not None:
            envelope = login.read(account_token)
            left = login.remaining(envelope)
            if envelope is not None:
                if expired_mid_session and (left is None or left > login.DUE or (now != before_stamp and left > 0)):
                    return True
                if not expired_mid_session and now != before_stamp and (left is None or left > login.DUE):
                    return True
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    return False


class Refused(ValueError):
    """The adapter cannot start a session as its settings and this machine are; the text says why."""


def started_safely():
    """Refuse to run in an interpreter that imports from its working directory."""
    if not getattr(sys.flags, "safe_path", False):
        raise Refused("Start this adapter with python -P (python -P -m nanolize.runners.<name> ...): without it "
                      "Python imports modules from the working directory, which is the session's workspace")


def _model_effort_suffix(model):
    if not isinstance(model, str):
        return None
    for level in EFFORTS:
        if model.endswith("-" + level):
            return level
    return None


def _path(value, name):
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
    names = [item.strip() for item in value.split(",")] if isinstance(value, str) else []
    if not names or not all(tool in TOOLS for tool in names):
        raise Refused(name + " must be names separated by commas out of " + ", ".join(TOOLS)
                      + ": a session gets no other tool, so that it cannot delegate to another agent")
    return ",".join(names)


def _sandbox(value, name):
    if value not in (SANDBOX, "none"):
        raise Refused(name + ' must be "' + SANDBOX + '" or "none"')
    return value


def _effort(value, name):
    if value is not None and not (isinstance(value, str) and value in EFFORTS):
        raise Refused(name + " must be one of " + ", ".join(EFFORTS) + ", or null for the command line's own")
    return value


def _block(value, name):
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
    """Load and validate the agy adapters' settings file."""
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
    settings["hide"] += [item for item in confinement.private() if item not in settings["hide"]]
    explicit_effort = "effort" in value
    if adapter is not None and settings[adapter]["sandbox"] is not None:
        settings["sandbox"] = settings[adapter]["sandbox"]
    if adapter is not None and "effort" in value.get(adapter, {}):
        settings["effort"] = settings[adapter]["effort"]
        explicit_effort = True
    # Antigravity CLI rejects conflicting --effort when --model already embeds an effort suffix.
    suffix = _model_effort_suffix(settings["model"])
    if suffix is not None:
        if not explicit_effort or settings["effort"] == suffix:
            settings["effort"] = None
        elif settings["effort"] is not None:
            raise Refused(
                f'model "{settings["model"]}" already includes effort "{suffix}" and conflicts with '
                f'effort "{settings["effort"]}"; pass the base model name or omit effort'
            )
    return settings


def programs(settings):
    """Locate ``agy`` and (when sandboxed) ``bwrap`` on absolute PATH entries."""
    absolute = os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry))
    found = {name: shutil.which(name, path=absolute) if absolute else None for name in (CLI, SANDBOX)}
    if found[CLI] is None:
        raise Refused("The " + CLI + " command (Antigravity CLI) is not on PATH; this adapter runs Antigravity CLI only")
    if settings["sandbox"] != "none" and found[SANDBOX] is None:
        raise Refused("The sandbox program " + SANDBOX + " (bubblewrap) is not on PATH. Install it, or write "
                      '"sandbox": "none" in the settings file to run sessions without a sandbox')
    if settings["sandbox"] == "none":
        print('nanolize agy adapter: this session runs without a sandbox ("sandbox": "none" in its '
              "settings file)", file=sys.stderr, flush=True)
    return {name: os.path.abspath(path) if path else None for name, path in found.items()}


def private():
    """Private per-account scratch directory for agy adapters (hidden from every sandbox)."""
    path = confinement.agy_adapters()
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
    found, current = [], Path("/")
    for part in Path(path).parts[1:]:
        step = current / part
        if step.is_symlink():
            found.append(step)
        current = _real(step)
    return found


config = confinement.gemini_config


def home():
    """Sandboxed session home path (mounted over lodging() inside bwrap)."""
    return _real(private()) / "home"


_LODGED = {}


def lodging():
    """Per-call temporary home directory on disk (cleaned up when the adapter exits)."""
    if "home" not in _LODGED:
        own = private()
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


def prepare_home(tools_csv):
    """Populate the isolated session home with empty plugins/MCP and the locked-down runner agent."""
    root = lodging()
    cfg = root / ".gemini" / "config"
    agents = cfg / "agents"
    cli_dir = root / ".gemini" / "antigravity-cli"
    for directory in (root / ".gemini", cfg, agents, cli_dir):
        directory.mkdir(mode=0o700, exist_ok=True)
    (cfg / "config.json").write_text('{"plugins":{}}\n', encoding="utf-8")
    (cfg / "mcp_config.json").write_text('{"mcpServers":{}}\n', encoding="utf-8")
    tool_lines = "\n".join("  - " + name for name in tools_csv.split(",") if name)
    agent_md = (
        "---\n"
        f"name: {AGENT_NAME}\n"
        "description: Isolated nanolize runner session\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "tools:\n"
        f"{tool_lines}\n"
        "inheritMcp: false\n"
        "inheritCustomizations: false\n"
        "---\n"
        "Follow only the instructions in the user prompt. Work only in the current workspace "
        "directory and never delegate to other agents.\n"
    )
    (agents / f"{AGENT_NAME}.md").write_text(agent_md, encoding="utf-8")
    return root


def discard(path):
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
    return confinement.kept_back()


_PROCESSES, processes = confinement.PROCESSES, confinement.processes


def apart(settings, found):
    return None if settings["sandbox"] == "none" else processes(found[SANDBOX])


def visible(path, settings, *, itself=False):
    path = Path(path) if itself else _real(path)
    hidden = [_real(item) for item in (*settings["hide"], *filter(None, [settings["record_dir"]]))] + withheld()
    if _under(path, [_real(item) for item in settings["expose"]]) is not None:
        return True
    if _under(path, hidden) is not None:
        return False
    return _under(path, confinement.temporary()) is None


def unseen_interpreter(settings, workspace, shown=()):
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
            holder = next((root for root in roots if _under(place, [Path(root), _real(root)]) is not None), str(place))
            if holder not in unseen:
                unseen.append(holder)
    return unseen


def environment(settings, adapter, workspace, found, first=()):
    """Build the session's environment, always isolating HOME to the call's private lodging."""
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
    # Never inherit the host agy session's loopback LS address, CSRF token, or app-data vars.
    made = {name: value for name, value in os.environ.items()
            if name not in (PRIVATE, PRIVATE_JSON) and not name.startswith("ANTIGRAVITY_")}
    if entries:
        made["PATH"] = os.pathsep.join([*entries, *filter(None, [os.environ.get("PATH")])])
    _LODGED["cli"] = found[CLI]
    session_home = str(home()) if settings["sandbox"] != "none" else str(lodging())
    if settings["sandbox"] != "none":
        for name in OUTSIDE:
            made.pop(name, None)
    else:
        for name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
            made.pop(name, None)
    made["HOME"] = session_home
    return made


def sandbox(settings, workspace, found, *, writable=True, shown=(), handoff=None, covered=(), devices=False):
    """The bubblewrap prefix for a sandboxed session, or [] when sandbox is 'none'.

    When ``devices`` is True (role sessions only, never author or controller), the machine's
    accelerator device nodes (``check_sandbox.DEVICES``) are bound into the fresh ``/dev`` so a
    test designer running drafts sees the same GPU as the check sandbox."""
    if settings["sandbox"] == "none":
        return []
    workspace = Path(workspace)
    unnamed = confinement.misnamed()
    if unnamed:
        held = ", ".join(json.dumps(item) for item in unnamed)[:_SAID]
        if confinement.taken() == PRIVATE_JSON:
            raise Refused(PRIVATE_JSON + " must be one JSON array of absolute paths and holds " + held + ": what it was "
                          "to name as private cannot be hidden from a session, so none is started.")
        raise Refused("What the harness named as private (" + PRIVATE + ") holds " + held
                      + ", which is no absolute path: stop the job and resume it under upgraded nanolize.")
    hidden = [_real(path) for path in settings["hide"]] + [_real(path) for path in covered]
    for path in _outermost(hidden):
        try:
            os.stat(path)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise Refused("The hidden " + str(path) + " cannot be looked at (" + type(error).__name__ + "), so it "
                              "cannot be covered and a session might read it; no session is started.") from None
    own, place, temporary = _real(private()), home(), confinement.temporary()
    other_adapters = {_real(path) for path in (confinement.adapters(),)
                      if path is not None and _under(_real(path), temporary) is not None}
    kept = [item for item in withheld() if item != own and item not in other_adapters]
    if _under(own, temporary) is None:
        hidden.append(own)
    if settings["record_dir"]:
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
    for inside in dict.fromkeys([_real(config()), _real(Path.home() / ".gemini")]):
        for program in sorted(started):
            # Bind only the executable itself, never an ancestor directory under ~/.gemini (which holds tokens/state).
            if program != inside and program.is_relative_to(inside) and _under(program, exposed) is None:
                exposed.append(program)
    for path in (*exposed, workspace):
        for item in (*temporary, own):
            if item == path or item.is_relative_to(path):
                what = "The workspace " if path == workspace else "A session would get the exposed "
                raise Refused(what + str(path) + (" is or holds " if path == workspace else ", which is or holds ")
                              + str(item) + ", a temporary directory or the adapters' own.")
    for path in exposed:
        for item in hidden:
            if item == path or item.is_relative_to(path):
                raise Refused("A session would see " + str(item) + ", which is hidden from it (hide, or the record "
                              "directory), through the exposed " + str(path))
        for item in kept:
            if item != path and item.is_relative_to(path) and (item.exists() or item.is_symlink()):
                raise Refused("A session would see " + str(item) + ", which every sandbox keeps from its session, "
                              "through the exposed " + str(path))
    for item in (*hidden, *(item for item in kept if item.exists() or item.is_symlink())):
        if item != workspace and item.is_relative_to(workspace):
            raise Refused("A session would see " + str(item) + ", which is hidden from it, in its workspace " + str(workspace))
    for program in sorted(started):
        if _under(program, hidden + kept) is not None and _under(program, exposed) is None:
            raise Refused("The " + CLI + " command (" + str(program) + ") lies under the hidden "
                          + str(_under(program, hidden + kept)) + ": no session could start it.")
    argv = [found[SANDBOX], "--ro-bind", "/", "/", "--dev", "/dev"]
    if devices:
        for device in sorted(path for pattern in DEVICES for path in glob.glob(pattern)):
            argv += ["--dev-bind", device, device]
    argv += [*_PROCESSES[processes(found[SANDBOX])], "--unshare-ipc", "--tmpfs", "/tmp"]
    for path in temporary:
        if path != _real("/tmp") and path != Path(path.anchor) and path.is_dir():
            argv += ["--tmpfs", str(path)]
    covers = [path for path in _outermost(hidden + kept) if path.is_dir()]
    for path in _outermost(hidden + kept):
        if path in covers:
            argv += ["--tmpfs", str(path)]
        elif path.exists():
            argv += ["--ro-bind", os.devnull, str(path)]
    argv += ["--bind", str(lodging()), str(place)]
    for path in sorted(set(exposed), key=lambda item: (len(item.parts), str(item))):
        argv += ["--ro-bind", str(path), str(path)]
    around, kept_there = _real(Path.home()), place / ".gemini"
    for path in sorted({_real(item) for item in settings["expose"]}, key=lambda item: (len(item.parts), str(item))):
        if path != around and path.is_relative_to(around):
            there = place / path.relative_to(around)
            if not there.is_relative_to(kept_there) and not kept_there.is_relative_to(there):
                argv += ["--ro-bind", str(path), str(there)]
    argv += ["--bind" if writable else "--ro-bind", str(workspace), str(workspace)]
    from .. import dependencies
    told = dependencies.told()
    if told:
        try:
            argv += dependencies.mounts(dependencies.lendable(workspace, told, hidden + kept), Path(lodging()) / "lent")
        except dependencies.Refused as error:
            raise Refused(error.strerror) from None
    if handoff is not None:
        argv += ["--bind", str(handoff), str(handoff)]
    theirs = {_real(workspace), place, *exposed, *([_real(handoff)] if handoff is not None else [])}
    for path in covers:
        if path not in theirs:
            argv += ["--remount-ro", str(path)]
    return argv + ["--chdir", str(workspace), "--die-with-parent"]


def command(settings, tools, found, workspace, *, handoff=None, conversation_id=None):
    """Build the headless ``agy`` argv using the isolated custom agent and stream-json protocol."""
    prepare_home(tools)
    trusted = [str(workspace)]
    if handoff is not None:
        trusted.append(str(handoff))
    cli_settings = {
        "trustedWorkspaces": trusted,
        "allowNonWorkspaceAccess": False,
        "disableSlashCommands": True,
        "enableTerminalSandbox": False,
    }
    argv = [found[CLI], "--input-format", "stream-json", "--output-format", "stream-json",
            "--agent", AGENT_NAME]
    if isinstance(conversation_id, str) and conversation_id:
        argv += ["--conversation", conversation_id]
    if settings["model"]:
        argv += ["--model", settings["model"]]
    if settings["effort"]:
        argv += ["--effort", settings["effort"]]
    if handoff is not None:
        argv += ["--add-dir", str(handoff)]
    argv += ["--dangerously-skip-permissions", "--disable-slash-commands",
             "--settings", json.dumps(cli_settings, separators=(",", ":"))]
    return argv


try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
except OSError:
    _LIBC = None


class _Stop(BaseException):
    """The keeper of a session was told to end it."""


def _told(*_):
    raise _Stop()


def _collect(but=None):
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
    own = process_identity(os.getpid())
    for wait in (grace, 0, 0, 0):
        if own is None or not descendant_identities(own):
            break
        terminate_owned_processes(own, include_root=False, grace=wait)
        _collect()


def _feed(stream, data):
    try:
        stream.write(data)
        stream.close()
    except (OSError, ValueError):
        pass


def _keep(argv, workspace, data, env, output, grace, adapter):
    code = 1
    try:
        os.setsid()
        signal.signal(signal.SIGTERM, _told)
        signal.signal(signal.SIGINT, lambda *_: None)
        null = os.open(os.devnull, os.O_RDWR)
        for descriptor in (0, 1, 2):
            os.dup2(null, descriptor)
        adopts = False
        if _LIBC is not None:
            try:
                adopts = _LIBC.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
                _LIBC.prctl(1, signal.SIGTERM, 0, 0, 0)    # PR_SET_PDEATHSIG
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
        except OSError as error:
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
        if os.getppid() != adapter:
            grace = LEFT
    except BaseException:
        code = 1
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            _end_what_is_left(grace)
        finally:
            os._exit(code)


def _copy(source, stream, done, failed, keeper, auth_blocked=None):
    saw_init = False
    pending = b""
    try:
        while True:
            data = source.recv(1 << 16)
            if not data:
                break
            if not failed:
                try:
                    left = memoryview(data)
                    while left:
                        left = left[stream.write(left) or len(left):]
                except (OSError, ValueError) as error:
                    failed.append(error)
                    try:
                        os.kill(keeper, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        pass
            if auth_blocked is not None and not saw_init and not auth_blocked:
                chunk = pending + data
                lines = chunk.splitlines(keepends=True)
                pending = b""
                for line in lines:
                    if not line.endswith(b"\n"):
                        pending = line[-4096:]
                        break
                    if b'"event":"init"' in line or b'"event": "init"' in line:
                        saw_init = True
                        pending = b""
                        break
                    if _AUTH_PROMPT.search(line.decode("utf-8", "replace")):
                        auth_blocked.append(True)
                        try:
                            os.kill(keeper, signal.SIGTERM)
                        except (ProcessLookupError, PermissionError):
                            pass
                        break
    except OSError:
        pass
    finally:
        done.set()


def _gone(keeper, until):
    while True:
        try:
            found, status = os.waitpid(keeper, os.WNOHANG)
        except ChildProcessError:
            return 256
        if found:
            return status
        if until is not None and time.monotonic() >= until:
            return None
        time.sleep(POLL)


def encode_prompt(text):
    """Encode a single prompt turn as one NDJSON ``user`` message for ``agy --input-format stream-json``."""
    return (json.dumps({"event": "user", "message": {"content": text}}, ensure_ascii=False) + "\n").encode(
        "utf-8", "replace"
    )


def run(argv, workspace, text, log, seconds, *, grace=20, env=None):
    """Run one headless agy session with ``text`` sent as a stream-json user message."""
    try:
        stream = Path(log).open("wb", buffering=0)
    except OSError as error:
        raise Refused("A session's output cannot be written to " + str(log) + " (" + type(error).__name__
                      + "); no session was started") from None
    with stream:
        os.chmod(log, 0o600)
        kept = None
        if env is not None and "cli" in _LODGED and env.get("HOME") in (str(home()), str(lodging())):
            own = {name: value for name, value in os.environ.items()
                   if name not in (PRIVATE, PRIVATE_JSON) and not name.startswith("ANTIGRAVITY_")}
            account_token = config() / login.CONFIG_SUB / login.LOGIN
            kept = login.Keeper(account_token, lodging(), _LODGED["cli"], private() / "renewal", own)
            try:
                if not kept.hand():
                    kept = None
            except OSError as error:
                raise Refused("A session's copy of the account's login cannot be written (" + type(error).__name__
                              + "); no session was started") from None
        ours, theirs = socket.socketpair()
        adapter = os.getpid()
        payload = encode_prompt(text)
        keeper = os.fork()
        if keeper == 0:
            try:
                ours.close()
                _keep(argv, workspace, payload, env, theirs.fileno(), grace, adapter)
            finally:
                os._exit(1)
        theirs.close()
        done, failed, auth_blocked, status, stopped = threading.Event(), [], [], None, False
        threading.Thread(target=_copy, args=(ours, stream, done, failed, keeper, auth_blocked), daemon=True).start()
        if kept is not None:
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
            if not done.wait(STREAM):
                try:
                    ours.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                done.wait(STREAM)
            ours.close()
    if failed:
        raise Refused("A session's output could not be written to " + str(log) + " (" + type(failed[0]).__name__
                      + ": " + str(failed[0]) + "); the session was ended")
    if auth_blocked:
        return 1, False
    code = os.waitstatus_to_exitcode(status)
    return (STOPPED, True) if stopped else (code if code >= 0 else 128 - code, False)


def _ended(*_):
    raise SystemExit(128 + signal.SIGTERM)


def end_with_session():
    signal.signal(signal.SIGTERM, _ended)


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _counts(usage_obj):
    counts = dict.fromkeys(_COUNTS, 0)
    if not isinstance(usage_obj, dict):
        return counts
    counts["input"] = _count(usage_obj.get("input_tokens"))
    counts["cache_read"] = _count(usage_obj.get("cache_read_tokens"))
    counts["output"] = _count(usage_obj.get("output_tokens"))
    counts["thinking"] = _count(usage_obj.get("thinking_tokens"))
    if counts["thinking"] > counts["output"]:
        counts["output"] = counts["thinking"]
    return counts


def add(total, counts):
    for key in _COUNTS:
        total[key] += counts[key]
    return total


def no_tokens():
    return dict.fromkeys(_COUNTS, 0)


def usage(counts):
    """Token counts in ``nanolize.usage`` format (total input = uncached + cache_read)."""
    return {
        "input_tokens": counts["input"] + counts["cache_read"],
        "output_tokens": counts["output"],
        "cached_input_tokens": counts["cache_read"],
        "reasoning_output_tokens": min(counts["thinking"], counts["output"]),
    }


def _events(log):
    with Path(log).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                yield line.strip()
                continue
            yield event if isinstance(event, dict) else ""


def _command_exit_code(output, error):
    """Extract shell exit code from an agy ``run_command`` tool output, or None if backgrounded."""
    text = output if isinstance(output, str) else ""
    found = _EXIT_CODE.search(text)
    if found:
        return int(found.group(1))
    if "Tool is running as a background task" in text:
        return None
    return 1 if error else 0


def read(log, lent=(), *, prior_counts=None, prior_turns=None):
    """Parse an agy ``stream-json`` transcript into result, token counts, commands, tools, and opened references.

    When resuming an existing ``--conversation`` within the same adapter call, ``agy`` reports
    cumulative conversation totals in ``result.usage`` and ``result.num_turns`` while ``step_update``
    events contain only the current invocation's steps. Passing ``prior_counts`` / ``prior_turns``
    converts cumulative ``result`` fields into per-invocation deltas so callers never double-count.
    """
    from . import named_references

    result, model, conversation_id, commands, calls, plain, agy_error, opened = (
        None, None, None, [], [], None, None, set()
    )
    step_usages = {}
    recorded_tools = set()
    for event in _events(log):
        if isinstance(event, str):
            if event.startswith("AGY_ERROR:"):
                try:
                    detail = json.loads(event[len("AGY_ERROR:"):].strip())
                    if isinstance(detail, dict) and isinstance(detail.get("short_error"), str) and detail["short_error"]:
                        agy_error = detail["short_error"]
                except ValueError:
                    pass
            elif event.startswith("error:") and not agy_error:
                agy_error = event[len("error:"):].strip() or agy_error
            elif _AUTH_REQUIRED.match(event) and not agy_error:
                agy_error = event
            plain = event or plain
            continue
        if isinstance(event.get("conversation_id"), str) and event["conversation_id"]:
            conversation_id = event["conversation_id"]
        kind = event.get("event")
        if kind == "init":
            payload = event.get("init") if isinstance(event.get("init"), dict) else {}
            if isinstance(payload.get("conversation_id"), str) and payload["conversation_id"]:
                conversation_id = payload["conversation_id"]
            if isinstance(payload.get("model"), str) and payload["model"]:
                model = payload["model"]
        elif kind == "result":
            payload = event.get("result")
            if isinstance(payload, dict):
                result = payload
                if isinstance(payload.get("conversation_id"), str) and payload["conversation_id"]:
                    conversation_id = payload["conversation_id"]
        elif kind == "step_update":
            payload = event.get("step_update")
            if not isinstance(payload, dict):
                continue
            if isinstance(payload.get("conversation_id"), str) and payload["conversation_id"]:
                conversation_id = payload["conversation_id"]
            step_index = payload.get("step_index")
            step_type = payload.get("step_type")
            state = payload.get("state")
            if state == "DONE" and isinstance(payload.get("usage"), dict) and step_index is not None:
                step_usages[step_index] = payload["usage"]
            if step_type == "tool" and state in ("DONE", "ERROR"):
                dedup_key = step_index if step_index is not None else len(recorded_tools)
                if dedup_key in recorded_tools:
                    continue
                recorded_tools.add(dedup_key)
                info = payload.get("tool_info") if isinstance(payload.get("tool_info"), dict) else {}
                name = payload.get("tool_name") or info.get("name")
                params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
                output = info.get("output")
                error = info.get("error")
                is_error = bool(error) or state == "ERROR"
                if lent and isinstance(name, str):
                    if name == "run_command":
                        named_references(params.get("CommandLine"), lent, opened, None)
                    for key in READING.get(name, ()):
                        if key in params:
                            named_references(params.get(key), lent, opened, command=False)
                if name == "run_command":
                    cmd = params.get("CommandLine")
                    status = _command_exit_code(output, is_error)
                    if isinstance(cmd, str) and cmd and status is not None:
                        entry = {
                            "type": "nanolize.command", "schema_version": 1,
                            "command_id": "step-" + str(dedup_key),
                            "exit_code": status, "command": cmd,
                        }
                        commands.append(entry)
                        calls.append(entry)
                elif isinstance(name, str) and name:
                    calls.append({
                        "type": "nanolize.tool", "schema_version": 1,
                        "tool": name, "ok": not is_error,
                    })
    from_result = result is not None and isinstance(result.get("usage"), dict)
    if from_result:
        raw_counts = _counts(result["usage"])
        if prior_counts is not None:
            counts = {key: max(0, raw_counts[key] - prior_counts.get(key, 0)) for key in _COUNTS}
            cumulative_counts = {key: max(prior_counts.get(key, 0), raw_counts[key]) for key in _COUNTS}
        else:
            counts = raw_counts
            cumulative_counts = dict(raw_counts)
    else:
        counts = no_tokens()
        for row in step_usages.values():
            add(counts, _counts(row))
        if prior_counts is not None:
            cumulative_counts = {key: prior_counts.get(key, 0) + counts[key] for key in _COUNTS}
        else:
            cumulative_counts = dict(counts)
    raw_turns = result.get("num_turns") if isinstance(result, dict) else None
    if type(raw_turns) is int and raw_turns >= 0:
        if type(prior_turns) is int and prior_turns >= 0 and raw_turns >= prior_turns:
            turns = raw_turns - prior_turns
            cumulative_turns = raw_turns
        else:
            turns = raw_turns
            cumulative_turns = (prior_turns if type(prior_turns) is int and prior_turns >= 0 else 0) + raw_turns
    else:
        turns = None
        cumulative_turns = prior_turns
    said = None
    if result is not None and isinstance(result.get("error"), str) and result["error"]:
        said = result["error"]
    elif result is not None and (result.get("status") != "SUCCESS" or not finished(0, result)):
        said = agy_error or plain or result.get("finished_reason") or result.get("status")
    elif result is None:
        said = agy_error or plain
    return {
        "result": result, "counts": counts, "cumulative_counts": cumulative_counts,
        "turns": turns, "cumulative_turns": cumulative_turns,
        "from_result": from_result, "model": model, "conversation_id": conversation_id,
        "opened": opened, "commands": commands, "calls": calls,
        "said": " ".join(str(said).split())[:_SAID] if said else None,
    }


def totals(sessions):
    turns = [entry.get("turns") for entry in sessions]
    turns = [count for count in turns if type(count) is int and count >= 0]
    return {"cost_usd": None, "cost_complete": False, "turns": sum(turns) if turns else None}


def finished(code, result):
    """Whether an agy session ended cleanly with a full terminal SUCCESS result."""
    if code != 0 or not isinstance(result, dict):
        return False
    if result.get("status") != "SUCCESS" or result.get("error"):
        return False
    reason = result.get("finished_reason")
    return not (isinstance(reason, str) and reason.lower() in _UNFINISHED_REASONS)


def say(event):
    print(json.dumps(event), flush=True)


def say_usage(counts):
    say({"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls", "complete": True,
         "usage": usage(counts)})


def say_opened(count):
    from . import REFERENCE_OPENED
    say({"type": REFERENCE_OPENED, "schema_version": 1, "opened": count})


def say_counted(counts):
    say({"type": "turn.completed", "usage": usage(counts)})


def answering(argv, prog, description, adapter, call):
    """The command line of an adapter whose call answers with one JSON object (the controller's and a role's):
    ``--settings FILE RESULT_PATH SCHEMA_PATH``."""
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
    say({"type": "error", "message": str(error)})
    return REFUSED


def failed(reason, said=None):
    say({"type": "error", "message": reason + (": " + said if said else "")})


def write(path, text):
    Path(path).write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)


@contextlib.contextmanager
def record(settings, beside=None):
    if settings["record_dir"]:
        directory = Path(settings["record_dir"]) / uuid.uuid4().hex
        directory.mkdir(mode=0o700, parents=True)
        yield directory
    elif beside is not None:
        directory = Path(beside) / "agy-session"
        directory.mkdir(mode=0o700, exist_ok=True)
        yield directory
    else:
        with tempfile.TemporaryDirectory(prefix="record-", dir=private()) as name:
            yield Path(name)


def describe(directory, settings, **fields):
    write(Path(directory) / "metadata.json", json.dumps({
        "cli": CLI, "model": settings["model"], "effort": settings["effort"], "sandbox": settings["sandbox"],
        "started": time.time(), **fields}))


def request(result_path):
    return records.read_object(Path(result_path).parent / "request.json", {})


def limit(value, default):
    seconds = value.get("run_timeout")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        return default
    return float(seconds)


def reserve(limit_seconds, most):
    return min(most, max(0, limit_seconds) / 5)


def within(seconds):
    return "%d minutes" % round(seconds / 60) if seconds >= 120 else "%d seconds" % max(1, seconds)
