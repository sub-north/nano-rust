# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Claude Code only: the author of a nanolize job as fresh, sandboxed, headless Claude Code sessions.

    python -P -m nanolize.runners.claude_author --settings FILE

The harness contract of an author (execution._run_runner) is unchanged: the prompt arrives on
stdin, the working directory is the authoring workspace and the exit status is the result (0: the
session finished; 124: it was stopped at its time limit). Stdout carries what the job reads and
nothing of the session's own text: for every session, its result in the form Claude Code reports
one (the tokens it used, and its error text when it failed, which is how the job tells a runner
that could not run from one whose work was rejected; for a session that was stopped, marked
partial, what its messages reported until then), one nanolize.usage aggregate when every
session's count is whole, one nanolize.reference event that says how many of the original files
the job lent the call (the workspace's .nanolize-rewrite/reference/) its sessions' tool calls
named, and an error event when the call brought nothing.

Each session runs inside bubblewrap and writes only its workspace and a home directory of its
own that goes with the session; see _claude_session.sandbox.
A session that fails is tried again in the same workspace (``attempts``, ``retry_pause`` seconds
apart): its files stay and the next one continues from them.

With ``base_python`` the adapter makes ``.venv`` in the workspace (without pip) and puts it first
on the session's PATH (never on its own: see _environment), before the directories of the
``path`` settings. With ``dependencies``, a directory of links to installed packages, that environment
imports them: the directory and exactly the targets of its links are mounted read-only. A
dependency directory that holds a name of ``forbidden_in_dependencies`` (the target's own
packages) or a Python startup hook is refused: an author must not find the original there.

A job's prompt tells its author to count its tokens with the job's interpreter by its path, which
is the one this adapter runs in. A sandboxed session that would not find it (it lies under /tmp
or a hidden path and is not exposed) is not started: see _require_interpreter.

The call stops its session 300 seconds before nanolize would stop the adapter (a fifth of the
time there is, when that is less), so that what the call used is still reported: nanolize gives
that time in NANOLIZE_RUNNER_DEADLINE (an epoch time), ``timeout`` in the settings (the seconds
nanolize allows one call) can only shorten it, and with neither the adapter sets no limit of its
own.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import _claude_session as session
from . import lent_references

DEADLINE = "NANOLIZE_RUNNER_DEADLINE"  # the epoch time at which nanolize stops this process
EARLY = 300  # seconds a session is stopped before nanolize's limit at most, so that the call still reports
SHORTEST = 60  # seconds a session gets at least
GRACE = 30  # seconds a stopped session gets to end by itself before it is killed
STARTUP_HOOKS = ("sitecustomize.py", "usercustomize.py")
LINKED = "owner-dependencies.pth"  # in the environment's site-packages: one line, the dependency directory


def _seconds(own):
    """Seconds from now after which a session is stopped, or None for no limit of the adapter's own."""
    limits = [] if own["timeout"] is None else [own["timeout"]]
    try:
        ends = float(os.environ[DEADLINE])
    except (KeyError, ValueError):
        ends = math.inf
    if math.isfinite(ends):
        limits.append(ends - time.time())
    if not limits:
        return None
    limit = min(limits)  # nanolize stops the adapter at its own time, whatever the settings say
    return max(SHORTEST, limit - session.reserve(limit, EARLY))


def _refuse_environment(reason):
    raise session.Refused("The author's environment in the workspace (.venv) is not as the adapter made it: " + reason
                          + ". Remove .venv from the workspace; the next call makes it again")


def _link_dependencies(workspace, version, dependencies):
    """Write the line that makes the workspace's environment import from ``dependencies``, without
    following anything a session left: every directory on the way is opened as itself (a link in
    its place is refused), and the file is made new (what stood there, a link included, is
    removed, never written through)."""
    try:
        directory = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for name in (".venv", "lib", "python" + version, "site-packages"):
                inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = inner
            try:
                os.unlink(LINKED, dir_fd=directory)
            except FileNotFoundError:
                pass
            made = os.open(LINKED, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            with os.fdopen(made, "w", encoding="utf-8") as stream:
                stream.write(str(dependencies) + "\n")
        finally:
            os.close(directory)
    except OSError as error:
        _refuse_environment("a link or a missing directory on the way to its site-packages (" + type(error).__name__ + ")")


def _environment(own, workspace, settings):
    """Make the author's Python environment in ``workspace``. Returns what a sandbox must show for it,
    read-only (the dependency directory, the targets of its links and the interpreter the
    environment was made from where the sandbox would not show it: the machine is visible
    everywhere else, so it needs a mount of its own only under /tmp or a hidden directory), and
    the directory that goes first on the session's PATH, None without an environment.

    The workspace is the session's: an earlier session may have left anything in ``.venv``. So the
    adapter runs nothing of it and follows no link in it. Everything it needs to know it asks
    ``base_python``, which the owner named; and it runs that with ``-I`` and outside the workspace,
    so that no file of the workspace is imported."""
    if not own["base_python"]:
        return [], None
    dependencies = None
    if own["dependencies"]:
        dependencies = Path(own["dependencies"])
        if not dependencies.is_dir():
            raise session.Refused("author.dependencies is not a directory: " + own["dependencies"])
        dependencies = dependencies.resolve()
        if any(os.path.lexists(dependencies / name) for name in (*own["forbidden_in_dependencies"], *STARTUP_HOOKS)):
            raise session.Refused("The dependency directory holds target code or a Python startup hook")
    local = workspace / ".venv"

    def base(*arguments):
        return subprocess.run([own["base_python"], "-I", *arguments], check=True, cwd="/", stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        version, prefix = json.loads(base(
            "-c", "import json, sys; print(json.dumps(['%d.%d' % sys.version_info[:2], sys.base_prefix]))").stdout)
        if local.is_symlink():
            _refuse_environment(".venv is a link")
        packages = local / "lib" / ("python" + version) / "site-packages"
        if not os.path.lexists(local / "bin" / "python") or not os.path.lexists(packages):
            if os.path.lexists(local):  # half an environment: taken away whole (links in it are removed, not followed)
                try:
                    shutil.rmtree(local)
                except OSError as error:  # a file in its place, or something in it that cannot be removed
                    _refuse_environment("it is not whole and cannot be removed (" + type(error).__name__ + ")")
            base("-m", "venv", "--without-pip", str(local))
    except session.Refused:
        raise
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        said = getattr(error, "stderr", b"") or b""
        raise session.Refused("author.base_python could not make the author's environment: "
                              + (said.decode("utf-8", "replace").strip().splitlines() or [type(error).__name__])[-1]) from None
    shown = [] if session.visible(prefix, settings) else [prefix]
    if dependencies is not None:
        _link_dependencies(workspace, version, dependencies)
        shown += [str(dependencies)] + sorted({str(path.resolve()) for path in dependencies.iterdir()
                                                if path.is_symlink() and path.exists()})
    return shown, str(local / "bin")


def _require_interpreter(settings, workspace, shown):
    """Refuse when a sandboxed session could not start the interpreter this adapter runs in.

    A job tells its author to count its tokens with the job's own interpreter, by its path
    (``python -P -m nanolize count-tokens .``: rewrite.count_command), and that is this interpreter
    when the adapter is started with it, as the documentation's command is. Out of the session's
    sight, the count could not run: the author would guess its size, or fetch a tokenizer although
    it is told not to. So no session is started, and the refusal names what to expose.

    The adapter does not expose it by itself, as it does the installation behind ``base_python``:
    an environment holds whatever was installed in it (the target too, where that is installed
    there), and whether a session may read all of that is the owner's to judge."""
    unseen = session.unseen_interpreter(settings, workspace, shown)
    if unseen:
        raise session.Refused(
            "A session will not find the interpreter this adapter runs in (" + sys.executable + "): "
            + ", ".join(unseen) + " lies under /tmp or a hidden path. The author's prompt names that interpreter "
            "for counting its tokens (python -P -m nanolize count-tokens .), which could then not run. Add "
            + ", ".join(unseen) + ' to "expose" in the settings file (the adapter does not expose an environment '
            "by itself: an owner knows what else is installed in it)")


def _result_line(found):
    """A session's result as the job reads a Claude Code result: what it used, and its text only when
    it is the command line's error. A session that was stopped has no result of its own: its line
    says so (``partial``) and holds what its messages reported until then."""
    result, counts = found["result"] or {"subtype": "stopped", "is_error": True}, found["counts"]
    line = {"type": "result", "subtype": result.get("subtype"), "is_error": bool(result.get("is_error")),
            **({} if found["from_result"] else {"partial": True}),
            "num_turns": result.get("num_turns"), "total_cost_usd": result.get("total_cost_usd"),
            "usage": {"input_tokens": counts["input"], "cache_creation_input_tokens": counts["cache_creation"],
                      "cache_read_input_tokens": counts["cache_read"], "output_tokens": counts["output"]}}
    if line["is_error"] and found["said"]:
        line["result"] = found["said"]
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -P -m nanolize.runners.claude_author",
                                     description="Run a nanolize author call as headless Claude Code (Claude Code only).")
    parser.add_argument("--settings", required=True, help="the adapters' settings file (JSON)")
    options = parser.parse_args(argv)
    try:
        session.started_safely()
        return _call(session.load(options.settings, "author"))
    except session.Refused as error:
        return session.refuse(error)


def _call(settings):
    own = settings["author"]
    found = session.programs(settings)
    workspace = Path.cwd().resolve()
    opening = session.prefix(own["prompt_prefix"], "author")
    shown, first = _environment(own, workspace, settings)
    _require_interpreter(settings, workspace, shown)
    command = session.sandbox(settings, workspace, found, shown=shown) + session.command(settings, own["tools"], found)
    # Only the session finds programs in its workspace first; the adapter's own PATH stays as it was.
    environment = session.environment(settings, "author", workspace, [first] if first else [])
    prompt = sys.stdin.read()
    session.end_with_session()
    started, seconds = time.monotonic(), _seconds(own)
    deadline = None if seconds is None else started + seconds
    total, sessions, complete, succeeded, code, said, model = session.no_tokens(), [], True, False, 1, None, None
    lent, opened = lent_references(workspace), set()  # the original files this call is lent, and those a session opened
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="author", workspace=str(workspace), tools=own["tools"],
                         limit=seconds, processes=session.apart(settings, found))
        for attempt in range(1, own["attempts"] + 1):
            left = None if deadline is None else max(SHORTEST, deadline - time.monotonic())
            # The model is told a limit that ends before the adapter's, by the reserve the adapter itself
            # keeps before nanolize's: time to leave the work in order.
            clock = "" if left is None else time.strftime(
                "Session started %Y-%m-%d %H:%M:%S UTC; hard wall-clock limit "
                + session.within(left - session.reserve(left, EARLY)) + ".\n", time.gmtime())
            text = opening + clock + session.OFFLINE + prompt
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else "events-retry%d.jsonl" % (attempt - 1))
            code, stopped = session.run(command, workspace, text, log, left, grace=GRACE, env=environment)
            found = session.read(log, lent)
            opened |= found["opened"]
            succeeded = session.finished(code, found["result"])
            model, said = found["model"] or model, found["said"]
            session.add(total, found["counts"])
            if found["from_result"] or any(found["counts"].values()):
                session.say(_result_line(found))
            complete = complete and found["from_result"]
            sessions.append({"attempt": attempt, "exit_code": code, "succeeded": succeeded, "timed_out": stopped,
                             "subtype": (found["result"] or {}).get("subtype"), "turns": (found["result"] or {}).get("num_turns"),
                             "cost_usd": (found["result"] or {}).get("total_cost_usd"), "model": found["model"],
                             **({"estimated_thinking_tokens": found["thought"]} if found["thought"] else {})})
            # A failed session keeps its files; the next one continues from them, when there is time for one.
            if succeeded or stopped or attempt == own["attempts"] or (
                    deadline is not None and deadline - time.monotonic() < own["retry_pause"] + 2 * EARLY):
                break
            time.sleep(own["retry_pause"])
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        if lent:
            session.say_opened(len(opened))
        if not succeeded:
            session.failed("Claude session did not finish successfully", said)
        status = 0 if succeeded else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
