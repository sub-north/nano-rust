# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Antigravity CLI (agy) only: the author of a nanolize job as fresh, isolated headless agy sessions.

    python -P -m nanolize.runners.agy_author --settings FILE

The harness contract of an author (execution._run_runner) is unchanged: the prompt arrives on
stdin, the working directory is the authoring workspace and the exit status is the result (0:
the session finished; 124: it was stopped at its time limit). Stdout carries normalized result,
usage, reference-opened, and error events identical to claude_author.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import _agy_session as session
from . import lent_references

DEADLINE = "NANOLIZE_RUNNER_DEADLINE"
EARLY = 300
SHORTEST = 60
GRACE = 30
STARTUP_HOOKS = ("sitecustomize.py", "usercustomize.py")
LINKED = "owner-dependencies.pth"


def _seconds(own):
    limits = [] if own["timeout"] is None else [own["timeout"]]
    try:
        ends = float(os.environ[DEADLINE])
    except (KeyError, ValueError):
        ends = math.inf
    if math.isfinite(ends):
        limits.append(ends - time.time())
    if not limits:
        return None
    limit = min(limits)
    return max(SHORTEST, limit - session.reserve(limit, EARLY))


def _refuse_environment(reason):
    raise session.Refused("The author's environment in the workspace (.venv) is not as the adapter made it: " + reason
                          + ". Remove .venv from the workspace; the next call makes it again")


def _link_dependencies(workspace, version, dependencies):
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
            if os.path.lexists(local):
                try:
                    shutil.rmtree(local)
                except OSError as error:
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
    unseen = session.unseen_interpreter(settings, workspace, shown)
    if unseen:
        raise session.Refused(
            "A session will not find the interpreter this adapter runs in (" + sys.executable + "): "
            + ", ".join(unseen) + " lies under /tmp or a hidden path. The author's prompt names that interpreter "
            "for counting its tokens (python -P -m nanolize count-tokens .), which could then not run. Add "
            + ", ".join(unseen) + ' to "expose" in the settings file (the adapter does not expose an environment '
            "by itself: an owner knows what else is installed in it)"
        )


def _result_line(found, succeeded):
    result, counts = found["result"] or {}, found["counts"]
    subtype = "success" if succeeded else (result.get("finished_reason") or result.get("status") or "stopped")
    line = {
        "type": "result",
        "subtype": subtype,
        "is_error": not succeeded,
        **({} if found["from_result"] else {"partial": True}),
        "num_turns": found["turns"],
        "usage": {
            "input_tokens": counts["input"],
            "cache_read_input_tokens": counts["cache_read"],
            "output_tokens": counts["output"],
            "reasoning_output_tokens": min(counts["thinking"], counts["output"]),
        },
    }
    if line["is_error"] and found["said"]:
        line["result"] = found["said"]
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -P -m nanolize.runners.agy_author",
                                     description="Run a nanolize author call as headless Antigravity CLI (agy only).")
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
    sandbox_argv = session.sandbox(settings, workspace, found, shown=shown)
    environment = session.environment(settings, "author", workspace, found, [first] if first else [])
    prompt = sys.stdin.read()
    session.end_with_session()
    started, seconds = time.monotonic(), _seconds(own)
    deadline = None if seconds is None else started + seconds
    total, sessions, complete, succeeded, code, said, model = session.no_tokens(), [], True, False, 1, None, None
    lent, opened = lent_references(workspace), set()
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="author", workspace=str(workspace), tools=own["tools"],
                         limit=seconds, processes=session.apart(settings, found))
        attempt, expired_retries, continuation = 0, 0, ""
        resume_conv, conv_cum, conv_turns = None, None, None
        while attempt < own["attempts"] + expired_retries:
            attempt += 1
            command = sandbox_argv + session.command(
                settings, own["tools"], found, workspace, conversation_id=resume_conv
            )
            left = None if deadline is None else max(SHORTEST, deadline - time.monotonic())
            clock = "" if left is None else time.strftime(
                "Session started %Y-%m-%d %H:%M:%S UTC; hard wall-clock limit "
                + session.within(left - session.reserve(left, EARLY)) + ".\n", time.gmtime())
            if resume_conv:
                text = clock + session.OFFLINE + continuation
            else:
                text = opening + clock + session.OFFLINE + continuation + prompt
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else "events-retry%d.jsonl" % (attempt - 1))
            before_token = session.token_stamp()
            code, stopped = session.run(command, workspace, text, log, left, grace=GRACE, env=environment)
            parsed = session.read(
                log, lent,
                prior_counts=conv_cum if resume_conv else None,
                prior_turns=conv_turns if resume_conv else None,
            )
            cid = parsed["conversation_id"]
            if cid:
                conv_cum, conv_turns = parsed["cumulative_counts"], parsed["cumulative_turns"]
            opened |= parsed["opened"]
            succeeded = session.finished(code, parsed["result"])
            model, said = parsed["model"] or model, parsed["said"]
            session.add(total, parsed["counts"])
            if parsed["from_result"] or any(parsed["counts"].values()):
                session.say(_result_line(parsed, succeeded))
            complete = complete and parsed["from_result"]
            sessions.append({
                "attempt": attempt, "exit_code": code, "succeeded": succeeded, "timed_out": stopped,
                "resumed": bool(resume_conv), "conversation_id": cid,
                "status": (parsed["result"] or {}).get("status"),
                "finished_reason": (parsed["result"] or {}).get("finished_reason"),
                "turns": parsed["turns"],
                "model": parsed["model"],
            })
            if succeeded or stopped:
                break
            if expired_retries < session.MAX_EXPIRED_RETRIES and (
                    deadline is None or deadline - time.monotonic() >= 2 * EARLY) and (
                    session.can_retry_auth(said, before_token)):
                # agy caches its OAuth token in memory at startup and cannot reload the refreshed
                # disk copy mid-session; restart immediately and resume the in-progress conversation.
                expired_retries += 1
                resume_conv = cid
                if session.token_expired(said):
                    continuation = (
                        "A previous attempt stopped because its OAuth access token expired mid-session; "
                        + ("continue directly from where you left off in this workspace and finish the remaining work.\n"
                           if resume_conv else
                           "inspect existing files in this workspace and finish the remaining work.\n")
                    )
                else:
                    continuation = ""
                continue
            if attempt >= own["attempts"] + expired_retries or (
                    deadline is not None and deadline - time.monotonic() < own["retry_pause"] + 2 * EARLY):
                break
            if session.can_retry_transient(said):
                resume_conv = cid if not resume_conv else None
                if not resume_conv:
                    conv_cum, conv_turns = None, None
                continuation = "Prior attempt stopped early; continue.\n"
                time.sleep(min(5, own["retry_pause"]))
                continue
            resume_conv, conv_cum, conv_turns, continuation = None, None, None, ""
            time.sleep(own["retry_pause"])
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        if lent:
            session.say_opened(len(opened))
        if not succeeded:
            session.failed("Antigravity session did not finish successfully", said)
        status = 0 if succeeded else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
