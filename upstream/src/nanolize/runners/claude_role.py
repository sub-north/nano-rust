# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Claude Code only: a fresh, sandboxed, headless Claude Code session for every role of nanolize that
answers with one JSON object: test designers and their reviewers, and the
task-effort examiner, solver and judge. Never an author's or a controller's session.

    python -P -m nanolize.runners.claude_role --settings FILE RESULT_PATH SCHEMA_PATH

The harness contract of a role runner (effort_runner.run_agent) is unchanged: the instructions
and the payload arrive on stdin, the working directory is the role's workspace, the answer is
one JSON object written to RESULT_PATH that satisfies the JSON schema at SCHEMA_PATH, and stdout
carries one nanolize.usage aggregate and one nanolize.command event for every shell command the
session ran, with its exit status as the session's own event stream shows it (which is how the
harness confirms that a judge ran a check), and an error event when the call brought no answer.
Every other tool call whose result came back is one more event, which no reader of the contract
counts as a command:

    {"type": "nanolize.tool", "schema_version": 1, "tool": NAME, "ok": true | false}

``ok`` is false when the tool's result was an error. Nothing the tool was given or answered is in
the event: a file tool's path may be a private one. A session that read and wrote with file tools
and whose few shell commands failed is thereby told apart from one whose sandbox let nothing
run, which the commands alone do not show (a task-effort study reads these events from the
call's saved output).

The session runs inside bubblewrap and writes only its workspace and a home directory of its own
that goes with the session; see _claude_session.sandbox. Its /dev holds the machine's accelerators
(the device nodes a check's sandbox has), so a designer's draft sees the GPU its file's trial sees.
The harness's record of the call (the result path's directory) is hidden from it. The adapter
gives it a directory of its own with a copy of the schema, the session writes its answer there,
and the adapter saves that at RESULT_PATH. So no command of the session can write the events from
which its commands and its usage are read: not their file, and not their stream either, which is
a socket (_claude_session.run). What does write that stream is the command line's own process;
the adapter trusts it as it trusts the program. Without a sandbox ("sandbox": "none") nothing of
this holds.

The directories of the ``path`` settings go first on the session's PATH: that is how a test
designer or a task solver runs the project's tests with the interpreter the
checks use (a role's workspace is a copy of the repository and has no environment of its own).

The harness says how long the call may take (request.json beside the result path) and the
session is stopped 45 seconds before that (a fifth of a shorter limit), so that the record of a
call that ran out of time is still written. Without ``record_dir`` in the settings the call's record (prompt, events, result)
goes beside the harness's own, in ``claude-session``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time

from . import _claude_session as session

EARLY = 45  # seconds a session is stopped before the harness's limit at most, so that the call still reports
GRACE = 20  # seconds a stopped session gets to end by itself before it is killed
DEFAULT = 1500.0  # seconds a session gets when the harness names no limit
LARGEST = 64 * 1024 * 1024  # bytes of an answer (effort_runner's own upper bound)


def main(argv=None):
    return session.answering(argv, "python -P -m nanolize.runners.claude_role",
                             "Run one nanolize role call as headless Claude Code (Claude Code only).", "role", _call)


def _answer(path):
    """The bytes of the answer a session left at ``path``, or None when it left no JSON there. What a
    session left is opened as itself: a link is not followed, and anything but a file of a
    sensible size (a pipe would never end) is no answer."""
    try:
        opened = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        status = os.fstat(opened)
        if not stat.S_ISREG(status.st_mode) or status.st_size > LARGEST:
            return None
        data = b""
        while len(data) <= LARGEST:
            more = os.read(opened, 1 << 20)
            if not more:
                break
            data += more
        json.loads(data)
    except (OSError, ValueError):
        return None
    finally:
        os.close(opened)
    return data


def _call(settings, result_path, schema_path):
    own = settings["role"]
    found = session.programs(settings)
    workspace = Path.cwd().resolve()
    asked = session.request(result_path)
    allowed = session.limit(asked, None)
    seconds = DEFAULT if allowed is None else allowed - session.reserve(allowed, EARLY)
    handoff = Path(tempfile.mkdtemp(prefix="answer-", dir=session.private()))
    try:
        try:
            shutil.copyfile(schema_path, handoff / "schema.json")
        except OSError:
            raise session.Refused("The answer's JSON schema cannot be read: " + str(schema_path)) from None
        # With the machine's accelerators in its /dev: a test designer runs its drafts with the checks'
        # command, and a file that asks for a GPU is tried where one is visible (_claude_session.sandbox).
        command = (session.sandbox(settings, workspace, found, handoff=handoff, covered=[result_path.parent], devices=True)
                   + session.command(settings, own["tools"], found))
        environment = session.environment(settings, "role", workspace)
        text = (sys.stdin.read() + "\n\nWrite your answer as one JSON object that satisfies the JSON schema in the file "
                + str(handoff / "schema.json") + " to the file " + str(handoff / "answer.json")
                + " (create it; write nothing else there). Apart from that file, work only in the current "
                "directory, do not use the network, and do not delegate to other agents.")
        if settings["sandbox"] == "none":
            text += " Nothing confines this session: change nothing outside the current directory."
        session.end_with_session()
        started = time.monotonic()
        with session.record(settings, beside=result_path.parent) as directory:
            session.describe(directory, settings, adapter="role", role=asked.get("role"), workspace=str(workspace),
                             tools=own["tools"], limit=seconds, result_path=str(result_path),
                             processes=session.apart(settings, found))
            session.write(directory / "prompt.txt", text)
            code, stopped = session.run(command, workspace, text, directory / "events.jsonl", seconds, grace=GRACE,
                                        env=environment)
            found = session.read(directory / "events.jsonl")
            # What the harness counts as executed commands and, between them, the calls of the other tools.
            for event in found["calls"]:
                session.say(event)
            answer = _answer(handoff / "answer.json") if code == 0 else None
            if answer is not None:
                result_path.write_bytes(answer)
            complete = found["from_result"] and bool(session.usage(found["counts"])["input_tokens"])
            if complete:
                session.say_usage(found["counts"], (found["result"] or {}).get("total_cost_usd"), written=True)
            elif answer is None and not found["from_result"] and any(found["counts"].values()):
                # A stopped session: what its messages reported; the error event below makes the count partial.
                session.say_counted(found["counts"])
            if answer is None:
                session.failed("Claude session did not write a usable answer", found["said"])
            result = found["result"] or {}
            # A role call is one session: its cost and turns go on record in the fields of every adapter's record.
            session.write(directory / "result.json", json.dumps({
                "exit_code": code, "ok": answer is not None, "timed_out": stopped,
                **session.totals([{"cost_usd": result.get("total_cost_usd"), "turns": result.get("num_turns")}]),
                "model": found["model"], "usage": session.usage(found["counts"]),
                # Of a stopped session: how much of the output count is the stream's estimate of its thinking.
                "usage_from_final_event": complete, **({"estimated_thinking_tokens": found["thought"]}
                                                       if found["thought"] else {}),
                "seconds": time.monotonic() - started}))
        return 0 if answer is not None else 1
    finally:
        session.discard(handoff)  # whatever the session left in it


if __name__ == "__main__":
    raise SystemExit(main())
