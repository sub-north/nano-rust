# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Antigravity CLI (agy) only: a fresh, isolated headless agy session for every role of nanolize
that answers with one JSON object (test designers and reviewers, task-effort examiner/solver/judge).

    python -P -m nanolize.runners.agy_role --settings FILE RESULT_PATH SCHEMA_PATH

The harness contract of a role runner (effort_runner.run_agent) is unchanged: instructions and
payload arrive on stdin, the working directory is the role's workspace, the answer is written to
RESULT_PATH satisfying SCHEMA_PATH, and stdout carries nanolize.command, nanolize.tool,
nanolize.usage, and error events.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

from . import _agy_session as session

EARLY = 45
GRACE = 20
DEFAULT = 1500.0
LARGEST = 64 * 1024 * 1024


def main(argv=None):
    return session.answering(argv, "python -P -m nanolize.runners.agy_role",
                             "Run one nanolize role call as headless Antigravity CLI (agy only).",
                             "role", _call)


def _answer(path):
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
        # command, and a file that asks for a GPU is tried where one is visible (_agy_session.sandbox).
        sandbox_argv = session.sandbox(settings, workspace, found, handoff=handoff, covered=[result_path.parent],
                                       devices=True)
        environment = session.environment(settings, "role", workspace, found)
        handoff_note = (
            "Write your answer as one JSON object that satisfies the JSON schema in the file "
            + str(handoff / "schema.json") + " to the file " + str(handoff / "answer.json")
            + " (create it; write nothing else there). Apart from that file, work only in the current "
            "directory, do not use the network, and do not delegate to other agents."
        )
        if settings["sandbox"] == "none":
            handoff_note += " Nothing confines this session: change nothing outside the current directory."
        text = sys.stdin.read() + "\n\n" + handoff_note
        session.end_with_session()
        started = time.monotonic()
        deadline = started + seconds
        total, counted, sessions, complete, answer, code, stopped, said, model = (
            session.no_tokens(), [], [], True, None, 1, False, None, None
        )
        with session.record(settings, beside=result_path.parent) as directory:
            session.describe(directory, settings, adapter="role", role=asked.get("role"), workspace=str(workspace),
                             tools=own["tools"], limit=seconds, result_path=str(result_path),
                             processes=session.apart(settings, found))
            session.write(directory / "prompt.txt", text)
            attempt, expired_retries, transient_retried = 0, 0, False
            resume_conv, conv_cum, conv_turns, continuation = None, None, None, ""
            while True:
                attempt += 1
                command = sandbox_argv + session.command(
                    settings, own["tools"], found, workspace, handoff=handoff, conversation_id=resume_conv
                )
                run_text = (continuation + "\n" + handoff_note) if resume_conv else text
                log = directory / ("events.jsonl" if attempt == 1 else f"events-retry{attempt - 1}.jsonl")
                left = max(1.0, deadline - time.monotonic())
                before_token = session.token_stamp()
                code, stopped = session.run(command, workspace, run_text, log, left, grace=GRACE, env=environment)
                parsed = session.read(
                    log,
                    prior_counts=conv_cum if resume_conv else None,
                    prior_turns=conv_turns if resume_conv else None,
                )
                cid = parsed["conversation_id"]
                if cid:
                    conv_cum, conv_turns = parsed["cumulative_counts"], parsed["cumulative_turns"]
                for event in parsed["calls"]:
                    if attempt > 1 and event.get("type") == "nanolize.command":
                        event = {**event, "command_id": f"a{attempt}-{event['command_id']}"}
                    session.say(event)
                session.add(total, parsed["counts"])
                counted.append(parsed["counts"])
                complete = complete and parsed["from_result"]
                model, said = parsed["model"] or model, parsed["said"]
                answer = _answer(handoff / "answer.json") if code == 0 else None
                sessions.append({
                    "attempt": attempt, "exit_code": code, "ok": answer is not None, "timed_out": stopped,
                    "resumed": bool(resume_conv), "conversation_id": cid,
                    "turns": parsed["turns"], "model": parsed["model"],
                })
                if answer is not None or stopped or deadline - time.monotonic() < EARLY:
                    break
                if expired_retries < session.MAX_EXPIRED_RETRIES and session.can_retry_auth(said, before_token):
                    expired_retries += 1
                    resume_conv = cid
                    continuation = (
                        "A previous attempt stopped because its OAuth access token expired mid-session; "
                        "continue directly from where you left off."
                        if session.token_expired(said) else "Continue directly from where you left off."
                    )
                    continue
                if not transient_retried and session.can_retry_transient(said):
                    time.sleep(3)
                    transient_retried = True
                    resume_conv = cid if not resume_conv else None
                    if not resume_conv:
                        conv_cum, conv_turns = None, None
                    continuation = "Prior attempt stopped early; continue directly from where you left off."
                    continue
                break
            if answer is not None:
                result_path.write_bytes(answer)
            complete = complete and bool(session.usage(total)["input_tokens"])
            if complete:
                session.say_usage(total)
            elif answer is None and not complete:
                for counts in counted:
                    if any(counts.values()):
                        session.say_counted(counts)
            if answer is None:
                session.failed("Antigravity session did not write a usable answer", said)
            session.write(directory / "result.json", json.dumps({
                "exit_code": 0 if answer is not None else (code or 1), "ok": answer is not None,
                "timed_out": stopped, "sessions": sessions, **session.totals(sessions),
                "model": model, "usage": session.usage(total),
                "usage_from_final_event": complete,
                "seconds": time.monotonic() - started}))
        return 0 if answer is not None else 1
    finally:
        session.discard(handoff)


if __name__ == "__main__":
    raise SystemExit(main())
