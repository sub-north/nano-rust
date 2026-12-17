# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Claude Code only: the controller of a nanolize job as a fresh, sandboxed, headless Claude Code session.

    python -P -m nanolize.runners.claude_controller --settings FILE RESULT_PATH SCHEMA_PATH

The harness contract of a role runner (effort_runner.run_agent) is unchanged: the round's prompt
arrives on stdin, the working directory is the round's workspace, the answer is one JSON object
saved at RESULT_PATH (its JSON schema is at SCHEMA_PATH), and stdout carries one nanolize.usage
aggregate and, when the call brought no answer, an error event.

The session's final message is the answer: the adapter saves it, the session writes no file. A
message counts as an answer when it is one JSON object with every key the schema requires, each
of the JSON type the schema gives it; the harness then checks the whole schema. So the adapter
serves every call that asks for one object, whatever its schema (a job's rounds, a review's
chat, a trial). A session that finished with a message that is no such object is asked once
more, when there is time for it.

The session runs inside bubblewrap with its workspace mounted read-only and the harness's
record of the call (the result path's directory) hidden; see _claude_session.sandbox. The
harness says how long the call may take (request.json beside the
result path; ``timeout`` in the settings can only shorten it) and the session is stopped 45 seconds
before that (a fifth of a shorter limit), so that what the call used is still reported: one aggregate when every session's
count is whole, else one count for each session (a stopped session's is what its messages
reported until then), which the harness records as partial.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

from . import _claude_session as session

EARLY = 45  # seconds a session is stopped before the harness's limit at most, so that the call still reports
SHORTEST = 30  # seconds a session gets at least
GRACE = 20  # seconds a stopped session gets to end by itself before it is killed
DEFAULT = 900.0  # the harness's limit when neither it nor the settings name one (controller_policy.run_timeout)
AGAIN = 240  # seconds that must be left for a second session
HAND_IN = ("Your final message is your answer: exactly one JSON object in the format the instructions below "
           "specify, with no other text and no code fence. Do not write it to a file; the adapter saves it.\n")
_TYPES = {"null": lambda value: value is None, "boolean": lambda value: type(value) is bool,
          "integer": lambda value: type(value) is int, "number": lambda value: type(value) in (int, float),
          "string": lambda value: isinstance(value, str), "array": lambda value: isinstance(value, list),
          "object": lambda value: isinstance(value, dict)}


def usable(value, schema):
    """Whether ``value`` is an answer to save: an object with every key ``schema`` requires, each of
    the JSON type the schema gives it. This tells an answer from a message that is none; the
    harness checks the rest of the schema."""
    if not isinstance(value, dict):
        return False
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    for key in _required(schema):
        if key not in value:
            return False
        kinds = properties[key].get("type") if isinstance(properties.get(key), dict) else None
        kinds = [kinds] if isinstance(kinds, str) else kinds if isinstance(kinds, list) else []
        if kinds and not any(kind not in _TYPES or _TYPES[kind](value[key]) for kind in kinds):
            return False
    return True


def _required(schema):
    required = schema.get("required")
    return [key for key in required if isinstance(key, str)] if isinstance(required, list) else []


def answer_of(text, schema):
    """The answer a final message holds: the message itself, a fenced block in it, or what lies
    between its outermost braces; None when none of them is one (usable)."""
    if not isinstance(text, str):
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    for candidate in (text.strip(), fenced.group(1) if fenced else None,
                      text[text.find("{"):text.rfind("}") + 1] if "{" in text and "}" in text else None):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if usable(value, schema):
            return value
    return None


def main(argv=None):
    return session.answering(argv, "python -P -m nanolize.runners.claude_controller",
                             "Run a nanolize controller round as headless Claude Code (Claude Code only).", "controller", _call)


def _call(settings, result_path, schema_path):
    own = settings["controller"]
    found = session.programs(settings)
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        schema = None
    if not isinstance(schema, dict):
        raise session.Refused("The answer's JSON schema cannot be read: " + str(schema_path))
    workspace = Path.cwd().resolve()
    opening = session.prefix(own["prompt_prefix"], "controller")
    command = (session.sandbox(settings, workspace, found, writable=False, covered=[result_path.parent])
               + session.command(settings, own["tools"], found))
    environment = session.environment(settings, "controller", workspace)
    prompt = sys.stdin.read()
    session.end_with_session()
    started = time.monotonic()
    # The harness stops the adapter at its own limit, whatever the settings say: theirs can only be shorter.
    limits = [limit for limit in (own["timeout"], session.limit(session.request(result_path), None)) if limit is not None]
    allowed = min(limits) if limits else DEFAULT
    deadline = started + allowed - session.reserve(allowed, EARLY)
    clock = time.strftime("Round started %Y-%m-%d %H:%M:%S UTC; answer within "
                          + session.within(max(allowed - 120, allowed / 2)) + ".\n", time.gmtime())
    total, counted, sessions, complete, answer, code, said, model = session.no_tokens(), [], [], True, None, 1, None, None
    reminder = ""
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="controller", role=session.request(result_path).get("role"),
                         workspace=str(workspace), tools=own["tools"], limit=allowed, result_path=str(result_path),
                         processes=session.apart(settings, found))
        for attempt in (1, 2):
            text = opening + HAND_IN + clock + session.OFFLINE + prompt + reminder
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else "events-retry1.jsonl")
            code, stopped = session.run(command, workspace, text, log, max(SHORTEST, deadline - time.monotonic()), grace=GRACE,
                                        env=environment)
            found = session.read(log)
            ended = session.finished(code, found["result"])
            model, said = found["model"] or model, found["said"]
            session.add(total, found["counts"])
            counted.append(found["counts"])
            complete = complete and found["from_result"]
            answer = answer_of(found["result"].get("result"), schema) if ended else None
            sessions.append({"attempt": attempt, "exit_code": code, "finished": ended, "timed_out": stopped,
                             "answer": answer is not None, "turns": (found["result"] or {}).get("num_turns"),
                             "cost_usd": (found["result"] or {}).get("total_cost_usd"), "model": found["model"],
                             **({"estimated_thinking_tokens": found["thought"]} if found["thought"] else {})})
            # Once more only for a session that finished with a message that is no answer, and only with time for it.
            if answer is not None or not ended or deadline - time.monotonic() < AGAIN:
                break
            keys = ", ".join('"' + key + '"' for key in _required(schema))
            reminder = ("\nYour previous final message was not one JSON object" + (" with " + keys if keys else "")
                        + ". Answer again with exactly that object and nothing else.\n")
        if answer is not None:
            # Plain ASCII: an answer may hold half a character, which no file takes as UTF-8; the harness refuses it.
            session.write(result_path, json.dumps(answer))
            session.write(directory / "answer.json", json.dumps(answer, indent=1))
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        elif not complete:  # a stopped session brought no answer: the error event below makes these counts partial
            for counts in counted:
                if any(counts.values()):
                    session.say_counted(counts)
        if answer is None:
            session.failed("Claude session did not return a usable answer", said)
        status = 0 if answer is not None else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
