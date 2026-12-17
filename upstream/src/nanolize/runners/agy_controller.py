# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For Antigravity CLI (agy) only: the controller of a nanolize job as a fresh, isolated headless agy session.

    python -P -m nanolize.runners.agy_controller --settings FILE RESULT_PATH SCHEMA_PATH

The harness contract of a role runner (effort_runner.run_agent) is unchanged: the round's prompt
arrives on stdin, the working directory is the round's workspace, the answer is one JSON object
saved at RESULT_PATH (its JSON schema is at SCHEMA_PATH), and stdout carries one nanolize.usage
aggregate and, when the call brought no answer, an error event.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from . import _agy_session as session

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
    the JSON type the schema gives it."""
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
    return session.answering(argv, "python -P -m nanolize.runners.agy_controller",
                             "Run a nanolize controller round as headless Antigravity CLI (agy only).",
                             "controller", _call)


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
    sandbox_argv = session.sandbox(settings, workspace, found, writable=False, covered=[result_path.parent])
    environment = session.environment(settings, "controller", workspace, found)
    prompt = sys.stdin.read()
    session.end_with_session()
    started = time.monotonic()
    limits = [limit for limit in (own["timeout"], session.limit(session.request(result_path), None)) if limit is not None]
    allowed = min(limits) if limits else DEFAULT
    deadline = started + allowed - session.reserve(allowed, EARLY)
    clock = time.strftime("Round started %Y-%m-%d %H:%M:%S UTC; answer within "
                          + session.within(max(allowed - 120, allowed / 2)) + ".\n", time.gmtime())
    total, counted, sessions, complete, answer, code, said, model = session.no_tokens(), [], [], True, None, 1, None, None
    reminder, continuation = "", ""
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="controller", role=session.request(result_path).get("role"),
                         workspace=str(workspace), tools=own["tools"], limit=allowed, result_path=str(result_path),
                         processes=session.apart(settings, found))
        attempt, max_attempts, expired_retries, transient_retried = 0, 2, 0, False
        resume_conv, conv_cum, conv_turns = None, None, None
        while attempt < max_attempts:
            attempt += 1
            command = sandbox_argv + session.command(
                settings, own["tools"], found, workspace, conversation_id=resume_conv
            )
            if resume_conv:
                text = HAND_IN + clock + session.OFFLINE + continuation + reminder
            else:
                text = opening + HAND_IN + clock + session.OFFLINE + prompt + continuation + reminder
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else f"events-retry{attempt - 1}.jsonl")
            before_token = session.token_stamp()
            code, stopped = session.run(command, workspace, text, log, max(SHORTEST, deadline - time.monotonic()),
                                        grace=GRACE, env=environment)
            parsed = session.read(
                log,
                prior_counts=conv_cum if resume_conv else None,
                prior_turns=conv_turns if resume_conv else None,
            )
            cid = parsed["conversation_id"]
            if cid:
                conv_cum, conv_turns = parsed["cumulative_counts"], parsed["cumulative_turns"]
            ended = session.finished(code, parsed["result"])
            model, said = parsed["model"] or model, parsed["said"]
            session.add(total, parsed["counts"])
            counted.append(parsed["counts"])
            complete = complete and parsed["from_result"]
            answer = answer_of(parsed["result"].get("response"), schema) if ended else None
            sessions.append({
                "attempt": attempt, "exit_code": code, "finished": ended, "timed_out": stopped,
                "resumed": bool(resume_conv), "conversation_id": cid,
                "answer": answer is not None, "turns": parsed["turns"],
                "model": parsed["model"],
            })
            if answer is not None or stopped:
                break
            if not ended:
                if expired_retries < session.MAX_EXPIRED_RETRIES and deadline - time.monotonic() >= AGAIN and (
                        session.can_retry_auth(said, before_token)):
                    expired_retries += 1
                    max_attempts += 1
                    resume_conv = cid
                    continuation = (
                        "A previous attempt stopped because its OAuth access token expired mid-session; "
                        "continue directly and output your final JSON object.\n"
                        if session.token_expired(said) else ""
                    )
                    continue
                if not transient_retried and deadline - time.monotonic() >= AGAIN and session.can_retry_transient(said):
                    time.sleep(3)
                    transient_retried = True
                    max_attempts += 1
                    resume_conv = cid if not resume_conv else None
                    if not resume_conv:
                        conv_cum, conv_turns = None, None
                    continuation = "Prior attempt stopped early; continue and output your final JSON object.\n"
                    continue
                break
            if attempt >= max_attempts or deadline - time.monotonic() < AGAIN:
                break
            resume_conv = cid
            continuation = ""
            keys = ", ".join('"' + key + '"' for key in _required(schema))
            reminder = ("\nYour previous final message was not one JSON object" + (" with " + keys if keys else "")
                        + ". Answer again with exactly that object and nothing else.\n")
        if answer is not None:
            session.write(result_path, json.dumps(answer))
            session.write(directory / "answer.json", json.dumps(answer, indent=1))
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        elif not complete:
            for counts in counted:
                if any(counts.values()):
                    session.say_counted(counts)
        if answer is None:
            session.failed("Antigravity session did not return a usable answer", said)
        status = 0 if answer is not None else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
