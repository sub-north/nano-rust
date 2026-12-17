# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh, metered task agents with private evidence and owned-process cleanup.

The runner is an owner-authorized argv, never a command supplied by a task or
repository. A dedicated Linux subreaper owns each invocation, so background
children can be released after successful runs as well as cancellation. This
is process lifecycle management, not a security sandbox or usage attestation.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
import uuid

from . import codex_boundary, prompts
from .execution_backends import (
    descendant_identities, process_identity, process_matches,
    save_record, terminate_owned_processes,
)
from .records import digest as _digest, loads_strict, read_json
from .runners import require_safe_start
from .verification import is_argv


MAX_OUTPUT_BYTES = 8 * 1024 * 1024
_ROLES = {"examiner", "solver", "judge", "test_designer", "test_reviewer", "controller", "review_chat"}
_ENVIRONMENT = set("PATH HOME CODEX_HOME USERPROFILE SystemRoot WINDIR COMSPEC PATHEXT TEMP TMP TMPDIR LANG LC_ALL LC_CTYPE SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES SLURM_JOB_ID SLURM_STEP_ID SLURM_CPUS_PER_TASK OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS".split())


NO_ANSWER = "No answer was written"  # how an invalid_result's error begins when the run left no result to read


def as_sent(prompt, beside=False):
    """A role's prompt as its runner receives it: the isolation notice follows the payload line.
    ``beside``: the call is one of a job of a local pair (codex_boundary.local_pair, asked of the
    call's record by run_agent), whose two jobs run on one machine. Its session is told in one
    more line, the last, to leave processes it did not start alone: where the machine gives a
    session no process space of its own that line is all that keeps it from them, and where it
    does the line costs nothing. Behind the isolation notice, so the payload stays where every
    reader of a prompt looks for it."""
    return prompt + "\n" + prompts.text("shared.isolation") + "\n" + (
        prompts.text("shared.other_processes") + "\n" if beside else "")


def _positive(value, name, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(name + " must be a finite positive number within its limit")
    return value


def owner_defaults():
    """The model and the reasoning level the owner's Codex configuration sets
    ($CODEX_HOME/config.toml, else ~/.codex/config.toml): ``model`` and ``reasoning_effort``
    (the file's ``model_reasoning_effort``), each only when it is set to a usable value; what the
    profile the file selects (``profile``) sets comes first. {} when the file cannot be read, and
    {} in a process that no owner started through one of nanolize's commands
    (owner_process.allowed): code that uses nanolize as a library, a test among it, reads nothing
    of the account and builds the same command on every machine.

    The built-in runner starts Codex with --ignore-user-config, so that no instruction, server
    or hook of the owner's configuration reaches a session of a job. That also dropped the two
    settings an owner expects every Codex session of theirs to have: with no model named, the
    author ran on the owner's configured model and the test designers, reviewers
    and the controller on Codex's stock one, at its stock reasoning level. These two are
    therefore read here and passed on the command line (with_owner_defaults). The settings
    a task-effort study freezes take them from here too (effort_schema.study_settings): this is the
    one place that reads a model or a reasoning level from that file."""
    import tomllib
    from . import owner_process
    if not owner_process.allowed():
        return {}
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        with (home / "config.toml").open("rb") as stream:
            owner = tomllib.load(stream)
    except (OSError, ValueError):
        return {}
    profiles = owner.get("profiles") if isinstance(owner.get("profiles"), dict) else {}
    profile = profiles.get(owner.get("profile")) if isinstance(owner.get("profile"), str) else None
    found = {}
    for name, key in (("model", "model"), ("reasoning_effort", "model_reasoning_effort")):
        for source in (profile, owner):
            value = source.get(key) if isinstance(source, dict) else None
            if isinstance(value, str) and value and len(value) <= 200 and "\x00" not in value:
                found.setdefault(name, value)
    return found


def with_owner_defaults(config=None):
    """``config`` for the built-in runner (default_runner), with the model and the reasoning level
    it does not name taken from the owner's Codex configuration (owner_defaults). What ``config``
    names stays: a model the job's own runner pins, a level the owner gave."""
    config = dict(config or {})
    for name, value in owner_defaults().items():
        if not config.get(name):
            config[name] = value
    return config


def default_runner(config=None):
    """Construct a fresh stateless CLI invocation, without loading user defaults: ``config`` says
    which model and reasoning level it names (with_owner_defaults gives the owner's own)."""
    config = config or {}
    result = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config",
              "--disable", "multi_agent", "--disable", "memories", "--skip-git-repo-check",
              "--sandbox", "workspace-write", "-c", 'approval_policy="never"',
              "--cd", "{worktree}", "--output-schema", "{schema_path}",
              "--output-last-message", "{result_path}"]
    if config.get("model"):
        result.extend(["--model", config["model"]])
    if config.get("reasoning_effort"):
        result.extend(["-c", "model_reasoning_effort=" + json.dumps(config["reasoning_effort"])])
    return result + ["-"]


def normalize_runner_config(config=None):
    """Normalize runner options while permitting engine-owned options in config."""
    config = dict(config or {})
    result = {
        "model": config.get("model"),
        "reasoning_effort": config.get("reasoning_effort"),
        "run_timeout": float(_positive(config.get("run_timeout", 900), "run_timeout", 604800)),
        "max_output_bytes": config.get("max_output_bytes", MAX_OUTPUT_BYTES),
        "synthetic": config.get("synthetic", False),
    }
    for name in ("model", "reasoning_effort"):
        value = result[name]
        if value is not None and (not isinstance(value, str) or not value or len(value) > 200 or "\x00" in value):
            raise ValueError("Invalid runner " + name)
    if type(result["max_output_bytes"]) is not int or not 1024 <= result["max_output_bytes"] <= 64 * 1024 * 1024:
        raise ValueError("max_output_bytes must be an integer from 1024 to 67108864")
    if type(result["synthetic"]) is not bool:
        raise ValueError("synthetic must be a boolean")
    argv = config.get("runner_argv")
    if argv is None:
        # The built-in runner keeps the owner's configured model and reasoning level where the caller
        # names none. Frozen task-effort settings (effort_schema took them through owner_defaults
        # when they were frozen) are used as they are: both arms of a measurement run under one setting.
        if "settings_sha256" not in config:
            inherited = with_owner_defaults(result)
            result.update(model=inherited.get("model"), reasoning_effort=inherited.get("reasoning_effort"))
        argv = default_runner(result)
    if not is_argv(argv):
        raise ValueError("runner_argv must be one fixed nonempty argv list")
    require_safe_start(argv)  # an adapter of nanolize's own must not import from the workspace it starts in
    if any(item in {"resume", "fork", "--resume", "--last"} for item in argv):
        raise ValueError("Task evaluation requires fresh sessions; resume and fork are forbidden")
    if Path(argv[0]).name in {"sh", "bash", "dash", "zsh", "fish", "cmd", "cmd.exe", "powershell", "pwsh"}:
        raise ValueError("Task agent runner must be an executable argv, not a shell command")
    result["runner_argv"] = list(argv)
    return result


def _token(value):
    return type(value) is int and 0 <= value <= 10 ** 15


def _usage_numbers(value):
    if not isinstance(value, dict):
        return None
    incoming, outgoing = value.get("input_tokens"), value.get("output_tokens")
    cached = value.get("cached_input_tokens", value.get("cached_tokens", 0))
    reasoning = value.get("reasoning_output_tokens", value.get("reasoning_tokens", 0))
    if isinstance(value.get("input_tokens_details"), dict):
        cached = value["input_tokens_details"].get("cached_tokens", cached)
    if isinstance(value.get("output_tokens_details"), dict):
        reasoning = value["output_tokens_details"].get("reasoning_tokens", reasoning)
    if not all(_token(number) for number in (incoming, outgoing, cached, reasoning)) or cached > incoming or reasoning > outgoing:
        return None
    return {"input_tokens": incoming, "output_tokens": outgoing,
            "cached_input_tokens": cached, "reasoning_output_tokens": reasoning,
            "total_tokens": incoming + outgoing}


def usage_from_events(text, *, process_succeeded=True, synthetic=False):
    """Read observed transport events, never token claims in an agent's answer.

    A custom adapter may emit exactly one nanolize.usage aggregate with
    scope=all_calls and complete=true. Mixing that aggregate with per-turn
    events is rejected rather than double counted. Nested agents without an
    aggregate make usage partial even if the parent's turn is complete.
    """
    totals = {key: 0 for key in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_output_tokens", "total_tokens")}
    records, aggregates, malformed, nested, turn_failed = [], [], False, False, False
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            malformed = True
            continue
        if not isinstance(event, dict):
            malformed = True
            continue
        kind = event.get("type") if isinstance(event.get("type"), str) else None  # the runner's line: of any JSON type
        item = event.get("item", {})
        if kind in {"agent_message", "multi_agent_call", "subagent.started"} or (
            isinstance(item, dict) and (item.get("type") in ("collab_tool_call", "collaboration_tool_call")
                                       or item.get("tool") == "spawn_agent" or item.get("name") == "spawn_agent")
        ):
            nested = True
        if kind in {"turn.failed", "turn.cancelled", "error"}:
            turn_failed = True
        if kind == "turn.completed":
            parsed = _usage_numbers(event.get("usage"))
            if parsed is None:
                malformed = True
            else:
                records.append(parsed)
        elif kind == "nanolize.usage":
            parsed = _usage_numbers(event.get("usage"))
            if event.get("schema_version") != 1 or event.get("scope") != "all_calls" or event.get("complete") is not True or parsed is None:
                malformed = True
            else:
                aggregates.append(parsed)
    reason = None
    if aggregates and records or len(aggregates) > 1:
        reason = "ambiguous_aggregate_and_turn_usage"
        malformed = True
        records = []
        aggregates = []
    observed = aggregates or records
    for record in observed:
        for key in totals:
            totals[key] += record[key]
    complete = bool(observed) and process_succeeded and not malformed and not turn_failed and (not nested or bool(aggregates))
    if not complete:
        reason = reason or ("missing_usage" if not observed else "unaccounted_subagents" if nested and not aggregates
                            else "incomplete_run" if not process_succeeded or turn_failed else "malformed_usage_stream")
    return {"status": "complete" if complete else "partial" if observed else "unavailable",
            **(totals if observed else {key: None for key in totals}),
            "source": "adapter_all_calls" if aggregates else "codex_turn_events" if records else None,
            "observed_turns": len(records), "reason": reason, "synthetic": bool(synthetic)}


def command_evidence_from_events(text):
    """Count actual completed tool-command events, not command claims in prose."""
    commands = {}
    for index, line in enumerate(text.splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        item = event.get("item", {})
        if event.get("type") == "item.completed" and isinstance(item, dict) and item.get("type") == "command_execution":
            code = item.get("exit_code")
            if type(code) is int:
                commands[str(item.get("id", "line-" + str(index)))] = {"exit_code": code, "command": item.get("command")}
        elif event.get("type") == "nanolize.command" and event.get("schema_version") == 1:
            if (isinstance(event.get("command_id"), str) and event["command_id"] and type(event.get("exit_code")) is int
                    and isinstance(event.get("command"), str) and event["command"]):
                commands[event["command_id"]] = {"exit_code": event["exit_code"], "command": event["command"]}
    bounded = []
    for identity, item in commands.items():
        command = item["command"]
        if not isinstance(command, str) or not command:
            continue
        record = {"id": identity, **item}
        if len(command) > 4096:
            # Long auxiliary commands keep their identity and exit status. An
            # omitted command body cannot prove a frozen check was executed.
            record.update(command=None, command_body_omitted=True,
                          command_characters=len(command),
                          command_sha256=hashlib.sha256(command.encode("utf-8", errors="surrogatepass")).hexdigest())
        bounded.append(record)
        if len(bounded) == 200:
            break
    return {"command_count": len(commands),
            "successful_commands": sum(item["exit_code"] == 0 for item in commands.values()),
            "failed_commands": sum(item["exit_code"] != 0 for item in commands.values()),
            "commands": bounded, "commands_complete": len(bounded) == len(commands)}


def _validate(value, schema, root=None, depth=0):
    """Validate the deliberately small closed-schema vocabulary used by agents."""
    if depth > 64 or not isinstance(schema, dict):
        raise ValueError("Invalid or excessively nested result schema")
    root = schema if root is None else root
    allowed = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
               "minLength", "maxLength", "minimum", "maximum", "enum", "const", "anyOf", "$ref", "$defs",
               "definitions", "$schema", "title", "description", "default", "examples", "pattern", "uniqueItems"}
    if set(schema) - allowed:
        raise ValueError("Unsupported result schema vocabulary")
    if "$ref" in schema:
        target = root
        if not isinstance(schema["$ref"], str) or not schema["$ref"].startswith("#/"):
            raise ValueError("Only local schema references are supported")
        try:
            for segment in schema["$ref"][2:].split("/"):
                target = target[segment.replace("~1", "/").replace("~0", "~")]
        except (KeyError, TypeError):
            raise ValueError("Unresolved result schema reference") from None
        _validate(value, target, root, depth + 1)
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                _validate(value, option, root, depth + 1)
                break
            except ValueError:
                continue
        else:
            raise ValueError("Result does not match any permitted schema")
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    matches = {"null": value is None, "boolean": type(value) is bool, "integer": type(value) is int,
               # An integer is finite by definition (math.isfinite overflows on a very large one).
               "number": type(value) is int or (type(value) is float and math.isfinite(value)),
               "string": isinstance(value, str),
               "array": isinstance(value, list), "object": isinstance(value, dict)}
    if types and not any(matches.get(kind, False) for kind in types):
        raise ValueError("Result has an unexpected JSON type")
    if "enum" in schema and value not in schema["enum"] or "const" in schema and value != schema["const"]:
        raise ValueError("Result is outside the permitted values")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if set(schema.get("required", [])) - set(value):
            raise ValueError("Result is missing required fields")
        for name, item in value.items():
            if name in properties:
                _validate(item, properties[name], root, depth + 1)
            elif schema.get("additionalProperties") is False:
                raise ValueError("Result contains unknown fields")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate(item, schema["additionalProperties"], root, depth + 1)
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            raise ValueError("Result array length is outside the permitted range" + _range(
                len(value), "items", schema.get("minItems"), schema.get("maxItems")))
        if schema.get("uniqueItems") and len({_digest(item) for item in value}) != len(value):
            raise ValueError("Result array contains duplicate items")
        for item in value:
            _validate(item, schema.get("items", {}), root, depth + 1)
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", math.inf):
            raise ValueError("Result string length is outside the permitted range" + _range(
                len(value), "characters", schema.get("minLength"), schema.get("maxLength")))
        if "pattern" in schema and not _matches(schema["pattern"], value):
            raise ValueError("Result string does not match its pattern")
    elif type(value) in {int, float}:
        if (type(value) is float and not math.isfinite(value)) or value < schema.get("minimum", -math.inf) \
                or value > schema.get("maximum", math.inf):
            raise ValueError("Result number is outside the permitted range")


def _or_null(schema):
    """``schema``, or null in its place."""
    kinds = schema.get("type")
    if "enum" not in schema and "const" not in schema and isinstance(kinds, (str, list)) and kinds:
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        return {**schema, "type": kinds if "null" in kinds else kinds + ["null"]}
    return {"anyOf": [schema, {"type": "null"}]}


def given(schema):
    """``schema`` as a runner is handed it (schema.json): every property of an object is required,
    and one that ``schema`` leaves optional may be null there.

    A runner may hand the file to an API that enforces it, and such an API takes no other form:
    ``codex exec --output-schema`` refuses a schema whose ``required`` does not name every key of
    ``properties`` (HTTP 400, invalid_json_schema), before the session starts. What an answer means
    stays the same: a null where ``schema`` has an optional property is that property left out
    (answered). Followed are ``properties`` and ``items``, as answered follows them.

    A property whose schema is empty takes any value where an answer is read: a field that is only
    counted must not be able to make an answer invalid. Such an API cannot be handed that: it asks
    for a type, and refuses a type list that names ``array`` or ``object`` without what they hold
    (a verdict's ground, declared with every type, cost a job with Codex reviewers every review:
    HTTP 400, "array schema must define items", before any session started). So an empty schema
    is handed as a string, which is what a session is asked for there; what an answer may hold
    beside it is the business of whoever reads the answer, not of the file a runner is handed."""
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    if isinstance(result.get("items"), dict):
        result["items"] = given(result["items"])
    properties = result.get("properties")
    if isinstance(properties, dict):
        named = [name for name in result.get("required", []) if isinstance(name, str)]
        optional = [name for name in properties if name not in named]
        handed = {name: {"type": "string"} if item == {} else given(item) for name, item in properties.items()}
        result["properties"] = {name: _or_null(item) if name in optional and isinstance(item, dict) else item
                                for name, item in handed.items()}
        if optional:
            result["required"] = named + optional
    return result


def answered(value, schema):
    """An answer as ``schema`` reads it: a null where ``schema`` has an optional property that
    takes no null is that property left out. The other side of given."""
    if not isinstance(schema, dict):
        return value
    properties = schema.get("properties")
    if isinstance(value, dict) and isinstance(properties, dict):
        required, result = set(schema.get("required", [])), {}
        for name, item in value.items():
            part = properties.get(name)
            if item is None and isinstance(part, dict) and name not in required:
                kinds = part.get("type", [])
                if "null" not in ([kinds] if isinstance(kinds, str) else kinds):
                    continue
            result[name] = answered(item, part) if name in properties else item
        return result
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [answered(item, schema["items"]) for item in value]
    return value


def _matches(pattern, value):
    """Whether ``value`` satisfies a schema's ``pattern`` as JSON Schema reads one: found anywhere in
    the value, with ``$`` the end of the value. Python's ``$`` also stands before a final line
    break, so a pattern anchored at both ends (_whole) is matched against the whole value: under a
    search, "^[a-z-]+$" took "fix-1" with a line break after it. Any other pattern is searched
    for, as it always was."""
    return (re.fullmatch(pattern, value) if _whole(pattern) else re.search(pattern, value)) is not None


def _whole(pattern):
    """Whether a pattern is ``^...$`` as one whole: it begins with ``^``, ends with an unescaped
    ``$`` and no ``|`` outside a group or a character class splits it into alternatives that are
    anchored at one end each (``^a|b$``)."""
    if not (pattern.startswith("^") and pattern.endswith("$")):
        return False
    if (len(pattern) - 1 - len(pattern[:-1].rstrip("\\"))) % 2:
        return False  # the last character is an escaped, literal dollar sign
    body, index, depth, listed = pattern[1:-1], 0, 0, False
    while index < len(body):
        character = body[index]
        if character == "\\":
            index += 1  # whatever follows is escaped
        elif listed:
            listed = character != "]"
        elif character == "[":
            listed = True
            index += body[index + 1:index + 2] == "^"
            index += body[index + 1:index + 2] == "]"  # a bracket that opens the class is a member of it
        elif character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "|" and depth == 0:
            return False
        index += 1
    return True


def _range(found, unit, low, high):
    """What a length broke, in numbers: the one who wrote the value can shorten it without guessing."""
    bound = ("at least %d" % low if high is None else "at most %d" % high if not low else "%d to %d" % (low, high))
    return " (%d %s; %s)" % (found, unit, bound)


def _private_text(path, text):
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)


def _environment():
    environment = {name: value for name, value in os.environ.items() if name in _ENVIRONMENT}
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def _read_json(path, maximum=MAX_OUTPUT_BYTES):
    """One of this invocation's own bounded records."""
    return read_json(path, limit=maximum)


def _session_id(text):
    found = set()
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "thread.started" and isinstance(event.get("thread_id"), str):
            found.add(event["thread_id"])
    return next(iter(found)) if len(found) == 1 else None


# The coordinator records the supervisor right after starting it; the supervisor
# records itself before starting the agent and then every tracked descendant.
_LEASES = ("supervisor-process.json", "processes.json")
_EVIDENCE = {"request": "request.json", "events": "stdout.ndjson", "stderr": "stderr.log",
             "result": "result.json", "resources": "processes.json"}


def _read_events(directory, limit):
    """The supervisor's bounded transport stream, or None when it never opened one."""
    path = Path(directory) / "stdout.ndjson"
    if not path.is_file() or path.is_symlink():
        return None
    with path.open("rb") as stream:
        return stream.read(limit).decode("utf-8", "replace")


def _receipt(text, **fields):
    """An invocation receipt: the given fields plus what the event stream shows."""
    return {"schema_version": 1, **fields, "session_id": _session_id(text),
            "command_evidence": command_evidence_from_events(text), "evidence": dict(_EVIDENCE)}


def _leased_alive(directory):
    """True unless every process leased by this invocation has exited.

    Identities include Linux start ticks and uid, so a reused PID never counts.
    An unreadable lease cannot prove release and therefore counts as alive.
    """
    for name in _LEASES:
        path = Path(directory) / name
        if not path.exists() and not path.is_symlink():
            continue
        try:
            lease = _read_json(path)
        except (OSError, ValueError):
            return True
        if not isinstance(lease.get("processes", []), list):
            return True
        if any(isinstance(item, dict) and process_matches(item)
               for item in [lease.get("supervisor"), *lease.get("processes", [])]):
            return True
    return False


def recover_receipt(run_dir):
    """Return an invocation's receipt, or None while a leased process may still run.

    A coordinator stopped by SIGKILL, OOM or a reboot never saves run.json. Once
    no leased process is alive, an explicit interrupted receipt is rebuilt from
    the supervisor's own records so observed usage stays metered. A saved receipt
    is returned unchanged, because metering is bound to its exact bytes.
    """
    directory = Path(run_dir)
    saved = directory / "run.json"
    receipt = _read_json(saved) if saved.exists() or saved.is_symlink() else None
    if receipt is not None and receipt.get("cleanup", {}).get("state") == "released":
        return receipt
    if _leased_alive(directory):
        return None
    if receipt is not None:
        return receipt

    def optional(name):
        try:
            return _read_json(directory / name)
        except (OSError, ValueError):
            return {}

    request, supervisor = optional("request.json"), optional("supervisor.json")
    synthetic = request.get("synthetic") is True
    limit = request["max_output_bytes"] if type(request.get("max_output_bytes")) is int else MAX_OUTPUT_BYTES
    text = _read_events(directory, limit)
    if text is not None:
        usage = usage_from_events(text, process_succeeded=supervisor.get("status") == "completed", synthetic=synthetic)
    else:
        # The supervisor opens this stream before it starts the agent: no agent
        # process ever ran, so no model usage can be missing from this receipt.
        text = ""
        usage = {"status": "complete", "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                 "reasoning_output_tokens": 0, "total_tokens": 0, "source": "agent_not_started",
                 "observed_turns": 0, "reason": None, "synthetic": synthetic}
    duration = supervisor.get("duration_seconds")
    receipt = _receipt(text, invocation_id=request.get("invocation_id"), role=request.get("role"),
                       status="interrupted", result=None, usage=usage,
                       duration_seconds=duration if type(duration) in (int, float) else None,
                       exit_code=supervisor.get("exit_code"),
                       cleanup={"state": "released", "reason": "no_leased_process_alive", "remaining": 0},
                       settings=request.get("settings"), synthetic=synthetic, error="coordinator_interrupted",
                       recovered=True)
    save_record(saved, receipt)
    return receipt


def _built_in(argv, config):
    """Whether ``argv`` is nanolize's own Codex command (default_runner) for the model and the
    reasoning level ``config`` names, in either of its sandbox modes. A job's controller and the
    review page's chat run it read-only, and the chat starts it by the path of the review's own
    codex executable; compared with the workspace-write form alone, neither was ever recognised."""
    argv, own = list(argv), default_runner(config)
    for index, item in enumerate(argv[:-1]):
        if item == "--sandbox" and argv[index + 1] == "read-only":
            argv[index + 1] = "workspace-write"
    return argv[1:] == own[1:] and (argv[0] == own[0] or Path(argv[0]).name == Path(own[0]).name == "codex")


def built_in_settings(argv):
    """The model and the reasoning level that ``argv`` names when it is nanolize's own Codex command
    for them (_built_in): ``{"model", "reasoning_effort"}``, each None where the command names
    none. None for any other command, an owner's adapter among them, into which nothing is read.

    For a caller that built the command and kept its argv alone (the review page's chat): given
    to run_agent beside the argv, the two are on the call's record as the command line has them."""
    argv, named = list(argv), {"model": None, "reasoning_effort": None}
    for flag, value in zip(argv, argv[1:]):
        if flag == "--model":
            named["model"] = value
        elif flag == "-c" and value.startswith("model_reasoning_effort="):
            try:
                named["reasoning_effort"] = json.loads(value.split("=", 1)[1])
            except ValueError:
                return None
    if not all(value is None or isinstance(value, str) for value in named.values()):
        return None
    return named if _built_in(argv, named) else None


def _settings(config):
    """What a call's record says of how its agent was started (``settings`` in request.json and
    in the receipt), from the normalized runner configuration: the digest of the command, the
    model and the reasoning level the configuration names, and whether that is nanolize's own
    Codex command, which pins the model on its command line and switches nested agents off, or
    an owner's adapter, whose contract those are. ``sandbox`` is the mode of a Codex command
    that nanolize confines (workspace-write or read-only), None for any other command. An audit
    record: nothing in nanolize decides anything from it."""
    built_in = _built_in(config["runner_argv"], config)
    return {"runner_sha256": _digest(config["runner_argv"]), "model": config["model"],
            "reasoning_effort": config["reasoning_effort"], "model_pinned": bool(config["model"]),
            "stateless": True, "nested_agents": False,
            "transport": "codex_exec" if built_in else "owner_adapter",
            "nested_agent_enforcement": "cli_feature_disabled" if built_in else "owner_adapter_contract",
            "model_pin_source": "explicit_cli_argument" if built_in and config["model"]
            else "owner_adapter_contract" if config["model"] else "unresolved",
            "sandbox": codex_boundary.mode(config["runner_argv"])}


def session_settings(config=None):
    """How a session of the runner configuration ``config`` is started, as its call's record names
    it (_settings: the digest of the command, the model and reasoning level, the transport and the
    sandbox mode), with what else of the configuration shapes an answer: the limit on what a
    session may write and whether the runner is a synthetic one. What a caller compares the runners
    of two sessions by (design_sessions). The time limit is not among them: it bounds a session
    and is no part of what the session reads."""
    config = normalize_runner_config(config)
    return {**_settings(config), "max_output_bytes": config["max_output_bytes"], "synthetic": config["synthetic"]}


def run_agent(role, workspace, prompt, schema, run_dir, *, config=None, guard=None, private=None, beside=None):
    """Run exactly one fresh agent (task, or test-design) and preserve its receipt.

    guard() may raise cancellation/budget errors. Such exceptions propagate only
    after resource cleanup and saving run.json. Run/model failures are returned
    as observations, never interpreted as task success.

    What runs is the runner's command as nanolize starts a session (codex_boundary.launch): a
    ``codex exec`` in a sandbox mode reads nothing the harness names as private and no saved
    session of an agent. ``private`` names those paths for a call outside a job (the review
    page's chat, a trial); a call whose record lies in a job's directory takes the job's
    (codex_boundary.of_run). A runner of nanolize's own is told them in its environment
    (codex_boundary.environment), and a Codex session that may write gets a temporary directory
    of its own in the call's record, which goes when the call ends.
    """
    config = normalize_runner_config(config)
    if role not in _ROLES:
        raise ValueError("Unknown task agent role")
    workspace = Path(workspace).expanduser().resolve(strict=True)
    if not workspace.is_dir() or not isinstance(prompt, str) or len(prompt.encode()) > 4 * 1024 * 1024:
        raise ValueError("Invalid task workspace or prompt")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Agent result schema must describe an object")
    directory = Path(run_dir).expanduser().resolve()
    if directory == workspace or directory.is_relative_to(workspace):
        raise ValueError("Private agent records must be outside the evaluation workspace")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Agent run directory must be fresh and empty")
    os.chmod(directory, 0o700)
    invocation = uuid.uuid4().hex
    settings = _settings(config)
    replacements = {"worktree": str(workspace), "result_path": str(directory / "result.json"),
                    "schema_path": str(directory / "schema.json")}
    argv = list(config["runner_argv"])
    for key, value in replacements.items():
        argv = [item.replace("{" + key + "}", value) for item in argv]
    private, readable = (list(private), []) if private is not None else codex_boundary.of_run(directory, role)
    passed, temporary = codex_boundary.environment(private, argv), None
    if codex_boundary.mode(argv) == "workspace-write":
        # Codex lets a session write its TMPDIR, and that counts before a denied directory above it.
        temporary = directory / "tmp"
        temporary.mkdir(mode=0o700)
        passed["TMPDIR"] = str(temporary)
    # A call of a job of a local pair: how the pair keeps its sessions' processes apart, or None. A call
    # whose record lies outside its job's directory (a job's trial of its runners) is told by its caller.
    beside = beside or codex_boundary.local_pair(directory)
    argv = codex_boundary.launch(argv, workspace, [*private, *codex_boundary.withheld()],
                                 temporary=temporary, readable=readable, apart=beside == "isolated")
    request = {"schema_version": 1, "invocation_id": invocation, "role": role, "workspace": str(workspace),
               "argv": argv, "run_timeout": config["run_timeout"], "max_output_bytes": config["max_output_bytes"],
               "settings": settings, "synthetic": config["synthetic"],
               # In a job of a local pair: whether this session was started in a process space of its own (a
               # Codex session by the wrapper; any other runner makes one itself or none), so that the call's
               # record says what the pair's record only promises.
               **({"process_space": "own" if codex_boundary.unwrapped(argv) is not argv else "as the runner makes it"}
                  if beside is not None else {}),
               **({"environment": passed} if passed else {})}
    save_record(directory / "schema.json", given(schema))  # a form an API that enforces it takes; read back by answered
    _private_text(directory / "prompt.txt", as_sent(prompt, beside=beside is not None))
    save_record(directory / "request.json", request)
    started = time.monotonic()
    process = None
    identity = None
    caught = None
    supervisor = {}
    try:
        if guard:
            guard()
        with (directory / "supervisor.log").open("wb") as log:
            os.chmod(directory / "supervisor.log", 0o600)
            process = subprocess.Popen([sys.executable, "-m", "nanolize.effort_runner", "--worker", str(directory / "request.json")],
                cwd=str(directory), env=_environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, close_fds=True)
            identity = process_identity(process.pid)
            if identity:
                # Survives a coordinator kill, so a later resume can prove release.
                save_record(directory / "supervisor-process.json", {"invocation_id": invocation, "supervisor": identity})
            while process.poll() is None:
                if guard:
                    guard()
                if time.monotonic() - started > config["run_timeout"] + 15:
                    raise TimeoutError("Task agent supervisor exceeded its cleanup deadline")
                time.sleep(.05)
    except BaseException as error:
        caught = error
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if identity:
                    terminate_owned_processes(identity)
                process.kill()
                process.wait(timeout=3)
        try:
            supervisor = _read_json(directory / "supervisor.json")
        except (OSError, ValueError):
            supervisor = {"status": "failed", "exit_code": process.returncode if process else None,
                          "cleanup": {"state": "cleanup_pending" if process else "released", "reason": "missing_supervisor_receipt"}}
        # Recover tracked children if the supervisor was interrupted before its
        # own finally block. Process identity checks protect against PID reuse.
        try:
            lease = _read_json(directory / "processes.json")
        except (OSError, ValueError):
            lease = {}
        if lease.get("invocation_id") == invocation:
            live = [item for item in lease.get("processes", []) if process_matches(item)]
            for child in live:
                terminate_owned_processes(child)
            pending = [item for item in live if process_matches(item)]
            if pending:
                supervisor["cleanup"] = {"state": "cleanup_pending", "remaining": len(pending)}
        if (supervisor.get("cleanup", {}).get("reason") == "missing_supervisor_receipt"
                and supervisor["cleanup"].get("state") != "released"
                and (process is None or process.poll() is not None) and not _leased_alive(directory)):
            # The supervisor died before its own receipt, but none of the processes
            # it leased survived: cleanup is complete rather than pending forever.
            supervisor["cleanup"] = {"state": "released", "reason": "missing_supervisor_receipt", "remaining": 0}
        text = _read_events(directory, config["max_output_bytes"]) or ""
        status = "cancelled" if caught else supervisor.get("status", "failed")
        result, error_reason = None, None
        if status == "completed":
            try:
                # The agent wrote this result: parse it strictly, then check its schema.
                path = directory / "result.json"
                if path.is_symlink() or path.stat().st_size > config["max_output_bytes"]:
                    raise ValueError("Unsafe or oversized agent result")
                result = loads_strict(path.read_bytes())
                if not isinstance(result, dict):
                    raise ValueError("Agent result must be an object")
                result = answered(result, schema)  # a null for an optional property is the property left out
                _validate(result, schema)
                # Half a character (a lone surrogate, as a length limit cuts one) cannot be saved as UTF-8.
                json.dumps(result, ensure_ascii=False).encode()
            except OSError as error:
                # The error's own text names the result file, a path of the caller's private state, and a
                # caller may pass the reason on (a controller's correction): the kind of error says enough.
                status, result, error_reason = "invalid_result", None, NO_ANSWER + " (" + type(error).__name__ + ")"
            except (ValueError, TypeError) as error:
                status, result, error_reason = "invalid_result", None, str(error)
        usage = usage_from_events(text, process_succeeded=status in {"completed", "invalid_result"}, synthetic=config["synthetic"])
        cleanup = supervisor.get("cleanup", {"state": "cleanup_pending"})
        if cleanup.get("state") != "released" and status == "completed":
            status = "cleanup_pending"
        receipt = _receipt(text, invocation_id=invocation, role=role, status=status, result=result, usage=usage,
                           duration_seconds=round(time.monotonic() - started, 4),
                           exit_code=supervisor.get("exit_code"), cleanup=cleanup, settings=settings,
                           synthetic=config["synthetic"], error=error_reason)
        save_record(directory / "run.json", receipt)
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)  # the session wrote there: nothing in it is followed
    if caught:
        raise caught
    return receipt


class _Interrupted(BaseException):
    pass


def _worker(request_path):
    request_path = Path(request_path)
    request = _read_json(request_path)
    directory = request_path.parent
    # The dedicated process confines subreaper behavior to this invocation;
    # concurrent task threads in the coordinator never alter global signals.
    subreaper = False
    linux = sys.platform.startswith("linux")
    if linux:
        try:
            subreaper = ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
        except (AttributeError, OSError):
            pass
    own = process_identity(os.getpid())
    tracked = {}
    process = None
    status, code = "failed", None
    started = time.monotonic()

    def remember():
        if own:
            for child in descendant_identities(own):
                tracked[child["pid"]] = child
        save_record(directory / "processes.json", {"invocation_id": request["invocation_id"],
                    "supervisor": own, "processes": list(tracked.values())})

    def stop(*_):
        raise _Interrupted()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        # macOS: no child subreaper; run without adoption (detached grandchildren may outlive the run).
        if not own or (linux and not subreaper):
            raise RuntimeError("Owned task agents require process tracking and, on Linux, child adoption")
        # Lease this supervisor before any agent starts; a missing lease then
        # means nothing was started, which lets a resume prove release.
        remember()
        environment = _environment()
        environment.pop("PYTHONPATH", None)
        # What run_agent passes on to the agent alone: the private paths (to an adapter of nanolize's
        # own), a Codex session's own TMPDIR.
        environment.update(request.get("environment") or {})
        with (directory / "stdout.ndjson").open("wb") as output, (directory / "stderr.log").open("wb") as error, (directory / "prompt.txt").open("rb") as prompt:
            for path in (directory / "stdout.ndjson", directory / "stderr.log"):
                os.chmod(path, 0o600)
            process = subprocess.Popen(request["argv"], cwd=request["workspace"], env=environment,
                stdin=prompt, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, close_fds=True)
            # Drain both pipes together and stop at a strict aggregate byte
            # bound. The cap does not constrain task-generated output files.
            captured = 0
            with selectors.DefaultSelector() as selector:
                for pipe, sink in ((process.stdout, output), (process.stderr, error)):
                    os.set_blocking(pipe.fileno(), False)
                    selector.register(pipe, selectors.EVENT_READ, sink)
                while True:
                    remember()
                    ready = selector.select(timeout=.05)
                    limited = False
                    for key, _ in ready:
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            continue
                        remaining = request["max_output_bytes"] - captured
                        key.data.write(chunk[:remaining])
                        captured += min(len(chunk), remaining)
                        if len(chunk) > remaining:
                            limited = True
                            break
                    if limited:
                        status = "output_limit"
                        break
                    code = process.poll()
                    if code is not None and not ready:
                        status = "completed" if code == 0 else "failed"
                        break
                    if time.monotonic() - started >= request["run_timeout"]:
                        status = "timeout"
                        break
            for pipe in (process.stdout, process.stderr):
                pipe.close()
    except _Interrupted:
        status = "cancelled"
    except BaseException as error:
        _private_text(directory / "supervisor-error.txt", type(error).__name__ + ": " + str(error))
        status = "failed"
    finally:
        # Ignore repeated termination while the first cancellation is cleaning.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            remember()
        except OSError:
            pass  # Failure to persist a lease must never prevent termination.
        if own:
            terminate_owned_processes(own, include_root=False)
        for child in list(tracked.values()):
            if process_matches(child):
                terminate_owned_processes(child)
        if process:
            try:
                code = process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (process.stdout, process.stderr):
                if pipe:
                    pipe.close()
        # Reap adopted detached descendants after their resources are stopped.
        while True:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    break
            except ChildProcessError:
                break
        remaining = [child for child in tracked.values() if process_matches(child)]
        # macOS: released when no tracked process remains, since adoption is unavailable there.
        cleanup = {"state": "cleanup_pending" if remaining or (linux and not subreaper) else "released",
                   "processes_tracked": len(tracked), "remaining": len(remaining), "child_adoption": subreaper}
        save_record(directory / "supervisor.json", {"status": status, "exit_code": code,
                    "cleanup": cleanup, "duration_seconds": round(time.monotonic() - started, 4)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    _worker(parser.parse_args().worker)
