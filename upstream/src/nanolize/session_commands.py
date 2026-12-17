# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the sessions of a local pair's two jobs did with operating-system processes, read once.

Both jobs of a local pair run on one machine (nanolize.pair), and where a session has no process
space of its own it can see and signal the other job's processes. Every session is told to leave
them alone, which is an instruction and no wall. So when the main job delivers, the shell commands
its sessions and its draft job's sessions ran are read once, and the result says how many of them
list or inspect processes, stop processes by name or pattern, or signal a process id, in which
session of which role (job_tools.deliver: ``result["pair"]["session_commands"]``). A report, never
a gate: nothing here fails a delivery, and a record that cannot be read is said, not raised.

Where the commands are, for the two kinds of agent:

- Every role nanolize starts through the effort runner (test designers, test reviewers, the
  controller's agent) leaves its event stream in the call's record inside the job
  (``stdout.ndjson``). A Codex session's own events name each command it ran
  (``command_execution``); the Claude Code role adapter says each shell command that came back
  (``nanolize.command``).
- A Codex author's event stream is the job's ``runner.log``, and the ``runner.log`` of each
  workspace where the job's authors write side by side (parallel mode).
- A Claude Code author or controller adapter prints no command. Its sessions' streams are in the
  adapter's own record of the call (``events.jsonl``, ``events-retry<N>.jsonl``, beside
  ``metadata.json``, which names the workspace and so the job): under the ``record_dir`` of the
  settings file the job's runner commands name (``--settings``), or in ``claude-session`` beside
  the harness's record. Without ``record_dir`` an author's record is gone when the call ends, and
  this says so (``not_read``).

Everything read here was written by agents and by the project's own commands: it is data, and
nothing in it is followed. No command text reaches the public result (a command names files and
tests): the result holds counts and rule names; the texts, cut and with what looks like a
credential taken out, stay in the main job's own directory (RECORD).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

RECORD = "pair-session-commands.json"  # in the main job's directory: the hits with their command texts
CLASSES = ("list", "signal_by_name", "signal_by_id")
MAX_STREAM = 64 * 1024 * 1024  # bytes read of one event stream; a longer one is read to there and said
MAX_LISTED = 50  # entries of one class in the result; the rest is counted (``omitted``)
MAX_SHOWN = 200  # characters kept of one command in RECORD
MAX_FILES = 5000  # event streams looked for under one directory

# Programs that show processes which need not be the session's own, by base name.
_LIST = {"ps", "top", "htop", "atop", "btop", "pgrep", "pidof", "pstree", "pidstat", "pmap", "pwdx", "lsof",
         "gpustat", "nvtop", "py-spy"}
# Programs that signal whatever matches a name or a pattern.
_BY_NAME = {"pkill", "killall", "killall5", "skill"}
# Words before a command's own program that start it and are none themselves.
_PREFIXES = {"sudo", "exec", "command", "builtin", "nohup", "setsid", "time", "env", "nice", "ionice", "stdbuf",
             "then", "do", "else", "elif", "if", "while", "until", "!", "{", "unbuffer", "chrt", "taskset", "xargs",
             "timeout", "watch"}
_LISTERS = r"(?:pgrep|pidof|ps|lsof|fuser|pstree)\b"
# Another process's entry under /proc (a number, a wildcard, a variable), and a listing of all of them.
_PROC = re.compile(r"/proc/(?:\d+|\*|\[0-9\]|\$(?!\$)[\{\w!])|\b(?:ls|find|dir)\b[^;|&\n]*\s/proc/?(?=\s|$|[;|&)])")
_SECRET = re.compile(r"sk-ant-[\w-]+|ghp_\w+|gho_\w+|xox[abp]-[\w-]+|Bearer\s+\S+|"
                     r"(?i:(?:api[_-]?key|token|secret|password|passwd)\w*\s*[=:]\s*)\S+")
_SIGNAL_OPTION = re.compile(r"^-(?:\d+|[A-Z]+[A-Z0-9+]*|s|n)$")
# A role as a call's request names it (test_designer, test_reviewer, controller): anything else beside a
# stream is text of a session's choosing (a file pair inside a workspace) and reaches no public result.
_ROLE = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
# A shell that is given its commands as one argument (``bash -lc '...'``, ``/usr/bin/sh -c pwd``, as a Codex
# session wraps every command): the argument is shell text of its own, quoted or one bare word.
_SHELL_C = re.compile(r"(?:^|[\s;|&(])(?:\S*/)?(?:ba|da|z|k)?sh\s+(?:-[A-Za-z]+\s+)*-[A-Za-z]*c\s+(['\"]?)")


def _shown(text):
    text = _SECRET.sub("<redacted>", " ".join(str(text).split()))
    return text if len(text) <= MAX_SHOWN else text[:MAX_SHOWN] + " ..."


def _simple(text):
    """The simple commands of a shell text, roughly: split at ``;``, ``&&``, ``||``, ``|``, line
    ends and the brackets of command substitutions and subshells, so that a command inside
    ``$(...)`` is one of its own. Each as (words, the text before it in its pipeline)."""
    for line in re.split(r"\n|;|&&|\|\||(?<![>&])&(?![>&])", text):
        before = ""
        for piece in line.split("|"):
            for part in re.split(r"\$\(|`|[(){}]", piece):
                words = part.split()
                if words:
                    yield words, before
            before += piece + "|"


def _given_to_shells(text, depth=0):
    """The shell texts that ``text`` hands to a shell as one quoted argument, and those inside them."""
    for found in _SHELL_C.finditer(text):
        quote, start = found.group(1), found.end()
        end = start
        while end < len(text) and (text[end] != quote or (quote == '"' and text[end - 1] == "\\")) and (
                quote or not text[end].isspace()):
            end += 1
        body = text[start:end]
        yield body
        if depth < 4:
            yield from _given_to_shells(body, depth + 1)


def _program(words):
    """(base name of the program a simple command runs, its arguments, whether it was reached
    through xargs): assignments and the words that only start a command are passed over."""
    through, index = False, 0
    while index < len(words):
        word = words[index]
        if re.fullmatch(r"[A-Za-z_]\w*=.*", word):
            index += 1
        elif os.path.basename(word) in _PREFIXES:
            if os.path.basename(word) == "command" and words[index + 1:index + 2] in (["-v"], ["-V"]):
                return None, [], through  # asks where a program is, and runs none
            through = through or os.path.basename(word) == "xargs"
            index += 1
            while index < len(words) and (words[index].startswith("-") or (
                    os.path.basename(word) == "timeout" and re.fullmatch(r"\d[\d.]*[smhd]?", words[index]))):
                index += 1
        else:
            return os.path.basename(word), words[index + 1:], through
    return None, [], through


def _kill(arguments, through, whole):
    """What a ``kill`` signals, by its operands (signal options taken out): by name where the ids
    come from a listing (a command substitution of one, a pipe into xargs) or the operand is
    every process; nothing to count where it is a job or the last background child of the same
    shell; a process id otherwise."""
    words = list(arguments)
    if words and words[0] in ("-l", "-L"):
        return None, None  # names the signals, and sends none
    if words and _SIGNAL_OPTION.match(words[0]):  # the signal: one option, which may take its name as the next word
        words = words[2:] if words[0] in ("-s", "-n") else words[1:]
    operands = [word for word in words if word != "--"]
    text = " ".join(arguments)
    # Its ids come from a listing: through xargs, or from a command substitution of a listing command (which
    # the split into simple commands took out of the operands, or left there as a variable).
    listed = re.search(r"(?:\$\(|`)\s*" + _LISTERS, whole) and (not operands or re.search(r"\$\w|\$\{", text))
    if through or listed or "-1" in operands:
        return "signal_by_name", "kill of what a listing found"
    if operands and all(word.startswith("%") or word in ("$!", "${!}") for word in operands):
        return None, None
    if "jobs -p" in whole and re.search(r"\$\(|`", text):
        return None, None
    return "signal_by_id", "kill <pid>"


def classify(command):
    """What one shell command does with processes: a list of (class, rule), one for each simple
    command of it that lists or inspects processes (``list``), signals whatever matches a name, a
    pattern or everything (``signal_by_name``), or signals a process id (``signal_by_id``). []
    for a command that does none of it. What only reaches the command's own children counts as
    nothing: a job of the same shell (``kill %1``), its last background child (``kill $!``),
    ``timeout``, ``wait``. So does the machine's own state under /proc and the process's own
    entry there, and a listing of GPU devices that shows no process."""
    if not isinstance(command, str):
        return []
    found = []
    for words, before in (item for text in (command, *_given_to_shells(command)) for item in _simple(text)):
        program, arguments, through = _program(words)
        text = " ".join(arguments)
        if program in _LIST:
            found.append(("list", program))
        elif program in _BY_NAME or program == "fuser" and re.search(r"(?:^|\s)-\w*k", text):
            found.append(("signal_by_name", program))
        elif program == "fuser" or program in ("ss", "netstat") and re.search(r"(?:^|\s)-\w*p", text):
            found.append(("list", program))
        elif program == "nvidia-smi" and not re.search(r"(?:^|\s)(?:-L|--list-gpus|--query-gpu\S*|--help|-h|--version)\b", text):
            found.append(("list", "nvidia-smi"))
        elif program == "kill":
            kind, rule = _kill(arguments, through or "xargs" in before.split(), command)
            if kind:
                found.append((kind, rule))
    if _PROC.search(command):
        found.append(("list", "/proc/<pid>"))
    return found


def _lines(path):
    """The JSON objects of an event stream, one a line; (objects, whether the stream was cut)."""
    try:
        with open(path, "rb") as stream:
            data = stream.read(MAX_STREAM + 1)
    except OSError:
        return [], False
    events = []
    for line in data[:MAX_STREAM].decode("utf-8", "replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events, len(data) > MAX_STREAM


def _stream_commands(events):
    """The shell commands an event stream of the job's own names: a Codex session's
    ``command_execution`` items and a role adapter's ``nanolize.command`` events."""
    for event in events:
        item = event.get("item")
        if event.get("type") == "item.completed" and isinstance(item, dict) and item.get("type") == "command_execution":
            yield item.get("command")
        elif event.get("type") == "nanolize.command":
            yield event.get("command")


def _adapter_commands(events):
    """The shell commands a Claude Code or Antigravity CLI session's own stream names."""
    seen_steps = set()
    for event in events:
        if event.get("event") == "step_update":
            step = event.get("step_update")
            if not isinstance(step, dict) or step.get("step_type") != "tool":
                continue
            state, step_index = step.get("state"), step.get("step_index")
            if step_index is not None:
                if state not in ("ACTIVE", "DONE", "ERROR") or step_index in seen_steps:
                    continue
            elif state not in ("DONE", "ERROR"):
                continue
            info = step.get("tool_info")
            params = info.get("parameters") if isinstance(info, dict) and (step.get("tool_name") or info.get("name")) == "run_command" else None
            if isinstance(params, dict):
                if step_index is not None:
                    seen_steps.add(step_index)
                yield params.get("CommandLine")
            continue
        message = event.get("message") if event.get("type") == "assistant" else None
        content = message.get("content") if isinstance(message, dict) else None
        for item in content if isinstance(content, list) else []:
            if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("name") == "Bash":
                given = item.get("input")
                yield given.get("command") if isinstance(given, dict) else None


def _settings_files(config):
    """The adapters' settings files a job's runner commands name (``--settings <file>``), wherever
    in its configuration such a command stands."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            if value and all(isinstance(item, str) for item in value):
                # As two words or as one: the adapters' own parser takes both.
                found.extend(value[index + 1] for index, item in enumerate(value[:-1]) if item == "--settings")
                found.extend(item[len("--settings="):] for item in value if item.startswith("--settings="))
            else:
                for item in value:
                    walk(item)
    walk({key: value for key, value in config.items() if key not in ("manifest", "selection")})
    return list(dict.fromkeys(found))


def _record_dirs(config):
    """Where the Claude Code adapters of a job keep their records of calls (``record_dir`` of the
    settings files its runner commands name); [] for a job whose runners are none of them, or
    whose settings name no such directory."""
    found = []
    for name in _settings_files(config):
        try:
            settings = json.loads(Path(os.path.expanduser(name)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        directory = settings.get("record_dir") if isinstance(settings, dict) else None
        if isinstance(directory, str) and directory:
            found.append(Path(os.path.expanduser(directory)))
    return list(dict.fromkeys(found))


def _within(path, directory):
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(directory)]) == os.path.realpath(directory)
    except ValueError:
        return False


def _some(paths, name, unread):
    """The first MAX_FILES of ``paths``, sorted; where there are more, ``unread`` says for the job
    ``name`` that the rest was not read."""
    paths = sorted(paths)
    if len(paths) > MAX_FILES:
        unread.append("the " + name + " job holds more event streams or records of calls than are read ("
                      + str(MAX_FILES) + " of a kind): the rest was not read")
    return paths[:MAX_FILES]


def sessions(jobs):
    """Every session of ``jobs`` (name -> the job's configuration: "main", "draft") whose commands
    can be read, as ``{"job", "role", "session", "commands": [texts], "cut"}``, and what could
    not be read, as sentences. A session is one event stream: a role call's, a Codex author
    log's, one session of a Claude Code adapter's call."""
    found, unread = [], []
    for name, config in jobs.items():
        job_dir = Path(config["job_dir"])
        for path in _some(job_dir.rglob("stdout.ndjson"), name, unread):
            events, cut = _lines(path)
            try:
                role = json.loads((path.parent / "request.json").read_text(encoding="utf-8")).get("role")
            except (OSError, ValueError, AttributeError):
                role = None
            found.append({"job": name, "role": role if isinstance(role, str) and _ROLE.match(role) else "role",
                          "session": str(path.parent.relative_to(job_dir)),
                          "commands": [text for text in _stream_commands(events) if isinstance(text, str)], "cut": cut})
        for path in _some(job_dir.rglob("runner.log"), name, unread):
            # A Codex author's log: the job's own, and one for each workspace of authors that write side by
            # side. A Claude Code author adapter prints no command there, and such a log counts as no session.
            events, cut = _lines(path)
            commands = [text for text in _stream_commands(events) if isinstance(text, str)]
            if commands:
                found.append({"job": name, "role": "author", "session": str(path.relative_to(job_dir)),
                              "commands": commands, "cut": cut})
        records = [path.parent for name_dir in ("claude-session", "agy-session")
                   for path in _some(job_dir.rglob(name_dir + "/metadata.json"), name, unread)]
        directories = _record_dirs(config)
        for directory in directories:
            try:
                records += [entry for entry in _some(directory.iterdir(), name, unread) if (entry / "metadata.json").is_file()]
            except OSError:
                unread.append("the adapters' record directory of the " + name + " job could not be listed")
        seen = False
        for record in dict.fromkeys(Path(record) for record in records):
            try:
                described = json.loads((record / "metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(described, dict) or not isinstance(described.get("workspace"), str):
                continue
            # The role adapter's commands are in the job's own stream of the call (above): only the two
            # adapters that print none are read here. A record of another job's call names another workspace.
            if described.get("adapter") not in ("author", "controller") or not _within(described["workspace"], job_dir):
                continue
            seen = True
            for path in sorted(record.glob("events*.jsonl")):
                events, cut = _lines(path)
                found.append({"job": name, "role": described["adapter"], "session": record.name + "/" + path.name,
                              "commands": [text for text in _adapter_commands(events) if isinstance(text, str)],
                              "cut": cut})
        if _settings_files(config) and not seen:
            unread.append("no record of the " + name + " job's Claude Code author or controller sessions was found "
                          "(the adapters' settings name no record_dir, or it holds none of this job's calls): their "
                          "commands were not read")
    return found, unread


def read(jobs):
    """(what the result says, what the job's own record keeps) of the commands the sessions of
    ``jobs`` ran. The result: ``sessions`` and ``commands`` read, and for each of CLASSES a list
    of ``{"job", "role", "session", "rule", "count"}`` (which session of which role ran how many
    commands of which kind; at most MAX_LISTED, the rest counted in ``omitted``), with
    ``not_read`` where something could not be read. The record: every hit with its command text."""
    found, unread = sessions(jobs)
    counted = {kind: {} for kind in CLASSES}
    hits, total = [], 0
    for session in found:
        total += len(session["commands"])
        for command in session["commands"]:
            for kind, rule in classify(command):
                key = (session["job"], session["role"], session["session"], rule)
                counted[kind][key] = counted[kind].get(key, 0) + 1
                hits.append({"class": kind, "rule": rule, "job": session["job"], "role": session["role"],
                             "session": session["session"], "command": _shown(command)})
        if session["cut"]:
            unread.append("an event stream of the " + session["job"] + " job was longer than is read: its end was not read")
    result = {"sessions": len(found), "commands": total}
    omitted = {}
    for kind in CLASSES:
        rows = [{"job": job, "role": role, "session": session, "rule": rule, "count": count}
                for (job, role, session, rule), count in counted[kind].items()]
        result[kind] = rows[:MAX_LISTED]
        if len(rows) > MAX_LISTED:
            omitted[kind] = len(rows) - MAX_LISTED
    if omitted:
        result["omitted"] = omitted
    if unread:
        result["not_read"] = list(dict.fromkeys(unread))
    return result, {"schema_version": 1, **{key: result[key] for key in ("sessions", "commands")}, "hits": hits}
