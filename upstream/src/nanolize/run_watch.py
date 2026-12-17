# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal live view of one nanolize run: a six-stage bar and who is producing output.

Read-only: it reads the page's own view and stage model of the run (with the linked job's
public record), the job's private runner log and, when available, the Codex conversation
that started the run (found by its run_id) plus that conversation's subagents. It never calls
job status operations, so watching cannot change a job. Codex session files are an
undocumented client format; unknown records are skipped rather than guessed.
"""

from __future__ import annotations

import calendar
import glob
import json
import os
from pathlib import Path
import re
import sys
import time

from .records import read_json
from .run_dashboard import AGENT_STAGES, STAGES, run_view

ROLE_COLOR = {"verifier": "34", "implementer": "32"}
# Runner, agent and job text is untrusted: whole escape sequences (CSI, OSC such as clipboard
# writes or title changes, DCS/APC/PM/SOS strings) go first, then any other C0/C1 control.
ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x9b[0-?]*[ -/]*[@-~]"
                     r"|(?:\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"
                     r"|\x1b[ -/]*[0-~]?")
CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")  # whitespace is folded by _plain
STATE_STYLE = {"done": ("32", "✓"), "active": ("1;4", "▶"), "pending": ("2", "·"),
               "failed": ("31", "✗"), "gap": ("33", "!"), "notrun": ("2", "○"), "looped": ("33", "↺"),
               "stopped": ("31", "■"), "paused": ("33", "‖")}
SUBAGENT_COLORS = ("36", "33", "35", "34", "96", "93", "95", "94")


def _plain(text):
    """One line safe to write to a terminal: no escape sequences, no control characters and
    no line breaks, so untrusted text can neither restyle nor overwrite other lines."""
    return " ".join(CONTROLS.sub("", ESCAPES.sub("", str(text))).split())


class Style:
    def __init__(self, enabled):
        self.enabled = enabled

    def __call__(self, text, code):
        return f"\x1b[{code}m{text}\x1b[0m" if self.enabled and code else text


def stage_bar(states, style):
    parts = []
    for index, (stage, state) in enumerate(zip(STAGES, states)):
        code, mark = STATE_STYLE[state]
        role = ROLE_COLOR[stage["role"]] if state == "active" else ""
        parts.append(style(f"{index + 1:02d} {stage['title']} {mark}", ";".join(filter(None, [code, role]))))
    return " │ ".join(parts)


def read_view(state_root, run_id):
    """The page's view and stage model, with the job read straight from its public record: the
    status operation may update a job whose worker stopped, and watching changes nothing."""
    public = lambda state, review_id, job_id: read_json(state / "jobs" / "jobs" / job_id / "public.json")
    return run_view(state_root, run_id, job_status=public)


def latest_run(state_root):
    runs = sorted(Path(state_root).expanduser().resolve().glob("runs/*/run.json"), key=lambda path: path.stat().st_mtime)
    if not runs:
        raise ValueError("No nanolize run in this state_root yet")
    return runs[-1].parent.name


# ---------------------------------------------------------------- agent activity

def _epoch(value):
    """ISO-8601 UTC timestamp to epoch seconds; None when absent or unreadable."""
    if not isinstance(value, str) or len(value) < 19:
        return None
    try:
        return calendar.timegm(time.strptime(value[:19], "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _summarize_call(payload):
    name = payload.get("name", "")
    raw = payload.get("input") if payload.get("type") == "custom_tool_call" else payload.get("arguments")
    raw = raw if isinstance(raw, str) else json.dumps(raw or "")
    tools = re.findall(r"mcp__nanolize__([a-z_]+)", raw)
    if tools:
        return "nanolize." + ", nanolize.".join(dict.fromkeys(tools))
    commands = re.findall(r'cmd\s*:\s*"((?:[^"\\]|\\.){1,400})"', raw)
    if commands:
        return "$ " + " ; ".join(command.encode().decode("unicode_escape", errors="replace").split("\n")[0][:120]
                                 for command in commands[:3])
    if name == "spawn_agent":
        task = re.search(r'"task_name"\s*:\s*"([^"]+)"', raw)
        return "spawn " + (task.group(1) if task else "subagent")
    if name in {"exec", "send_message", "followup_task", "wait", "wait_agent", "sleep", "list_agents"}:
        return None  # internal plumbing without a readable command or tool
    return name or None


class Session:
    def __init__(self, path, meta):
        self.path, self.meta = path, meta
        self.thread_id = meta.get("id")
        source = meta.get("source")
        spawn = source.get("subagent", {}).get("thread_spawn") if isinstance(source, dict) and isinstance(source.get("subagent"), dict) else None
        self.parent = spawn.get("parent_thread_id") if isinstance(spawn, dict) else None
        self.subagent = isinstance(source, dict) and "subagent" in source
        self.name = (spawn.get("agent_path") or "").rstrip("/").split("/")[-1] if isinstance(spawn, dict) else "main"
        self.offset, self.started = 0, not self.subagent

    def read(self):
        """New (kind, text) items; a subagent's copied parent history is skipped."""
        items = []
        with open(self.path, encoding="utf-8", errors="replace") as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line or not line.endswith("\n"):
                    break
                self.offset = stream.tell()
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                kind, payload = record.get("type"), record.get("payload") or {}
                when = _epoch(record.get("timestamp"))
                if not self.started:
                    self.started = kind == "inter_agent_communication_metadata"
                    continue
                ptype = payload.get("type") if isinstance(payload, dict) else None
                if kind == "response_item" and ptype == "message" and payload.get("role") == "assistant":
                    text = _text(payload.get("content")).strip()
                    if text:
                        items.append((when, "message", text))
                elif kind == "response_item" and ptype in {"custom_tool_call", "function_call"}:
                    summary = _summarize_call(payload)
                    if summary:
                        items.append((when, "call", summary))
                elif kind == "response_item" and ptype in {"custom_tool_call_output", "function_call_output"}:
                    output = payload.get("output")
                    output = output if isinstance(output, str) else json.dumps(output)
                    for error in dict.fromkeys(re.findall(r"Error executing tool [a-z_]+: [^\\\"]{1,200}", output)):
                        items.append((when, "error", error))
                elif kind == "event_msg" and ptype == "task_complete":
                    items.append((when, "turn", "turn ended; waiting for the user" if not self.subagent else "finished"))
        return items


def _meta(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            record = json.loads(stream.readline())
        return record.get("payload") if record.get("type") == "session_meta" else None
    except (OSError, ValueError):
        return None


class CodexSessions:
    """The conversation that started the run (it contains the run_id) and its subagents."""

    def __init__(self, run_id, codex_home=None, since=None):
        self.run_id, self.since = run_id, since or 0
        home = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        self.pattern = str(home / "sessions" / "*" / "*" / "*" / "rollout-*.jsonl")
        self.sessions, self.rejected, self.roots = {}, set(), set()

    def discover(self):
        subagents = []
        for path in glob.glob(self.pattern):
            if path in self.sessions or path in self.rejected:
                continue
            try:
                if os.path.getmtime(path) < self.since:
                    self.rejected.add(path)
                    continue
            except OSError:
                continue
            meta = _meta(path)
            if not meta:
                continue  # possibly still being written; retry next time
            session = Session(path, meta)
            if session.subagent:
                subagents.append(session)
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as stream:
                    contains = self.run_id in stream.read()
            except OSError:
                continue
            if contains:
                self.sessions[path] = session
                self.roots.add(session.thread_id)
            elif time.time() - os.path.getmtime(path) > 120:
                self.rejected.add(path)  # settled sessions without this run_id are not reread
        # A subagent joins once its parent has: roots first, then each depth, in any listing order.
        while True:
            known = {session.thread_id for session in self.sessions.values()}
            joined = [session for session in subagents if session.parent in known]
            if not joined:
                break
            for session in joined:
                self.sessions[session.path] = session
                subagents.remove(session)
        return list(self.sessions.values())


def _runner_items(job_dir, offsets):
    """Agent messages, commands and tool calls from the job's private rewrite runner log."""
    path = Path(job_dir) / "runner.log"
    if not path.is_file():
        return []
    items = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(offsets.get("runner", 0))
        while True:
            line = stream.readline()
            if not line or not line.endswith("\n"):
                break
            offsets["runner"] = stream.tell()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item") or {}
            if event.get("type") != "item.completed":
                continue
            if item.get("type") == "agent_message" and item.get("text"):
                items.append((None, "message", item["text"]))
            elif item.get("type") == "command_execution":
                items.append((None, "call", "$ " + str(item.get("command", "")).split("\n")[0][:160]))
            elif item.get("type") == "mcp_tool_call":
                items.append((None, "call", f"{item.get('server')}.{item.get('tool')}"))
    return items


class Watcher:
    def __init__(self, state_root, run_id=None, codex_home=None, color=None, out=sys.stdout, width=None):
        self.state_root, self.run_id = Path(state_root).expanduser().resolve(), run_id or latest_run(state_root)
        self.style = Style(out.isatty() and "NO_COLOR" not in os.environ if color is None else color)
        self.out, self.width = out, width
        view = read_view(state_root, self.run_id)
        created = view.get("created_at")
        since = calendar.timegm(time.strptime(created[:19], "%Y-%m-%dT%H:%M:%S")) - 3600 if created else 0
        self.codex = CodexSessions(self.run_id, codex_home, since)
        self.colors, self.offsets, self.job_events, self.agent_events = {}, {}, 0, 0
        self.last_bar, self.focus, self.timeline, self.pending = None, 0, [], []

    def color_for(self, session):
        if not session.subagent:
            return ""
        if session.path not in self.colors:
            self.colors[session.path] = SUBAGENT_COLORS[len(self.colors) % len(SUBAGENT_COLORS)]
        return self.colors[session.path]

    def stage_at(self, when):
        stage = 0
        for moment, index in self.timeline:
            if when is not None and moment is not None and moment > when:
                break
            stage = index
        return self.focus if when is None else stage

    def line(self, label, text, label_code="", text_code="", when=None):
        self.pending.append((when if when is not None else time.time(), len(self.pending), label, text, label_code, text_code, when))

    def flush(self):
        for _, _, label, text, label_code, text_code, when in sorted(self.pending):
            self.emit(label, text, label_code, text_code, when)
        self.pending = []
        self.out.flush()

    def emit(self, label, text, label_code, text_code, when):
        index = self.stage_at(when)
        stage = self.style(f"{index + 1:02d}", ROLE_COLOR[STAGES[index]["role"]])
        clock = self.style(time.strftime("%H:%M:%S", time.localtime(when) if when else time.localtime()), "2")
        body = _plain(text)
        limit = max(20, self.width - 32) if self.width else 300
        body = body if len(body) <= limit else body[:limit - 1] + "…"
        label = _plain(label)
        self.out.write(f"{clock} {stage} {self.style(label.ljust(18)[:18], label_code)} {self.style(body, text_code)}\n")

    def poll(self):
        view = read_view(self.state_root, self.run_id)
        model = view["model"]
        self.focus = model["current"]
        bar = stage_bar(model["states"], self.style)
        if bar != self.last_bar:
            self.out.write(self.style("━━ ", "2") + bar + "\n")
            self.last_bar = bar
        job = view["job"] or {}
        job_events, stages = job.get("events", []), model["event_stages"]
        timeline = [(_epoch(event.get("time")), AGENT_STAGES.index(event["stage"])) for event in view["events"]
                    if event.get("stage") in AGENT_STAGES and event.get("status") in {"active", "done", "failed"}]
        timeline += [(_epoch(event.get("time")), stage) for event, stage in zip(job_events, stages) if stage is not None]
        self.timeline = sorted((moment, index) for moment, index in timeline if moment is not None)
        for event in view.get("events", [])[self.agent_events:]:
            self.line("progress", f"{event.get('stage')}: {event.get('status')} {event.get('message') or ''}", "2", "2",
                      when=_epoch(event.get("time")))
        self.agent_events = len(view.get("events", []))
        for event, stage in list(zip(job_events, stages))[self.job_events:]:
            code = ROLE_COLOR[STAGES[stage]["role"]] if stage is not None else "2"
            self.line("job", f"{event.get('phase')}: {event.get('message', '')}", code, code, when=_epoch(event.get("time")))
        self.job_events = len(job_events)
        for session in self.codex.discover():
            code = self.color_for(session)
            label = session.name if session.subagent else ("main" if len(self.codex.roots) == 1 else "main·" + session.thread_id[9:13])
            for when, kind, text in session.read():
                text_code = "31" if kind == "error" else code if kind == "message" else ("2;" + code if code else "2")
                self.line(label, ("✗ " if kind == "error" else "• " if kind == "call" else "") + text, code, text_code, when=when)
        if job:
            for _, kind, text in _runner_items(self.state_root / "jobs" / "jobs" / job["job_id"], self.offsets):
                self.line("runner (rewrite)", ("• " if kind == "call" else "") + text, "1;32", "32" if kind == "message" else "2;32")
        self.flush()
        return model


def watch(state_root, run_id=None, interval=1.0, once=False, codex_home=None, color=None, out=sys.stdout):
    width = os.get_terminal_size(out.fileno()).columns if hasattr(out, "fileno") and out.isatty() else None
    watcher = Watcher(state_root, run_id, codex_home, color, out, width)
    watcher.out.write(watcher.style(f"nanolize run {watcher.run_id[:8]} · {state_root}", "1") + "\n")
    while True:
        model = watcher.poll()
        if once or model["terminal"] or model["paused"]:  # a paused job changes only once its owner acts
            return {"run_id": watcher.run_id, "terminal": model["terminal"], "paused": model["paused"]}
        time.sleep(interval)
