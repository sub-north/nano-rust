# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Antigravity CLI (agy) runner adapters (nanolize.runners.agy_*)."""
from __future__ import annotations

import ast
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import nanolize
from nanolize import (
    check_sandbox,
    confinement,
    dependencies,
    effort_runner,
    execution,
    pair,
    session_commands,
    trajectory,
)
from nanolize.runners import _agy_login as login
from nanolize.runners import _agy_session as session
from nanolize.runners import agy_controller


def _flags(arguments, flag):
    width = 2 if flag in {"--bind", "--ro-bind", "--dev-bind"} else 1
    return [tuple(arguments[at + 1:at + 1 + width]) for at, item in enumerate(arguments) if item == flag]

SRC = str(Path(nanolize.__file__).resolve().parents[1])
MODEL = "gemini-test-model"

AGY = r'''#!%s
import json, os, re, signal, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
plan = json.loads((here / "plan.json").read_text())
counter = here / "count"
number = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(number))
step = plan[min(number, len(plan)) - 1]
raw_in = sys.stdin.read()
prompt = raw_in
for line in raw_in.splitlines():
    if line.strip():
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("event") == "user":
                prompt = obj.get("message", {}).get("content", raw_in)
        except ValueError:
            pass
schema = re.search(r"JSON schema in the file (\S+) to the file (\S+) \(create it", prompt)
home = Path(os.environ.get("HOME", ""))
agent_file = home / ".gemini" / "config" / "agents" / "nanolize-runner.md"
token_file = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
with (here / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps({
        "argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": prompt, "raw_in": raw_in,
        "path": os.environ.get("PATH"), "home": str(home),
        "agent_md": agent_file.read_text() if agent_file.is_file() else None,
        "token_copy": json.loads(token_file.read_text()) if token_file.is_file() else None,
        "schema": Path(schema.group(1)).read_text() if schema else None,
    }) + "\n")
for line in step.get("events", []):
    print(line if isinstance(line, str) else json.dumps(line), flush=True)
if "answer" in step and schema:
    Path(schema.group(2)).write_text(step["answer"] if isinstance(step["answer"], str) else json.dumps(step["answer"]))
time.sleep(step.get("sleep", 0))
sys.exit(step.get("exit", 0))
''' % sys.executable

BWRAP = r'''#!%s
import json, os, sys
from pathlib import Path
arguments, here = sys.argv[1:], Path(__file__).resolve().parent
if arguments == ["--version"]:
    raise SystemExit(0)
takes = {"--ro-bind": 2, "--bind": 2, "--dev": 1, "--dev-bind": 2, "--proc": 1, "--tmpfs": 1, "--remount-ro": 1,
         "--unshare-pid": 0, "--unshare-ipc": 0, "--chdir": 1, "--die-with-parent": 0}
at = 0
while at < len(arguments) and arguments[at] in takes:
    at += 1 + takes[arguments[at]]
if arguments[at + 1:] == ["--version"]:
    raise SystemExit(0)
with (here / "bwrap.jsonl").open("a") as stream:
    stream.write(json.dumps(arguments) + "\n")
os.execvp(arguments[at], arguments[at:])
''' % sys.executable

LAUNCH = (
    "import json, sys\nsys.path.insert(0, %r)\nfrom importlib import import_module\n"
    "module = import_module('nanolize.runners.' + sys.argv[1])\n"
    "for name, value in json.loads(sys.argv[2]).items():\n"
    "    *through, name = name.split('.')\n    owner = module\n"
    "    for step in through:\n        owner = getattr(owner, step)\n"
    "    setattr(owner, name, value)\n"
    "raise SystemExit(module.main(sys.argv[3:]))\n" % SRC
)
ADAPTER = [sys.executable, "-P", "-c", LAUNCH]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["calls", "reason"],
          "properties": {"calls": {"type": "array"}, "reason": {"type": "string"}}}


def agy_init(model=MODEL):
    return {"event": "init", "conversation_id": "conv-1",
            "init": {"model": model, "cwd": "/w", "agent": "nanolize-runner", "permission_mode": "always-proceed"}}


def agy_step_tool(index, tool_name, parameters, output="", error=None):
    info = {"name": tool_name, "parameters": parameters, "output": output}
    if error is not None:
        info["error"] = error
    return {"event": "step_update", "step_update": {
        "conversation_id": "conv-1", "step_index": index, "state": "DONE",
        "step_type": "tool", "tool_name": tool_name, "tool_info": info,
    }}


def agy_step_resp(index, input_tokens=100, output_tokens=20, thinking_tokens=10, cache_read_tokens=50):
    return {"event": "step_update", "step_update": {
        "conversation_id": "conv-1", "step_index": index, "state": "DONE",
        "step_type": "agent_response",
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                  "thinking_tokens": thinking_tokens, "cache_read_tokens": cache_read_tokens,
                  "total_tokens": input_tokens + output_tokens},
    }}


def agy_result(response="done", status="SUCCESS", input_tokens=300, output_tokens=40,
               thinking_tokens=15, cache_read_tokens=700, num_turns=1, error=None, finished_reason=None):
    payload = {
        "conversation_id": "conv-1", "status": status, "response": response,
        "duration_seconds": 1.2, "num_turns": num_turns,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                  "thinking_tokens": thinking_tokens, "cache_read_tokens": cache_read_tokens,
                  "total_tokens": input_tokens + output_tokens},
    }
    if error is not None:
        payload["error"] = error
    if finished_reason is not None:
        payload["finished_reason"] = finished_reason
    return {"event": "result", "result": payload}


TRANSCRIPT = [
    agy_init(),
    agy_step_resp(1, 200, 25, 10, 0),
    agy_step_tool(2, "read_file", {"Path": "/w/.nanolize-rewrite/reference/pkg/core.py"}, "10 lines"),
    agy_step_tool(3, "run_command", {"CommandLine": "python -m pytest -q"},
                  "Created At: ...\nCommand exited with code 0.\n\nCommand output:\n3 passed\n"),
    agy_step_tool(4, "run_command", {"CommandLine": "python check.py"},
                  "Created At: ...\nCommand exited with code 2.\n\nCommand output:\nboom\n"),
    agy_step_tool(5, "write_file", {"Path": "/w/a.py"}, "", error={"type": "EACCES", "message": "denied"}),
    agy_step_tool(6, "run_command", {"CommandLine": "sleep 60"},
                  "Tool is running as a background task with task id: t-1"),
    agy_result(),
]


class AgyLoginTests(unittest.TestCase):
    def test_handed_strips_refresh_tokens_and_due_parses_nanosecond_expiry(self):
        future = "2099-01-01T00:00:00.123456789Z"
        past = "2020-01-01T00:00:00.987654321Z"
        env = {"token": {"access_token": "acc", "refresh_token": "ref", "expiry": future, "token_type": "Bearer"},
               "auth_method": "oauth"}
        copied = json.loads(login.handed(env))
        self.assertEqual(copied["token"]["access_token"], "acc")
        self.assertNotIn("refresh_token", copied["token"])
        self.assertFalse(login.due(env))
        self.assertTrue(login.due({**env, "token": {**env["token"], "expiry": past}}))
        self.assertFalse(login.due({**env, "token": {"access_token": "acc", "expiry": past}}))

    def test_write_replaces_symlink_without_following(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, victim = root / "home", root / "victim"
            home.mkdir()
            victim.mkdir()
            (home / ".gemini").symlink_to(victim)
            login.write(home, '{"token":{"access_token":"x"}}')
            self.assertFalse((home / ".gemini").is_symlink())
            self.assertTrue((home / ".gemini/antigravity-cli/antigravity-oauth-token").is_file())
            self.assertEqual(list(victim.iterdir()), [])

    def test_login_renewal_model_and_due_window_inside_300s(self):
        self.assertIn("gemini-4-hydrogen-low", login.CALL)
        self.assertNotIn("gemini-3.8-flash-low", login.CALL)
        self.assertLess(login.DUE, 300)
        self.assertEqual(login.DUE, 295)
        now = 1_700_000_000.0
        above = {"token": {"access_token": "a", "refresh_token": "r", "expiry": now + 305}}
        inside = {"token": {"access_token": "a", "refresh_token": "r", "expiry": now + 290}}
        self.assertFalse(login.due(above, now=now))
        self.assertTrue(login.due(inside, now=now))


class AgySettingsAndParserTests(unittest.TestCase):
    def test_model_effort_suffix_handling(self):
        self.assertEqual((session.MODEL, session.EFFORT), ("gemini-4-neon", "xhigh"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_text(json.dumps({}))
            loaded = session.load(path, "author")
            self.assertEqual((loaded["model"], loaded["effort"]), ("gemini-4-neon", "xhigh"))
            with mock.patch.object(session, "prepare_home"):
                argv = session.command(loaded, loaded["author"]["tools"], {"agy": "/bin/agy"}, Path(tmp))
            self.assertEqual(argv[argv.index("--model") + 1], "gemini-4-neon")
            self.assertEqual(argv[argv.index("--effort") + 1], "xhigh")

            path.write_text(json.dumps({"model": "gemini-4-neon-xhigh"}))
            loaded = session.load(path, "author")
            self.assertEqual(loaded["model"], "gemini-4-neon-xhigh")
            self.assertIsNone(loaded["effort"])

            path.write_text(json.dumps({"model": "gemini-4-neon-high"}))
            loaded = session.load(path, "author")
            self.assertEqual(loaded["model"], "gemini-4-neon-high")
            self.assertIsNone(loaded["effort"])

            path.write_text(json.dumps({"model": "gemini-4-neon-xhigh", "effort": "low"}))
            with self.assertRaises(session.Refused):
                session.load(path, "author")

            path.write_text(json.dumps({"model": "gemini-4-neon", "effort": "high"}))
            loaded = session.load(path, "author")
            self.assertEqual((loaded["model"], loaded["effort"]), ("gemini-4-neon", "high"))

    def test_delegation_tools_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            for bad in ("run_command,invoke_subagent", "run_command,search_web", "run_command,swarm"):
                path.write_text(json.dumps({"author": {"tools": bad}}))
                with self.assertRaises(session.Refused):
                    session.load(path, "author")
            path.write_text(json.dumps({"author": {"tools": "run_command,read_file,write_file,edit_file,manage_task"}}))
            loaded = session.load(path, "author")
            self.assertEqual(loaded["author"]["tools"], "run_command,read_file,write_file,edit_file,manage_task")

    def test_environment_strips_host_antigravity_variables(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            ws = top / "ws"
            ws.mkdir()
            sf = top / "s.json"
            with mock.patch.dict(os.environ, {
                "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999",
                "ANTIGRAVITY_CSRF_TOKEN": "secret-csrf",
                "ANTIGRAVITY_APP_DATA_DIR": "/host/gemini",
                "ANTIGRAVITY_CONVERSATION_ID": "conv-host",
                "TMPDIR": str(top),
            }), mock.patch.dict(session._LODGED, {}, clear=True):
                for mode in ("bwrap", "none"):
                    sf.write_text(json.dumps({"sandbox": mode}))
                    env = session.environment(session.load(sf, "author"), "author", ws, {"agy": "/bin/agy", "bwrap": "/bin/bwrap"})
                    leaked = [k for k in env if k.startswith("ANTIGRAVITY_")]
                    self.assertEqual(leaked, [], mode)

    def test_read_handles_error_state_tools_and_auth_required_lines(self):
        events = [
            agy_init(),
            {"event": "step_update", "step_update": {
                "step_index": 2, "state": "ERROR", "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/w/.nanolize-rewrite/reference/pkg/core.py"},
                              "error": {"type": "TOOL_ERROR", "message": "file does not exist"}},
            }},
            {"event": "step_update", "step_update": {
                "step_index": 3, "state": "ERROR", "step_type": "tool", "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "cat .nanolize-rewrite/reference/pkg/other.py"},
                              "error": {"type": "TOOL_ERROR", "message": "failed"}},
            }},
            agy_result(),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            parsed = session.read(log, lent=["pkg/core.py", "pkg/other.py"])
            self.assertEqual(parsed["opened"], {"pkg/core.py", "pkg/other.py"})
            self.assertEqual(len(parsed["commands"]), 1)
            self.assertEqual(parsed["commands"][0]["exit_code"], 1)
            self.assertEqual([c for c in parsed["calls"] if c["type"] == "nanolize.tool"], [
                {"type": "nanolize.tool", "schema_version": 1, "tool": "read_file", "ok": False},
            ])
            auth_log = Path(tmp) / "auth.jsonl"
            auth_log.write_text(
                "Authentication required. Please visit the URL to log in:\n"
                "  https://accounts.google.com/o/oauth2/auth\n"
                "Or, paste the authorization code here and press Enter:\n"
            )
            auth_parsed = session.read(auth_log)
            self.assertIn("Authentication required", auth_parsed["said"])
            self.assertTrue(execution._RUNNER_LIMIT.search(auth_parsed["said"]))

    def test_skill_with_agent_agy_fits_inside_24kb_body_window(self):
        raw = (Path(__file__).resolve().parents[1] / "skills" / "nanolize" / "SKILL.md").read_bytes()
        _, _, rest = raw.split(b"---\n", 2)
        body = rest.lstrip(b"\n")
        start = body.find(b"## With `agent=agy`")
        end = body.find(b"\n## ", start + 1)  # where the next section begins, whichever it is: this section's end
        self.assertGreater(start, 0)
        self.assertGreater(end, start)
        self.assertLess(end, 24000)

    def test_read_parses_usage_commands_tools_references_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            log.write_text("\n".join(json.dumps(e) for e in TRANSCRIPT) + "\n")
            parsed = session.read(log, lent=["pkg/core.py", "pkg/other.py"])
            self.assertEqual(parsed["model"], MODEL)
            self.assertTrue(parsed["from_result"])
            self.assertEqual(parsed["counts"], {"input": 300, "cache_read": 700, "output": 40, "thinking": 15})
            self.assertEqual(session.usage(parsed["counts"]), {
                "input_tokens": 1000, "output_tokens": 40,
                "cached_input_tokens": 700, "reasoning_output_tokens": 15,
            })
            self.assertEqual(parsed["opened"], {"pkg/core.py"})
            self.assertEqual(len(parsed["commands"]), 2)  # background command ignored
            self.assertEqual(parsed["commands"][0]["exit_code"], 0)
            self.assertEqual(parsed["commands"][1]["exit_code"], 2)
            tool_events = [c for c in parsed["calls"] if c["type"] == "nanolize.tool"]
            self.assertEqual(tool_events, [
                {"type": "nanolize.tool", "schema_version": 1, "tool": "read_file", "ok": True},
                {"type": "nanolize.tool", "schema_version": 1, "tool": "write_file", "ok": False},
            ])
            self.assertTrue(session.finished(0, parsed["result"]))
            self.assertFalse(session.finished(0, agy_result(finished_reason="print_timeout")["result"]))

    def test_stopped_session_falls_back_to_step_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            log.write_text("\n".join(json.dumps(e) for e in [agy_init(), agy_step_resp(1, 100, 20, 5, 40)]) + "\n")
            parsed = session.read(log)
            self.assertFalse(parsed["from_result"])
            self.assertEqual(parsed["counts"], {"input": 100, "cache_read": 40, "output": 20, "thinking": 5})

    def test_job_branch_uses_agy_prefix(self):
        job_id = "a" * 32
        argv = [sys.executable, "-P", "-m", "nanolize.runners.agy_author", "--settings", "/tmp/s.json"]
        self.assertEqual(execution.job_branch(argv, job_id), "agy/nanolize-" + job_id)
        self.assertIn("agy/nanolize-", execution.BRANCH_PREFIXES)
        self.assertIn(confinement.real(confinement.agy_adapters()), confinement.kept_back())

    def test_sandbox_does_not_double_mount_other_adapter_tmp_dir(self):
        from nanolize.runners import _claude_session as cs

        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            ws = top / "ws"
            ws.mkdir()
            subtmp = top / "tmp"
            subtmp.mkdir()
            bwrap = top / "bwrap"
            bwrap.write_text("#!/bin/sh\nexit 0\n")
            bwrap.chmod(0o755)
            cli = top / "cli"
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)
            sf = top / "s.json"
            sf.write_text("{}")
            with mock.patch.dict(os.environ, {"TMPDIR": str(subtmp)}):
                agy_dir = confinement.agy_adapters()
                claude_dir = confinement.adapters()
                agy_dir.mkdir(mode=0o700, exist_ok=True)
                claude_dir.mkdir(mode=0o700, exist_ok=True)
                with mock.patch.object(cs, "processes", return_value="own"):
                    c_argv = cs.sandbox(cs.load(sf), ws, {"claude": str(cli), "bwrap": str(bwrap)})
                with mock.patch.object(session, "processes", return_value="own"):
                    a_argv = session.sandbox(session.load(sf), ws, {"agy": str(cli), "bwrap": str(bwrap)})
                self.assertNotIn(str(confinement.real(agy_dir)), c_argv)
                self.assertNotIn(str(confinement.real(claude_dir)), a_argv)

    def _sandbox_fixture(self, top):
        home, ws, mock_tmp = top / "home", top / "ws", top / "sys-tmp"
        for directory in (home, ws, mock_tmp):
            directory.mkdir(exist_ok=True)
        bwrap = top / "bwrap"
        bwrap.write_text("#!/bin/sh\nexit 0\n")
        bwrap.chmod(0o755)
        sf = top / "s.json"
        sf.write_text("{}")
        return home, ws, mock_tmp, bwrap, sf

    def _sandbox_context(self, top, home, mock_tmp):
        stack = [
            mock.patch.object(confinement, "SOCKETS", str(top / "sockets-%d")),
            mock.patch.object(confinement, "SERVICES", ()),
            mock.patch.object(confinement, "TEMPORARY", (str(mock_tmp),)),
            mock.patch.object(tempfile, "tempdir", str(mock_tmp)),
            mock.patch.object(session, "processes", return_value="own"),
            mock.patch.dict(session._LODGED, {}, clear=True),
            mock.patch.dict(os.environ, {"HOME": str(home)}),
        ]
        return stack

    def test_sandbox_exposes_only_agy_binary_under_gemini_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            home, ws, mock_tmp, bwrap, sf = self._sandbox_fixture(top)
            cli_dir = home / ".gemini" / "antigravity-cli"
            agy_bin = cli_dir / "bin" / "agy"
            agy_bin.parent.mkdir(parents=True)
            agy_bin.write_text("#!/bin/sh\nexit 0\n")
            agy_bin.chmod(0o755)
            oauth = cli_dir / "antigravity-oauth-token"
            oauth.write_text(json.dumps({"token": {"access_token": "acc", "refresh_token": "sec"}}))
            (cli_dir / "conversations").mkdir()
            (cli_dir / "conversations" / "c1.pb").write_text("conv")
            (cli_dir / "brain").mkdir()
            (cli_dir / "brain" / "note.md").write_text("brain")
            local_bin = home / ".local" / "bin"
            local_bin.mkdir(parents=True)
            symlink_agy = local_bin / "agy"
            symlink_agy.symlink_to(agy_bin)

            patches = self._sandbox_context(top, home, mock_tmp)
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            for name in ("CODEX_HOME", "XDG_RUNTIME_DIR", session.PRIVATE, session.PRIVATE_JSON):
                os.environ.pop(name, None)

            for cli_path in (agy_bin, symlink_agy):
                with self.subTest(cli_path=cli_path):
                    argv = session.sandbox(session.load(sf), ws, {"agy": str(cli_path), "bwrap": str(bwrap)})
                    self.assertIn((str(home / ".gemini"),), _flags(argv, "--tmpfs"))
                    self.assertIn((str(home / ".gemini"),), _flags(argv, "--remount-ro"))
                    ro_binds = _flags(argv, "--ro-bind")
                    gemini_binds = [pair_bind for pair_bind in ro_binds if Path(pair_bind[0]).is_relative_to(home / ".gemini")]
                    self.assertEqual(gemini_binds, [(str(agy_bin), str(agy_bin))])
                    self.assertNotIn(str(cli_dir), [src for src, _ in ro_binds])
                    self.assertNotIn(str(oauth), [src for src, _ in ro_binds])

    def test_sandbox_mounts_lent_dependencies_and_refuses_hidden_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            home, ws, mock_tmp, bwrap, sf = self._sandbox_fixture(top)
            cli = top / "agy"
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)
            found = {"agy": str(cli), "bwrap": str(bwrap)}

            patches = self._sandbox_context(top, home, mock_tmp)
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            for name in ("CODEX_HOME", "XDG_RUNTIME_DIR", session.PRIVATE, session.PRIVATE_JSON,
                         dependencies.SESSION):
                os.environ.pop(name, None)

            # Out-of-tree lent dependencies (Node / non-Python environments) are mounted read-only in workspace
            env_dir = top / "node-env"
            node_deps = env_dir / "project" / "node_modules"
            (node_deps / "dep").mkdir(parents=True)
            (node_deps / ".cache").mkdir()
            (env_dir / dependencies.RECEIPT).write_text(json.dumps({
                "operation": "test_environment", "status": "ready", "project_dir": str(env_dir / "project"),
                "dependencies": [{"path": "node_modules", "directory": str(node_deps)}],
            }))
            with mock.patch.dict(os.environ, {dependencies.SESSION: json.dumps([["node_modules", str(node_deps)]])}):
                argv = session.sandbox(session.load(sf), ws, found)
                ro_binds = _flags(argv, "--ro-bind")
                self.assertIn((str(node_deps), str(ws / "node_modules")), ro_binds)
            unprepared = top / "somewhere" / "node_modules"
            unprepared.mkdir(parents=True)
            with mock.patch.dict(os.environ, {dependencies.SESSION: json.dumps([["node_modules", str(unprepared)]])}):
                with self.assertRaisesRegex(session.Refused, "prepared test environment"):
                    session.sandbox(session.load(sf), ws, found)

            root = top / "root"
            (root / "secret").mkdir(parents=True)
            for settings_data, extra_ws, covered, expected in (
                ({"hide": [str(root / "secret")], "expose": [str(root)]}, ws, (), "hidden from it"),
                ({"expose": [str(root)], "record_dir": str(root / "records")}, ws, (), "hidden from it"),
                ({"expose": [str(root)]}, ws, [root / "secret"], "hidden from it"),
                ({"hide": [str(ws / "secret")]}, ws, (), "hidden from it"),
            ):
                (ws / "secret").mkdir(exist_ok=True)
                sf.write_text(json.dumps(settings_data))
                with self.subTest(settings=settings_data, covered=covered):
                    with self.assertRaisesRegex(session.Refused, expected):
                        session.sandbox(session.load(sf), extra_ws, found, covered=covered)

            (home / ".gemini").mkdir(parents=True, exist_ok=True)
            sf.write_text("{}")
            with self.assertRaisesRegex(session.Refused, "hidden from it"):
                session.sandbox(session.load(sf), home, found)

            for bad in ("", "not-json", json.dumps(["relative/path"]), json.dumps({"a": "/abs"}), '["/abs"'):
                with self.subTest(bad=bad), mock.patch.dict(os.environ, {session.PRIVATE_JSON: bad}):
                    with self.assertRaisesRegex(session.Refused, session.PRIVATE_JSON + " must be one JSON array"):
                        session.sandbox(session.load(sf), ws, found)
                    sf.write_text(json.dumps({"sandbox": "none"}))
                    self.assertEqual(session.sandbox(session.load(sf), ws, found), [])
                    sf.write_text("{}")

    def test_agy_controller_json_extraction_is_self_contained_including_parallel_schema(self):
        tree = ast.parse(Path(agy_controller.__file__).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        self.assertFalse(any("claude" in name for name in imported), imported)

        from nanolize.strategies import controller as ctrl_strategy
        parallel_schema = ctrl_strategy.answer_schema({"strategy": {"name": "controller", "parallel": {"enabled": True}}})
        parallel_answer = {
            "calls": [
                {"tool": "run_parallel_agents", "arguments_json": json.dumps({"tasks": [{"scope": "s1"}]}),
                 "request_id": None, "background": None, "when": None},
            ],
            "reason": "dispatch parallel authors",
            "follow": None,
        }
        for text in (
            json.dumps(parallel_answer),
            "```json\n" + json.dumps(parallel_answer) + "\n```",
            "```\n" + json.dumps(parallel_answer) + "\n```",
            "Here is the decision:\n" + json.dumps(parallel_answer) + "\nProceed.",
        ):
            with self.subTest(text=text):
                self.assertEqual(agy_controller.answer_of(text, parallel_schema), parallel_answer)

        for bad in (
            json.dumps({"calls": []}),
            json.dumps({"calls": "wrong", "reason": "ok"}),
            json.dumps({"calls": [], "reason": 123}),
            json.dumps(["calls", "reason"]),
            "plain prose with no json",
            None,
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(agy_controller.answer_of(bad, SCHEMA))

        chat = {"type": "object", "required": ["reply", "view"],
                "properties": {"reply": {"type": "string"}, "view": {"type": ["string", "null"]}}}
        self.assertEqual(agy_controller.answer_of(json.dumps({"reply": "ok", "view": None}), chat),
                         {"reply": "ok", "view": None})
        self.assertIsNone(agy_controller.answer_of(json.dumps({"reply": "ok", "view": 42}), chat))

    def test_local_pair_isolation_and_session_commands_recognize_agy_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            sf = top / "agy-runners.json"
            rec_dir = top / "records"
            rec_dir.mkdir()
            def adapter(name):
                return [sys.executable, "-P", "-m", "nanolize.runners.agy_" + name, "--settings", str(sf)]
            with mock.patch.object(check_sandbox, "program", return_value="/usr/bin/bwrap"), \
                    mock.patch.object(confinement, "processes", return_value="own"):
                sf.write_text(json.dumps({"model": MODEL, "record_dir": str(rec_dir)}))
                self.assertEqual(pair.processes([adapter("author"), adapter("controller"), adapter("role")]),
                                 pair.ISOLATED)
                sf.write_text(json.dumps({"sandbox": "bwrap", "role": {"sandbox": "none"}}))
                self.assertEqual(pair.processes([adapter("author"), adapter("role")]), pair.BY_INSTRUCTION)

            # Verify session_commands reads shell commands from agy author/controller event streams
            sf.write_text(json.dumps({"model": MODEL, "record_dir": str(rec_dir)}))
            job_dir = top / "job-main"
            ws = job_dir / "authoring"
            ws.mkdir(parents=True)
            call_rec = rec_dir / "call-1"
            call_rec.mkdir()
            (call_rec / "metadata.json").write_text(json.dumps({"adapter": "author", "workspace": str(ws)}))
            (call_rec / "events.jsonl").write_text("\n".join(json.dumps(e) for e in [
                agy_init(),
                {"event": "step_update", "step_update": {
                    "step_index": 1, "state": "ACTIVE", "step_type": "tool", "tool_name": "run_command",
                    "tool_info": {"name": "run_command", "parameters": {"CommandLine": "ps aux"}},
                }},
                agy_step_tool(1, "run_command", {"CommandLine": "ps aux"}, "Command exited with code 0."),
                {"event": "step_update", "step_update": {
                    "step_index": 2, "state": "ERROR", "step_type": "tool", "tool_name": "run_command",
                    "tool_info": {"name": "run_command", "parameters": {"CommandLine": "pkill -f worker"},
                                  "error": {"type": "TOOL_ERROR", "message": "denied"}},
                }},
                {"event": "step_update", "step_update": {
                    "step_index": 3, "state": "ACTIVE", "step_type": "tool", "tool_name": "run_command",
                    "tool_info": {"name": "run_command", "parameters": {"CommandLine": "pgrep python"}},
                }},
                agy_result(),
            ]) + "\n")
            summary, recorded = session_commands.read({"main": {"job_dir": str(job_dir), "runner_argv": adapter("author")}})
            self.assertEqual(summary["sessions"], 1)
            self.assertEqual(summary["commands"], 3)
            self.assertEqual(len(recorded["hits"]), 3)
            self.assertEqual({item["rule"] for item in summary["list"]}, {"ps", "pgrep"})
            self.assertEqual({item["rule"] for item in summary["signal_by_name"]}, {"pkill"})

    def test_worker_and_effort_environments_exclude_gemini_and_google_keys(self):
        with mock.patch.dict(os.environ, {
            "GEMINI_API_KEY": "secret-gemini",
            "GOOGLE_API_KEY": "secret-google",
            "GOOGLE_CLOUD_PROJECT": "secret-project",
            "PATH": "/usr/bin",
        }):
            for env in (
                execution._worker_environment(scheduler=False),
                execution._worker_environment(scheduler=True),
                effort_runner._environment(),
            ):
                self.assertNotIn("GEMINI_API_KEY", env)
                self.assertNotIn("GOOGLE_API_KEY", env)
                self.assertNotIn("GOOGLE_CLOUD_PROJECT", env)


class AgyAdapterEndToEndTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp).resolve() if isinstance(tmp, str) else Path(tmp.name).resolve()
        self.home, self.bin, self.workspace, self.run = (self.top / n for n in ("home", "bin", "work", "run"))
        for p in (self.home, self.bin, self.workspace, self.run):
            p.mkdir()
        cli_dir = self.home / ".gemini" / "antigravity-cli"
        cli_dir.mkdir(parents=True)
        (cli_dir / "antigravity-oauth-token").write_text(json.dumps({
            "token": {"access_token": "tok-1", "refresh_token": "secret-refresh", "expiry": "2099-01-01T00:00:00Z"},
            "auth_method": "oauth",
        }))
        self._exe(self.bin / "agy", AGY)
        self._exe(self.bin / "bwrap", BWRAP)
        self.file = self.top / "settings.json"
        self.file.write_text(json.dumps({"model": MODEL, "effort": "high", "sandbox": "none"}))
        self.result, self.schema = self.run / "result.json", self.run / "schema.json"
        self.schema.write_text(json.dumps(SCHEMA))
        self.env = {"PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", ""), "HOME": str(self.home),
                    "TMPDIR": str(self.top)}

    def _exe(self, path, text):
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def _plan(self, *steps):
        (self.bin / "plan.json").write_text(json.dumps(list(steps)))

    def _call(self, adapter, *args, prompt="do work"):
        done = subprocess.run([*ADAPTER, adapter, "{}", "--settings", str(self.file), *args],
                              input=prompt, capture_output=True, text=True, cwd=self.workspace,
                              timeout=60, env=self.env)
        return done.returncode, [json.loads(line) for line in done.stdout.splitlines()], done.stderr

    def test_author_adapter_contract_usage_references_and_token_stripping(self):
        ref_dir = self.workspace / ".nanolize-rewrite"
        ref_dir.mkdir()
        (ref_dir / "reference.json").write_text(json.dumps({"files": ["pkg/core.py", "pkg/other.py"]}))
        self._plan({"events": TRANSCRIPT})
        code, events, _ = self._call("agy_author")
        self.assertEqual(code, 0)
        self.assertEqual([e["type"] for e in events], ["result", "nanolize.usage", "nanolize.reference"])
        self.assertEqual(events[2]["opened"], 1)
        log_file = self.top / "runner.log"
        log_file.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        usage = execution._runner_usage(log_file, 0)
        self.assertEqual(usage["tokens"], 1040)
        self.assertEqual(execution._reference_opened(log_file, 0, {"sha256": {"pkg/core.py": "a", "pkg/other.py": "b"}}), 1)
        call = json.loads((self.bin / "calls.jsonl").read_text().splitlines()[0])
        self.assertNotEqual(call["home"], str(self.home))
        self.assertIn("inheritMcp: false", call["agent_md"])
        self.assertIn("inheritCustomizations: false", call["agent_md"])
        self.assertEqual(call["token_copy"]["token"]["access_token"], "tok-1")
        self.assertNotIn("refresh_token", call["token_copy"]["token"])

    def test_controller_adapter_extracts_json_and_reports_usage(self):
        answer = {"calls": [{"tool": "get_knowledge", "arguments": {}}], "reason": "check"}
        self._plan({"events": [agy_init(), agy_result(response="```json\n" + json.dumps(answer) + "\n```")]})
        code, events, _ = self._call("agy_controller", str(self.result), str(self.schema))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.result.read_text()), answer)
        parsed = effort_runner.usage_from_events("\n".join(json.dumps(e) for e in events))
        self.assertEqual(parsed["status"], "complete")
        self.assertEqual(parsed["total_tokens"], 1040)
        self.assertEqual(parsed["cached_input_tokens"], 700)
        self.assertEqual(parsed["reasoning_output_tokens"], 15)

    def test_role_adapter_handoff_commands_tools_usage_and_trajectory(self):
        answer = {"calls": [], "reason": "verified"}
        self._plan({"events": TRANSCRIPT, "answer": answer})
        code, events, _ = self._call("agy_role", str(self.result), str(self.schema))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.result.read_text()), answer)
        stream = "\n".join(json.dumps(e) for e in events)
        parsed_usage = effort_runner.usage_from_events(stream)
        self.assertEqual(parsed_usage["status"], "complete")
        self.assertEqual(parsed_usage["total_tokens"], 1040)
        cmd_ev = effort_runner.command_evidence_from_events(stream)
        self.assertEqual((cmd_ev["command_count"], cmd_ev["successful_commands"], cmd_ev["failed_commands"]), (2, 1, 1))
        self.assertTrue((self.run / "agy-session" / "result.json").is_file())
        beside = trajectory._adapter_beside(self.run / "agy-session")
        self.assertEqual(beside["model"], MODEL)
        self.assertEqual(beside["sandbox"], "none")
        call = json.loads((self.bin / "calls.jsonl").read_text().splitlines()[0])
        self.assertIn("--add-dir", call["argv"])

    def test_adapter_refuses_without_safe_path_flag(self):
        done = subprocess.run([sys.executable, "-m", "nanolize.runners.agy_author", "--settings", str(self.file)],
                              capture_output=True, text=True, cwd=self.workspace,
                              env={**self.env, "PYTHONPATH": SRC})
        self.assertEqual(done.returncode, session.REFUSED)
        self.assertIn("python -P", done.stdout)

    def test_adapters_recover_from_mid_session_oauth_token_expiry(self):
        expired_events = [
            agy_init(),
            agy_result(status="ERROR", finished_reason="error", response="",
                       input_tokens=100, output_tokens=10, thinking_tokens=2, cache_read_tokens=50, num_turns=1),
            'error: agent executor error: oauth2: token expired and refresh token is not set',
            'AGY_ERROR: {"short_error":"agent executor error: oauth2: token expired and refresh token is not set","status":"UNKNOWN"}',
        ]
        # Resumed --conversation reports cumulative conversation totals in result.usage / num_turns.
        resumed_transcript = [
            *TRANSCRIPT[:-1],
            agy_result(input_tokens=400, output_tokens=50, thinking_tokens=17, cache_read_tokens=750, num_turns=2),
        ]
        self._plan({"events": expired_events, "exit": 0}, {"events": resumed_transcript, "exit": 0})
        started = time.monotonic()
        code, events, _ = self._call("agy_author", prompt="UNIQUE_INITIAL_PROMPT")
        self.assertEqual(code, 0)
        self.assertLess(time.monotonic() - started, 20)
        calls = [json.loads(line) for line in (self.bin / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--conversation", calls[0]["argv"])
        self.assertIn("--conversation", calls[1]["argv"])
        self.assertEqual(calls[1]["argv"][calls[1]["argv"].index("--conversation") + 1], "conv-1")
        self.assertIn("OAuth access token expired mid-session", calls[1]["prompt"])
        self.assertNotIn("UNIQUE_INITIAL_PROMPT", calls[1]["prompt"])
        result_events = [e for e in events if e["type"] == "result"]
        self.assertEqual([e["usage"]["input_tokens"] for e in result_events], [100, 300])
        self.assertEqual([e["usage"]["cache_read_input_tokens"] for e in result_events], [50, 700])
        self.assertEqual([e["num_turns"] for e in result_events], [1, 1])
        usage_event = [e for e in events if e["type"] == "nanolize.usage"][-1]
        self.assertEqual(usage_event["usage"]["input_tokens"], 1150)
        self.assertEqual(usage_event["usage"]["cached_input_tokens"], 750)
        self.assertEqual(usage_event["usage"]["output_tokens"], 50)
        self.assertEqual(usage_event["usage"]["reasoning_output_tokens"], 17)

        (self.bin / "count").unlink()
        (self.bin / "calls.jsonl").unlink()
        answer = {"calls": [{"tool": "get_knowledge", "arguments": {}}], "reason": "ok"}
        self._plan({"events": expired_events, "exit": 0},
                   {"events": [agy_init(), agy_result(response=json.dumps(answer),
                                                      input_tokens=400, output_tokens=50,
                                                      thinking_tokens=17, cache_read_tokens=750, num_turns=2)],
                    "exit": 0})
        code, events, _ = self._call("agy_controller", str(self.result), str(self.schema), prompt="CTRL_INITIAL_PROMPT")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.result.read_text()), answer)
        ctrl_calls = [json.loads(line) for line in (self.bin / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(ctrl_calls), 2)
        self.assertIn("--conversation", ctrl_calls[1]["argv"])
        self.assertNotIn("CTRL_INITIAL_PROMPT", ctrl_calls[1]["prompt"])
        ctrl_usage = effort_runner.usage_from_events("\n".join(json.dumps(e) for e in events))
        self.assertEqual(ctrl_usage["total_tokens"], 1200)

        (self.bin / "count").unlink()
        (self.bin / "calls.jsonl").unlink()
        self.result.unlink()
        role_answer = {"calls": [], "reason": "retried"}
        self._plan({"events": expired_events, "exit": 0},
                   {"events": resumed_transcript, "answer": role_answer, "exit": 0})
        code, events, _ = self._call("agy_role", str(self.result), str(self.schema), prompt="ROLE_INITIAL_PROMPT")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.result.read_text()), role_answer)
        role_calls = [json.loads(line) for line in (self.bin / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(role_calls), 2)
        self.assertIn("--conversation", role_calls[1]["argv"])
        self.assertNotIn("ROLE_INITIAL_PROMPT", role_calls[1]["prompt"])
        self.assertTrue(session.token_expired("agent executor error: oauth2: token expired and refresh token is not set"))

        # Multi-hour author sessions (>2 OAuth 1h boundaries) keep resuming as long as disk token is fresh.
        (self.bin / "count").unlink()
        (self.bin / "calls.jsonl").unlink()
        multi_steps = [
            {"events": [agy_init(), agy_result(status="ERROR", finished_reason="error", response="",
                                               input_tokens=100 * i, output_tokens=10 * i,
                                               thinking_tokens=2 * i, cache_read_tokens=50 * i, num_turns=i),
                        'error: agent executor error: oauth2: token expired and refresh token is not set'], "exit": 0}
            for i in (1, 2, 3)
        ] + [{"events": [agy_init(), agy_result(input_tokens=500, output_tokens=50, thinking_tokens=10,
                                                cache_read_tokens=250, num_turns=4)], "exit": 0}]
        self._plan(*multi_steps)
        code, events, _ = self._call("agy_author")
        self.assertEqual(code, 0)
        self.assertEqual(len((self.bin / "calls.jsonl").read_text().splitlines()), 4)
        usage_event = [e for e in events if e["type"] == "nanolize.usage"][-1]
        self.assertEqual(usage_event["usage"]["input_tokens"], 750)

    def test_interactive_auth_prompt_aborts_immediately_without_hanging(self):
        # Simulate agy hanging on interactive OAuth prompt when started with an expired stripped token.
        (self.home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").unlink()
        self._plan({
            "events": [
                "Authentication required. Please visit the URL to log in:",
                "  https://accounts.google.com/o/oauth2/auth",
                "Or, paste the authorization code here and press Enter:",
            ],
            "sleep": 30,
            "exit": 0,
        })
        started = time.monotonic()
        code, events, _ = self._call("agy_controller", str(self.result), str(self.schema))
        elapsed = time.monotonic() - started
        self.assertEqual(code, 1)
        self.assertLess(elapsed, 10)
        self.assertTrue(any(e.get("type") == "error" and "Authentication required" in e.get("message", "") for e in events))

    def test_role_retry_keeps_distinct_command_ids_across_attempts(self):
        expired_with_cmd = [
            agy_init(),
            agy_step_tool(3, "run_command", {"CommandLine": "pytest -q a.py"}, "Command exited with code 0."),
            agy_result(status="ERROR", finished_reason="error", response="",
                       input_tokens=50, output_tokens=5, thinking_tokens=1, cache_read_tokens=10),
            'error: agent executor error: oauth2: token expired and refresh token is not set',
        ]
        role_answer = {"calls": [], "reason": "ok"}
        self._plan(
            {"events": expired_with_cmd, "exit": 0},
            {"events": [agy_init(), agy_step_tool(3, "run_command", {"CommandLine": "pytest -q b.py"}, "Command exited with code 0."),
                        agy_result()], "answer": role_answer, "exit": 0},
        )
        code, events, _ = self._call("agy_role", str(self.result), str(self.schema))
        self.assertEqual(code, 0)
        cmd_ev = effort_runner.command_evidence_from_events("\n".join(json.dumps(e) for e in events))
        self.assertEqual(cmd_ev["command_count"], 2)
        self.assertEqual({c["id"] for c in cmd_ev["commands"]}, {"step-3", "a2-step-3"})

    def test_author_base_python_dependencies_and_refusals(self):
        mock_tmp = self.top / "tmp"
        mock_tmp.mkdir()
        deps = self.top / "deps"
        deps.mkdir()
        ext_pkg = self.top / "ext" / "dep_mod"
        ext_pkg.mkdir(parents=True)
        (ext_pkg / "__init__.py").write_text("VAL = 1\n")
        (deps / "dep_mod").symlink_to(ext_pkg)
        (deps / "plain_dep.py").write_text("X = 2\n")

        self.file.write_text(json.dumps({
            "model": MODEL, "effort": "high", "sandbox": "bwrap",
            "author": {
                "base_python": sys.executable,
                "dependencies": str(deps),
                "forbidden_in_dependencies": ["target", "target_extras"],
                "attempts": 1,
            },
        }))
        self._plan({"events": TRANSCRIPT})
        env = {**self.env, "TMPDIR": str(mock_tmp)}
        done = subprocess.run([*ADAPTER, "agy_author", "{}", "--settings", str(self.file)],
                              input="Implement.", capture_output=True, text=True,
                              cwd=self.workspace, timeout=60, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        pth = list((self.workspace / ".venv").glob("lib/python*/site-packages/owner-dependencies.pth"))
        self.assertEqual(len(pth), 1)
        self.assertEqual(pth[0].read_text(), str(deps.resolve()) + "\n")
        bwrap_args = json.loads((self.bin / "bwrap.jsonl").read_text().splitlines()[0])
        ro_binds = _flags(bwrap_args, "--ro-bind")
        self.assertIn((str(deps.resolve()), str(deps.resolve())), ro_binds)
        self.assertIn((str(ext_pkg.resolve()), str(ext_pkg.resolve())), ro_binds)
        call = json.loads((self.bin / "calls.jsonl").read_text().splitlines()[0])
        self.assertTrue(call["path"].startswith(str(self.workspace / ".venv" / "bin") + os.pathsep))

        shutil.rmtree(self.workspace / ".venv")
        for bad_name in ("target", "target_extras", "sitecustomize.py", "usercustomize.py"):
            with self.subTest(bad_name=bad_name):
                (deps / bad_name).symlink_to(self.top / "nowhere")
                refused = subprocess.run([*ADAPTER, "agy_author", "{}", "--settings", str(self.file)],
                                         input="Implement.", capture_output=True, text=True,
                                         cwd=self.workspace, timeout=60, env=env)
                self.assertEqual(refused.returncode, session.REFUSED)
                events = [json.loads(line) for line in refused.stdout.splitlines()]
                self.assertEqual(events, [{"type": "error", "message": "The dependency directory holds target code "
                                                                       "or a Python startup hook"}])
                self.assertFalse((self.workspace / ".venv").exists())
                (deps / bad_name).unlink()

    def test_role_sandbox_binds_accelerators_and_author_controller_do_not(self):
        self.assertIs(session.DEVICES, check_sandbox.DEVICES)
        mock_tmp = self.top / "tmp-dev"
        mock_tmp.mkdir()
        devices = self.top / "dev"
        (devices / "dri").mkdir(parents=True)
        for name in ("nvidia0", "nvidia-uvm", "nvidiactl", "null"):
            (devices / name).write_text("")
        patterns = [str(devices / "nvidia*"), str(devices / "dri"), str(devices / "kfd")]
        self.file.write_text(json.dumps({"model": MODEL, "effort": "high", "sandbox": "bwrap"}))
        env = {**self.env, "TMPDIR": str(mock_tmp)}
        constants = json.dumps({"session.DEVICES": patterns})

        role_answer = {"calls": [], "reason": "gpu check"}
        self._plan({"events": TRANSCRIPT, "answer": role_answer, "exit": 0})
        done = subprocess.run([*ADAPTER, "agy_role", constants, "--settings", str(self.file),
                               str(self.result), str(self.schema)],
                              input="Design GPU test.", capture_output=True, text=True,
                              cwd=self.workspace, timeout=60, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        role_bwrap = json.loads((self.bin / "bwrap.jsonl").read_text().splitlines()[0])
        expected_binds = [(str(devices / name), str(devices / name))
                          for name in ("dri", "nvidia-uvm", "nvidia0", "nvidiactl")]
        self.assertEqual(_flags(role_bwrap, "--dev-bind"), expected_binds)
        self.assertLess(role_bwrap.index("--dev"), role_bwrap.index("--dev-bind"))
        self.assertLess(role_bwrap.index("--dev-bind"), role_bwrap.index("--unshare-pid"))

        (self.bin / "bwrap.jsonl").unlink()
        (self.bin / "count").unlink()
        self._plan({"events": [agy_init(), agy_result(response=json.dumps(role_answer))], "exit": 0})
        done_ctrl = subprocess.run([*ADAPTER, "agy_controller", constants, "--settings", str(self.file),
                                    str(self.result), str(self.schema)],
                                   input="Decide.", capture_output=True, text=True,
                                   cwd=self.workspace, timeout=60, env=env)
        self.assertEqual(done_ctrl.returncode, 0, done_ctrl.stderr)
        ctrl_bwrap = json.loads((self.bin / "bwrap.jsonl").read_text().splitlines()[0])
        self.assertEqual(_flags(ctrl_bwrap, "--dev-bind"), [])

        (self.bin / "bwrap.jsonl").unlink()
        (self.bin / "count").unlink()
        self._plan({"events": TRANSCRIPT, "exit": 0})
        done_auth = subprocess.run([*ADAPTER, "agy_author", constants, "--settings", str(self.file)],
                                   input="Implement.", capture_output=True, text=True,
                                   cwd=self.workspace, timeout=60, env=env)
        self.assertEqual(done_auth.returncode, 0, done_auth.stderr)
        auth_bwrap = json.loads((self.bin / "bwrap.jsonl").read_text().splitlines()[0])
        self.assertEqual(_flags(auth_bwrap, "--dev-bind"), [])


if __name__ == "__main__":
    unittest.main()
