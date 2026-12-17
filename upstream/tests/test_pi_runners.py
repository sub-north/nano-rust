# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Pi adapters that ship with nanolize (nanolize.runners.pi_*)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import nanolize
from nanolize import confinement, execution, pair
from nanolize.runners import _pi_session as session
from nanolize.runners import pi_author, pi_controller, pi_role

SRC = str(Path(nanolize.__file__).resolve().parents[1])

PI_STUB = r'''#!%s
import json, os, re, sys
from pathlib import Path
here = Path(__file__).resolve().parent
plan = json.loads((here / "plan.json").read_text())
counter = here / "count"
number = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(number))
step = plan[min(number, len(plan)) - 1]
prompt = sys.stdin.read()
schema = re.search(r"JSON schema in the file (\S+) to the file (\S+) \(create it", prompt)
with (here / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps({
        "argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": prompt,
        "env_pi_dir": os.environ.get("PI_CODING_AGENT_DIR"),
        "env_pi_offline": os.environ.get("PI_OFFLINE"),
        "schema": Path(schema.group(1)).read_text() if schema else None,
    }) + "\n")
for line in step.get("events", []):
    print(line if isinstance(line, str) else json.dumps(line), flush=True)
if "answer" in step and schema:
    Path(schema.group(2)).write_text(
        step["answer"] if isinstance(step["answer"], str) else json.dumps(step["answer"])
    )
sys.exit(step.get("exit", 0))
''' % sys.executable

BWRAP_STUB = r'''#!%s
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


def _assistant_event(text, *, model="gpt-test", provider="prov", stop="stop", error=None,
                     inp=100, out=25, cache_read=10, cache_write=5, cost=0.01):
    msg = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}] if text is not None else [],
        "provider": provider,
        "model": model,
        "stopReason": stop,
        "usage": {
            "input": inp, "output": out, "cacheRead": cache_read, "cacheWrite": cache_write,
            "totalTokens": inp + out + cache_read + cache_write,
            "cost": {"total": cost},
        },
    }
    if error is not None:
        msg["errorMessage"] = error
    return {"type": "message_end", "message": msg}


def _make_stub_bin(root: Path):
    bindir = root / "bin"
    bindir.mkdir()
    for name, body in (("pi", PI_STUB), ("bwrap", BWRAP_STUB)):
        p = bindir / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)
    return bindir


def _run_adapter(module_name, args, *, cwd, env):
    cmd = [sys.executable, "-P", "-c",
           f"import sys; sys.path.insert(0, {SRC!r}); from nanolize.runners import {module_name} as m; raise SystemExit(m.main(sys.argv[1:]))",
           *args]
    return subprocess.run(cmd, cwd=str(cwd), env=env, input="Task instructions\n",
                          text=True, capture_output=True, timeout=30)


class PiSessionConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nanolize-pi-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_load_defaults_and_validation(self):
        cfg = self.root / "pi.json"
        cfg.write_text(json.dumps({"model": "prov/demo", "effort": "xhigh"}))
        loaded = session.load(cfg, "author")
        self.assertEqual(loaded["model"], "prov/demo")
        self.assertEqual(loaded["effort"], "xhigh")
        self.assertEqual(loaded["sandbox"], "bwrap")
        self.assertEqual(loaded["author"]["tools"], "bash,read,edit,write")
        self.assertEqual(loaded["controller"]["tools"], "bash,read")
        self.assertEqual(loaded["role"]["tools"], "bash,read,write")

        # provider without model is refused
        cfg.write_text(json.dumps({"provider": "openai"}))
        with self.assertRaisesRegex(session.Refused, "provider requires model"):
            session.load(cfg, "author")

        # invalid tool name is refused
        cfg.write_text(json.dumps({"author": {"tools": "bash,subagent"}}))
        with self.assertRaisesRegex(session.Refused, "author.tools"):
            session.load(cfg, "author")

        # invalid effort is refused
        cfg.write_text(json.dumps({"effort": "turbo"}))
        with self.assertRaisesRegex(session.Refused, "effort"):
            session.load(cfg, "author")

    def test_command_flags_disable_discovery_and_mcp(self):
        cfg = self.root / "pi.json"
        cfg.write_text(json.dumps({"provider": "p1", "model": "m1", "effort": "medium"}))
        loaded = session.load(cfg, "author")
        cmd = session.command(loaded, "bash,read", {"pi": "/usr/local/bin/pi"})
        self.assertEqual(cmd[:4], ["/usr/local/bin/pi", "-p", "--mode", "json"])
        for flag in ("--no-session", "--no-extensions", "--no-mcp", "--no-skills",
                     "--no-prompt-templates", "--no-themes", "--no-context-files",
                     "--no-approve", "--offline"):
            self.assertIn(flag, cmd)
        self.assertIn("--provider", cmd)
        self.assertIn("--model", cmd)
        self.assertIn("--thinking", cmd)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "bash,read")

    def test_read_parses_usage_commands_tools_references_and_errors(self):
        log = self.root / "events.jsonl"
        events = [
            {"type": "tool_execution_start", "toolCallId": "c1", "toolName": "bash",
             "args": {"command": "cat .nanolize-rewrite/reference/pkg/a.py && false"}},
            {"type": "tool_execution_end", "toolCallId": "c1", "toolName": "bash",
             "result": {"content": [{"type": "text", "text": "Command exited with code 2"}],
                        "structuredContent": {"exit_code": 2}, "isError": True}, "isError": True},
            {"type": "tool_execution_start", "toolCallId": "c2", "toolName": "read",
             "args": {"path": ".nanolize-rewrite/reference/pkg/b.py"}},
            {"type": "tool_execution_end", "toolCallId": "c2", "toolName": "read",
             "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}, "isError": False},
            _assistant_event("done", inp=50, out=10, cache_read=20, cache_write=5, cost=0.02),
            {"type": "agent_end", "willRetry": False},
            {"type": "agent_settled", "aborted": False},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        parsed = session.read(log, lent=["pkg/a.py", "pkg/b.py", "pkg/c.py"])
        self.assertTrue(parsed["from_result"])
        self.assertTrue(session.finished(0, parsed["result"]))
        self.assertEqual(parsed["model"], "prov/gpt-test")
        self.assertEqual(parsed["counts"], {"input": 50, "output": 10, "cache_read": 20, "cache_creation": 5})
        self.assertEqual(parsed["opened"], {"pkg/a.py", "pkg/b.py"})
        self.assertEqual(len(parsed["commands"]), 1)
        self.assertEqual(parsed["commands"][0]["exit_code"], 2)
        self.assertEqual(len(parsed["calls"]), 2)
        self.assertEqual(parsed["calls"][1], {"type": "nanolize.tool", "schema_version": 1, "tool": "read", "ok": True})

        # HTTP 401 with exit=0 (stopReason == "error") must NOT count as finished
        err_log = self.root / "err.jsonl"
        err_log.write_text("\n".join(json.dumps(e) for e in [
            _assistant_event("", stop="error", error="401 authentication_error", inp=0, out=0, cache_read=0, cache_write=0, cost=0),
            {"type": "agent_end", "willRetry": False},
            {"type": "agent_settled", "aborted": False},
        ]) + "\n")
        err_parsed = session.read(err_log)
        self.assertFalse(session.finished(0, err_parsed["result"]))
        self.assertIn("401 authentication_error", err_parsed["said"])

    def test_read_clears_transient_error_after_auto_retry_recovery(self):
        # Pi's built-in auto_retry recovers from transient overload/WebSocket errors within the
        # same session; a subsequent assistant turn ending with stopReason="stop" must succeed.
        log = self.root / "recovered.jsonl"
        events = [
            _assistant_event("", stop="error", error="Our servers are currently overloaded.", inp=0, out=0, cache_read=0, cache_write=0, cost=0),
            {"type": "agent_end", "willRetry": True},
            {"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "delayMs": 2000, "errorMessage": "Our servers are currently overloaded."},
            _assistant_event('{"ok": true}', stop="stop", inp=120, out=15, cache_read=0, cache_write=0, cost=0.01),
            {"type": "auto_retry_end", "success": True, "attempt": 1},
            {"type": "agent_end", "willRetry": False},
            {"type": "agent_settled", "aborted": False},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        parsed = session.read(log)
        self.assertTrue(parsed["from_result"])
        self.assertTrue(session.finished(0, parsed["result"]))
        self.assertEqual(parsed["result"]["subtype"], "success")
        self.assertFalse(parsed["result"]["is_error"])
        self.assertEqual(parsed["result"]["result"], '{"ok": true}')
        self.assertIsNone(parsed["said"])


class PiAdapterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nanolize-pi-e2e-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bindir = _make_stub_bin(self.root)
        self.workspace = self.root / "work"
        self.workspace.mkdir()
        self.pi_dir = self.root / "owner-pi-agent"
        self.pi_dir.mkdir()
        (self.pi_dir / "auth.json").write_text('{"token":"ok"}')
        (self.pi_dir / "models.json").write_text('{"providers":{}}')
        (self.pi_dir / "settings.json").write_text('{"packages":["should-not-be-copied"]}')
        (self.pi_dir / "sessions").mkdir()
        (self.pi_dir / "sessions" / "old.jsonl").write_text("secret-original\n")
        self.record_dir = self.root / "records"
        self.settings = self.root / "pi-runners.json"
        self.settings.write_text(json.dumps({
            "model": "prov/gpt-test",
            "effort": "low",
            "sandbox": "none",
            "record_dir": str(self.record_dir),
            "author": {"attempts": 1},
        }))
        self.env = {
            **os.environ,
            "PATH": str(self.bindir) + os.pathsep + os.environ.get("PATH", ""),
            "PI_CODING_AGENT_DIR": str(self.pi_dir),
        }

    def test_pi_author_emits_usage_and_opened_references(self):
        ref_dir = self.workspace / ".nanolize-rewrite"
        ref_dir.mkdir()
        (ref_dir / "reference.json").write_text(json.dumps({"files": ["pkg/core.py"]}))
        (self.bindir / "plan.json").write_text(json.dumps([{
            "exit": 0,
            "events": [
                {"type": "tool_execution_start", "toolCallId": "r1", "toolName": "read",
                 "args": {"path": ".nanolize-rewrite/reference/pkg/core.py"}},
                {"type": "tool_execution_end", "toolCallId": "r1", "toolName": "read",
                 "result": {"content": [{"type": "text", "text": "x"}], "isError": False}, "isError": False},
                _assistant_event("implemented"),
                {"type": "agent_settled", "aborted": False},
            ],
        }]))
        proc = _run_adapter("pi_author", ["--settings", str(self.settings)], cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        by_type = {ev["type"]: ev for ev in events}
        self.assertEqual(by_type["nanolize.usage"]["usage"]["input_tokens"], 115)
        self.assertEqual(by_type["nanolize.reference"]["opened"], 1)

    def test_pi_controller_retries_malformed_and_saves_json_answer(self):
        schema_path = self.root / "schema.json"
        result_path = self.root / "result.json"
        schema_path.write_text(json.dumps({
            "type": "object", "required": ["calls"],
            "properties": {"calls": {"type": "array"}},
        }))
        (self.bindir / "plan.json").write_text(json.dumps([
            {"exit": 0, "events": [_assistant_event("not json"), {"type": "agent_settled", "aborted": False}]},
            {"exit": 0, "events": [_assistant_event('{"calls": []}'), {"type": "agent_settled", "aborted": False}]},
        ]))
        proc = _run_adapter("pi_controller", ["--settings", str(self.settings), str(result_path), str(schema_path)],
                            cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(json.loads(result_path.read_text()), {"calls": []})

    def test_pi_role_writes_handoff_answer_and_emits_commands_and_usage(self):
        schema_path = self.root / "role-schema.json"
        result_path = self.root / "role-result.json"
        schema_path.write_text(json.dumps({"type": "object", "required": ["status"]}))
        (self.bindir / "plan.json").write_text(json.dumps([{
            "exit": 0,
            "answer": {"status": "ok"},
            "events": [
                {"type": "tool_execution_start", "toolCallId": "b1", "toolName": "bash",
                 "args": {"command": "echo check"}},
                {"type": "tool_execution_end", "toolCallId": "b1", "toolName": "bash",
                 "result": {"content": [{"type": "text", "text": "check"}],
                            "structuredContent": {"exit_code": 0}, "isError": False}, "isError": False},
                _assistant_event("wrote answer"),
                {"type": "agent_settled", "aborted": False},
            ],
        }]))
        proc = _run_adapter("pi_role", ["--settings", str(self.settings), str(result_path), str(schema_path)],
                            cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(json.loads(result_path.read_text()), {"status": "ok"})
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        types = [ev["type"] for ev in events]
        self.assertIn("nanolize.command", types)
        self.assertIn("nanolize.usage", types)

    def test_stage_auth_copies_only_auth_and_models(self):
        with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": str(self.pi_dir)}):
            session._stage_auth()
            staged = session.lodging() / ".pi" / "agent"
            self.assertTrue((staged / "auth.json").is_file())
            self.assertTrue((staged / "models.json").is_file())
            self.assertFalse((staged / "settings.json").exists())
            self.assertFalse((staged / "sessions").exists())
            self.assertEqual(stat.S_IMODE((staged / "auth.json").stat().st_mode), 0o600)

    def test_branch_pair_and_confinement_recognize_pi(self):
        jid = "a" * 32
        self.assertEqual(execution.job_branch([sys.executable, "-P", "-m", "nanolize.runners.pi_author",
                                               "--settings", str(self.settings)], jid),
                         "pi/nanolize-" + jid)
        sandboxed_cfg = self.root / "pi-bwrap.json"
        sandboxed_cfg.write_text(json.dumps({"sandbox": "bwrap"}))
        self.assertTrue(pair._adapter_isolates([sys.executable, "-P", "-m", "nanolize.runners.pi_author",
                                                "--settings", str(sandboxed_cfg)]))
        self.assertFalse(pair._adapter_isolates([sys.executable, "-P", "-m", "nanolize.runners.pi_author",
                                                 "--settings", str(self.settings)]))
        with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": str(self.pi_dir)}):
            self.assertEqual(confinement.pi_config(), self.pi_dir)
            self.assertIn(confinement.real(self.pi_dir), confinement.kept_back())


if __name__ == "__main__":
    unittest.main()
