# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal run watcher: stage bar, run-scoped agent activity, no duplicated forked history."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

from nanolize import run_dashboard as rd
from nanolize import run_watch as rw

ROOT = Path(__file__).resolve().parents[1]
RUN, REVIEW, JOB = "a" * 32, "b" * 32, "c" * 32


def iso(offset=0):
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + offset))


def record(kind, payload, offset=0):
    return json.dumps({"timestamp": iso(offset), "type": kind, "payload": payload})


def assistant(text, offset=0):
    return record("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}, offset)


def call(code, offset=0):
    return record("response_item", {"type": "custom_tool_call", "name": "exec", "input": code}, offset)


def output(text, offset=0):
    return record("response_item", {"type": "custom_tool_call_output", "output": text}, offset)


class RunWatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.state, self.home = base / "state", base / "codex"
        run = self.state / "runs" / RUN
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({
            "run_id": RUN, "project": "demo", "created_at": iso(-60), "review_id": REVIEW, "linked_epoch": time.time() - 50,
            "language": "en",
            "stages": {"discover": {"status": "done"}, "scope": {"status": "active"}},
            "events": [{"time": iso(-55), "stage": "discover", "status": "active", "message": "Mapping"},
                       {"time": iso(-40), "stage": "scope", "status": "active", "message": "Waiting for Submit"}]}))
        review = self.state / "reviews" / REVIEW
        review.mkdir(parents=True)
        (review / "receipt.json").write_text(json.dumps({"status": "ready", "url": "http://127.0.0.1:9"}))
        (review / "owner.json").write_text(json.dumps({"owner_profile": "p", "execution_state_root": str(self.state / "jobs")}))
        os.utime(review / "owner.json", (time.time() - 50, time.time() - 50))
        job = self.state / "jobs" / "jobs" / JOB
        job.mkdir(parents=True)
        (job / "config.json").write_text(json.dumps({"owner_profile": "p", "created_epoch": time.time() - 30,
                                                      "selection": {}, "runner_argv": ["/private"]}))
        (job / "public.json").write_text(json.dumps({"job_id": JOB, "status": "running", "phase": "refactoring",
            "events": [
                {"phase": "queued", "message": "Selection accepted", "time": iso(-30)},
                {"phase": "baseline", "message": "Freezing checks", "time": iso(-25)},
                {"phase": "refactoring", "message": "Implementing", "time": iso(-20)}]}))
        (job / "runner.log").write_text(
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "RUNNER-SAYS"}}) + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "python -m pytest"}}) + "\n")
        sessions = self.home / "sessions" / "2026" / "11" / "08"
        sessions.mkdir(parents=True)
        root_history = [
            record("session_meta", {"id": "root-0001-aaaa", "cwd": "/w", "source": "vscode"}, -58),
            assistant("ROOT-ONLY starting", -57),
            call('tools.mcp__nanolize__start_run_dashboard({path:"/w/repo"})', -56),
            output('{"run_id": "%s"}' % RUN, -56),
        ]
        (sessions / "rollout-root.jsonl").write_text("\n".join(root_history + [
            call('tools.mcp__nanolize__plan_capabilities({})', -45),
            output('{"text":"Error executing tool plan_capabilities: ValueError: bad path"}', -45),
            record("event_msg", {"type": "task_complete"}, -39)]) + "\n")
        fork = [record("session_meta", {"id": "sub-0002-bbbb", "source": {"subagent": {"thread_spawn": {
            "parent_thread_id": "root-0001-aaaa", "depth": 1, "agent_path": "/root/core"}}}}, -50)] + root_history[1:] + [
            record("event_msg", {"type": "turn_aborted", "reason": "interrupted"}, -50),
            record("inter_agent_communication_metadata", {}, -50),
            call('tools.exec_command({cmd:"sed -n \'1,5p\' tqdm/std.py"})', -49),
            assistant("SUB-OWN findings", -48)]
        (sessions / "rollout-sub.jsonl").write_text("\n".join(fork) + "\n")
        (sessions / "rollout-other.jsonl").write_text("\n".join([
            record("session_meta", {"id": "other-0003-cccc", "source": "vscode"}, -58),
            assistant("OTHER-SESSION", -57)]) + "\n")

    def test_subagents_are_found_whatever_order_the_files_are_listed_in(self):
        # Before: a subagent listed before its parent was skipped on that pass, so a single
        # snapshot (run-watch --once) missed it on file systems that list it first.
        real = rw.glob.glob
        with patch.object(rw.glob, "glob", side_effect=lambda pattern: sorted(real(pattern), key=lambda p: "sub" not in p)):
            self.assertIn("SUB-OWN findings", self.watch())

    def watch(self, color=False):
        out = io.StringIO()
        watcher = rw.Watcher(self.state, RUN, codex_home=self.home, color=color, out=out)
        watcher.poll()
        return out.getvalue()

    def test_only_this_runs_conversation_and_subagents_are_shown_once(self):
        text = self.watch()
        self.assertIn("04 Rewrite ▶", text)
        self.assertIn("01 Discover ✓", text)
        self.assertEqual(text.count("ROOT-ONLY starting"), 1)  # forked history is not replayed
        self.assertIn("SUB-OWN findings", text)
        self.assertIn("• $ sed -n '1,5p' tqdm/std.py", text)
        self.assertIn("• nanolize.start_run_dashboard", text)
        self.assertIn("✗ Error executing tool plan_capabilities: ValueError: bad path", text)
        self.assertIn("turn ended; waiting for the user", text)
        self.assertNotIn("OTHER-SESSION", text)
        self.assertIn("runner (rewrite)", text)
        self.assertIn("RUNNER-SAYS", text)
        self.assertIn("refactoring: Implementing", text)
        self.assertNotIn("/private", text)
        lines = [line for line in text.splitlines() if " core " in line or line.split()[2:3] == ["core"]]
        self.assertTrue(any("SUB-OWN" in line for line in lines))
        # Lines are chronological and stamped with the stage active at that time.
        main_start = next(line for line in text.splitlines() if "ROOT-ONLY" in line)
        self.assertEqual(main_start.split()[1], "01")

    def test_colors_mark_subagents_and_stages_but_not_the_main_agent(self):
        text = self.watch(color=True)
        sub = next(line for line in text.splitlines() if "SUB-OWN" in line)
        main = next(line for line in text.splitlines() if "ROOT-ONLY" in line)
        self.assertIn("\x1b[36mcore", sub)
        self.assertIn(" main ", main)
        self.assertNotIn("\x1b[", main[main.index(" main ") + 1:])  # neither the label nor its text is colored
        self.assertIn("\x1b[31m✗ Error executing tool", text)
        self.assertIn("\x1b[1;32mrunner (rewrite)", text)

    def test_the_bar_prints_the_page_s_own_stage_model(self):
        # The terminal reads the model the page draws: its six stages, each in the page's state.
        public = json.loads((self.state / "jobs" / "jobs" / JOB / "public.json").read_text())
        states = rd.run_view(self.state, RUN, job_status=lambda *_: public)["model"]["states"]
        self.assertEqual(states, ["done", "done", "done", "active", "pending", "pending"])
        self.assertIn(" │ ".join(["01 Discover ✓", "02 Select scope ✓", "03 Freeze contract ✓", "04 Rewrite ▶",
                                  "05 Verify & repair ·", "06 Deliver ·"]), self.watch())
        plain = rw.stage_bar(["done", "done", "done", "active", "looped", "pending"], rw.Style(False))
        self.assertIn("05 Verify & repair ↺", plain)

    def test_the_events_of_performance_acceptance_are_printed_as_events_of_the_verification(self):
        # A job with performance acceptance on announces its comparison with the original and its
        # decision to repair what that found. Without a stage of their own they were printed dimmed,
        # as events that belong nowhere; they are the verification's, like the comparison of behavior.
        job = self.state / "jobs" / "jobs" / JOB
        public = json.loads((job / "public.json").read_text())
        events = public["events"] + [{"phase": "verifying", "message": "Comparing behavior", "time": iso(-15)},
                                     {"phase": "performance", "message": "Measuring this candidate", "time": iso(-10)},
                                     {"phase": "performance_repair", "message": "Starting a repair", "time": iso(-5)}]
        (job / "public.json").write_text(json.dumps({**public, "phase": "performance_repair", "events": events}))
        text = self.watch(color=True)
        verifier = "\x1b[" + rw.ROLE_COLOR["verifier"] + "m"
        for phase in ("verifying", "performance", "performance_repair"):
            line = next(line for line in text.splitlines() if phase + ": " in line)
            self.assertIn(verifier + "05\x1b[0m", line, phase)
            self.assertIn(verifier + phase + ": ", line, phase)
        self.assertIn("05 Verify & repair ▶", self.watch())

    def test_cli_once_prints_a_snapshot_and_exits(self):
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        result = subprocess.run([sys.executable, "-m", "nanolize", "run-watch", "--state-root", str(self.state),
                                 "--run-id", RUN, "--once", "--no-color", "--codex-home", str(self.home)],
                                capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("04 Rewrite ▶", result.stdout)
        self.assertIn("SUB-OWN findings", result.stdout)
        self.assertIn("Watch ended: snapshot printed.", result.stdout)
        self.assertNotIn("\x1b[", result.stdout)



class TerminalSafetyTests(unittest.TestCase):
    def watcher(self):
        watcher = rw.Watcher.__new__(rw.Watcher)
        watcher.style, watcher.width, watcher.timeline, watcher.focus = rw.Style(False), None, [], 0
        watcher.out = io.StringIO()
        return watcher

    def test_runner_text_cannot_write_terminal_escape_sequences(self):
        watcher = self.watcher()
        watcher.emit("runner\x1b[31m", "done\x1b]0;pwned-title\x07\x1b[2J\x1b]52;c;ZWNobyBoaQ==\x07 next\x9b31m"
                     " end\x1bP+q544e\x1b\\ \x1b(B\r\nline\x00", "", "", None)
        text = watcher.out.getvalue()
        for unsafe in ("\x1b", "\x07", "\x9b", "\x00", "pwned-title", "]52;", "[2J", "544e"):
            self.assertNotIn(unsafe, text)
        self.assertIn("runner", text)
        self.assertTrue(text.rstrip("\n").endswith("done next end line"), repr(text))

    def test_an_agent_label_cannot_start_or_overwrite_a_line(self):
        watcher = self.watcher()
        watcher.emit("agent\r\n12:00:00 03 forged\rX", "real message", "", "", None)
        text = watcher.out.getvalue()
        self.assertEqual(text.count("\n"), 1, repr(text))
        self.assertNotIn("\r", text)
        self.assertTrue(text.endswith("real message\n"), repr(text))



if __name__ == "__main__":
    unittest.main()
