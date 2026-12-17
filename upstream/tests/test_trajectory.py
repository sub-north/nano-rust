# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A run's trajectory (nanolize.trajectory), the page made of it (trajectory_site) and the command
(``nanolize trajectory``).

A trajectory is read from a run's saved records and from nothing else. Most tests here write those
records by hand, in the shapes the run page, the job tools and the runners write them (State), so
that each statement of the trajectory is held against a record whose content the test names:

- the journal becomes steps in its order: worker launches, rounds (reason, advice, the calls an
  answer chose, with their conditions) and calls (who chose each, what it ran on and made, what its
  artifacts say in a few fields), and a call that never ran keeps its receipt;
- every model session is found and belongs to a step: a controller's to its round, an author's and
  a test agent's to the call that was running, and an adapter's own record adds what it cost; the
  receipt of a session that a design taken again took over is no session;
- candidates and comparisons, the owner's questions, the host agent's part, the sums;
- what a trajectory never holds (a check's command or output, a file's content, an absolute path
  of the state, the repository or the home directory), and what ``public`` detail leaves out: also
  of the project's performance claims, which the job's result lists with the words they quote;
  and what ``public`` detail keeps as written: the words of the run's public records (among them
  the job's events and what the host agent reported), which may name files of the project;
- recording again keeps the events the job's public record no longer holds, and refuses to
  continue another run's file;
- recording changes no file of the state;
- what a page needs to show the run at a moment (trajectory_state): which capabilities a session
  works on, and the job's state of a moment kept as samples from one recording to the next.

RealJobTests then records a job that really ran (an offline author and a scripted controller, as
test_next_loop drives them) and holds the trajectory against the job's own journal, its ledger and
the run page's reading of the same journal: a record whose shape a tool changes is noticed here.
It also holds the recorded function graph against the run page's graph of the same job, with the
times that place its plan, its baseline and each round's results, and what ``public`` detail keeps
of it.
"""
import hashlib
import io
import json
import os
import re
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import test_auto_repair as repair
import test_next_loop as loop

from nanolize import (design_sessions, leaf_test_design, performance_evidence, run_dashboard, run_flow, trajectory, trajectory_cli,
                      trajectory_site, trajectory_state)
from nanolize.cli import main as cli
from nanolize.job_tools import _operations, ledger, read_journal

JOB, DRAFT, RUN, REVIEW = "a" * 32, "d" * 32, "b" * 32, "c" * 32
DESIGNED, TAKEN_OVER = "design/round-1/core_1a2b", "design/call-2/round-1/core_1a2b"  # a designer's session, in two design calls
CONTROLLER, MAINLINE = "strategy:controller", "strategy:fixed"
SECRET = "SECRET-OUTPUT-OF-A-CHECK"
INSTRUCTIONS = "Write core.py from the contract.\nKeep the default for a missing key. </script><script>alert(1)</script>"
# The project's two performance claims as the job's comparison holds them: what the owner's setting says of each
# (where it stands in the project, the words it quotes, what is measured, how the project runs it, the GPUs its
# own statement names) and how it ended. The first was measured on a GPU; the designer declined the second.
CLAIMS = [
    {"id": "claim-1", "capability": "core", "device": "gpu", "kind": "statement", "status": "measured", "compared": True,
     "outcome": "passed", "criteria": 1, "claimed_gpus": 8,
     "source": {"file": "docs/speed.md", "line": 21, "quote": "It reads a million keys a second"},
     "measures": "Reading every key of a large mapping once.", "run": "python tools/read_keys.py --keys 1000000"},
    {"id": "claim-2", "capability": "core", "device": "cpu", "kind": "benchmark", "status": "not_measured",
     "reason": "designer_declined", "claimed_gpus": 2,
     "source": {"file": "benchmarks/startup.py", "line": 4, "quote": "def time_startup(self):"},
     "measures": "Starting with an empty configuration.", "run": "asv run --bench time_startup"}]
GPU_MODEL = "NVIDIA A100-SXM4-80GB"
HUGE = 10 ** 400  # an integer that a record may hold (it is valid JSON) and that no float holds
# What a run page shows to whoever opens it, in words. One of the job's events names files of the project, as
# the event of an author call does that lists the files its candidate does not hold; and the host agent says of
# the selection what it chose to say, here the scheduler's partition and what the claims are about.
FILES_EVENT = {"time": "2026-11-17T13:17:03+00:00", "phase": "refactoring", "codes": ["configuration_references_unresolved"],
               "message": "The original's test settings name files the candidate does not hold: pyproject.toml names "
                          "docs/usage.md, tools/report.py."}
HOST_SUMMARY = "Submitted. The checks run on partition batch; 2 performance claims (reading speed, startup) are measured."
# And where the job stood against delivery when a round was asked, with the tool's own two sentences: why nothing
# can be delivered, and what went stale.
ROUND_REASON = "Nothing can be delivered yet: the installation check names setup.cfg, which the candidate does not hold."
ROUND_STALE = "The installation was checked on candidate-1, and tools/install.py changed since."
CLAIM_WORDS = (*(word for claim in CLAIMS for word in (claim["source"]["file"], claim["source"]["quote"], claim["measures"],
                                                       claim["run"])), GPU_MODEL)


def measured_performance():
    """``result.performance`` of a delivered job that holds what its project declares (performance_evidence.public):
    the numbers of its comparison, the claims as the owner's pages show them (claim_rows) and the models of the
    GPUs a measurement ran on."""
    return {"status": "passed", "tolerance_percent": 20, "repetitions": 5, "benchmarks": 1, "criteria": 1, "scope": "declared",
            "claims": performance_evidence.claim_rows(CLAIMS), "gpu_models": [GPU_MODEL], "passed": 1, "slower": 0, "error": 0,
            "timed_out": 0, "inconclusive": 0, "widened": 0, "largest_slower_percent": None, "place": "slurm",
            "by_processor_time": 0, "capabilities": {"core": {"criteria": 1, "passed": 1, "slower": 0, "inconclusive": 0}},
            "not_criteria": {"total": 0, "by_reason": {}}, "leaves": {"measured": 1, "without_criteria": 0},
            "repairs": {"used": 0, "max": 2}, "rolled_back_optimizations": 0}


def at(minute, second=0):
    return "2026-11-17T13:%02d:%02d+00:00" % (minute, second)


def epoch(minute, second=0):
    return datetime.fromisoformat(at(minute, second)).timestamp()


def op(seq, tool, minute, seconds, outcome, *, caller=CONTROLLER, ref=None, status="ok", candidate=None, artifacts=(),
       params=None, result=None, second=0):
    """A tool's op line as job_tools writes it; ``artifacts``: ids, each of the kind its name begins with."""
    return {"kind": "op", "seq": seq, "session": 1, "id": "op-" + str(seq), "tool": tool, "caller": caller, "status": status,
            "outcome": outcome, "params": params or {}, "result": {"outcome": outcome, **(result or {})},
            "started_at": at(minute, second), "duration_seconds": seconds, "candidate": candidate,
            **({"ref": ref} if ref else {}),
            **({"artifacts": [{"id": name, "kind": name.rsplit("-", 1)[0], "sha256": "0" * 64} for name in artifacts]}
               if artifacts else {})}


def decision(seq, number, minute, seconds, calls, *, default="run_agent", reason="Because the comparison regressed.", **extra):
    """A controller round's decision line; ``calls``: (tool, params[, when]) of its answer."""
    chosen = [{"tool": call[0], "params": call[1], **({"when": call[2]} if len(call) > 2 else {})} for call in calls]
    return {"kind": "decision", "seq": seq, "session": 1, "tool": "controller", "caller": CONTROLLER, "status": "ok",
            "outcome": "applied", "time": at(minute), "result": {
                "round": number, "outcome": "applied", "calls": chosen, "dropped": [], "errors": [], "default": default,
                "advice": {"action": "behavior_repair", "candidate": "candidate-1", "reason": "retrying_failed_checks"},
                "reason": reason, "tokens": 1200, "cached_input_tokens": 700, "duration_seconds": seconds, **extra}}


class State:
    """A state directory with one run and its job, written by hand. The job froze, wrote a first
    implementation that regressed, repaired it and delivered with gaps; its controller asked its owner
    one question and flagged one check. Its design was taken again once, and the second call took
    the designer's session over."""

    def __init__(self, base, job_id=JOB):
        self.base = Path(base).resolve()
        self.state = self.base / "state"
        self.root = self.base / "repository"
        self.job_dir = self.state / "jobs" / "jobs" / job_id
        self.job_id = job_id
        (self.job_dir / "artifacts").mkdir(parents=True)
        self.root.mkdir(exist_ok=True)

    def write(self, name, value, directory=None):
        path = (directory or self.job_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def lines(self, name, rows):
        return self.write(name, "".join(json.dumps(row) + "\n" for row in rows))

    def config(self, **changes):
        value = {
            "job_id": self.job_id, "job_dir": str(self.job_dir), "root": str(self.root), "scratch": "/data/scratch/" + self.job_id,
            "owner_profile": "profile", "created_epoch": epoch(4), "mode": "rewrite", "branch": "codex/nanolize-" + self.job_id,
            "base_commit": "f" * 40, "retain_percent": 50, "size_target_policy": "advisory", "max_attempts": None,
            "max_optimization_attempts": 2, "job_timeout": 43200.0, "runner_timeout": 7200.0, "scope_policy": "explicit",
            "runner_argv": ["/usr/bin/python3", "-P", "-m", "nanolize.runners.claude_author", "--settings",
                            str(self.base / "settings.json"), "{worktree}"],
            "strategy": {"name": "controller", "max_rounds": 240, "owner_attends": True, "evidence_reuse": True,
                         "parallel": {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True},
                         "runner_argv": ["/opt/private/controller-agent", "--token", "TOKEN-OF-THE-OWNER"]},
            "check_executor": {"kind": "local", "workers": 4}, "execution_backend": {"kind": "local"},
            "candidate_checks": [], "installation_checks": [{"name": "install", "argv": ["pip", "install", "{repo}"]}],
            "prepare_checks": [], "selection": {"excluded": ["extra"], "retain_percent": 50.0},
            "manifest": {"capabilities": [{"id": "core"}, {"id": "extra"}],
                         "checks": [{"name": "core-contract", "argv": ["/usr/bin/python3", "-c", "PRIVATE COMMAND"]}]},
            "runtime": {"version": "1.0", "digest": "1" * 64}, **changes}
        self.write("config.json", value)
        return value

    def artifacts(self):
        home = str(Path.home())
        self.write("artifacts/baseline-1.json", {"status": "baseline_captured", "verification_status": "ready",
                                                 "checks": [{"name": "core-contract", "status": "passed", "stdout": SECRET}]})
        self.write("artifacts/agent-2.json", {
            "role": "implement", "mode": "initial", "status": "completed", "exit_code": 0, "seconds": 598.0, "attempt": 1,
            "source": "author", "instruction": INSTRUCTIONS,
            "changes": {"counts": {"added": 2, "modified": 0, "removed": 0}, "files": {"added": ["core.py", "helper.py"]}},
            "original_overlap": {"call": {"compared_lines": 40, "percent": 12}, "drafts": {"compared_lines": 40, "percent": 12},
                                 "limit_percent": 40, "function_limit_percent": 60}})
        for number, source in ((1, "author"), (2, "author")):
            self.write("artifacts/candidate-%d.json" % number, {
                "id": "candidate-%d" % number, "attempt": number, "commit": "%040d" % number, "contract": "initial",
                "archive": {"files": {"core.py": "0" * 64, "helper.py": "1" * 64}},
                "made": {"by": source, "mode": "initial" if number == 1 else "behavior_repair",
                         "reason": "Saved from " + str(self.job_dir) + "/authoring"}})
        check = lambda name, status: {"name": name, "status": status, "capabilities": ["core"], "scope": "retained",
                                      "baseline": {"stdout": SECRET}, "current": {"stderr": SECRET, "argv": ["PRIVATE COMMAND"]}}
        size = lambda tokens: {"total_tokens": tokens, "source_tokens": tokens, "configuration_tokens": 0, "baseline_tokens": 1000,
                               "target_tokens": 500, "target_percent": 50.0, "retained_percent": tokens / 10, "complete": True}
        self.write("artifacts/verification-3.json", {
            "status": "regressed", "verification_scope": "full", "budget_status": "met", "actual_size": size(480),
            "baseline_path": home + "/private/baseline.json", "tests": {"retained": 2, "retired": 0, "not_run": 0},
            "checks": [check("core-contract", "passed"), check("zero-is-kept", "regressed")]})
        self.write("artifacts/agent-4.json", {"role": "repair", "mode": "behavior_repair", "status": "completed", "exit_code": 0,
                                              "seconds": 120.0, "changes": {"counts": {"added": 0, "modified": 1, "removed": 0},
                                                                            "files": {"modified": ["core.py"]}}})
        self.write("artifacts/verification-5.json", {
            "status": "checks_passed", "verification_scope": "full", "budget_status": "unmet", "actual_size": size(520),
            "tests": {"retained": 2}, "checks": [check("core-contract", "passed"), check("zero-is-kept", "checks_passed")]})
        self.write("artifacts/delivery-6.json", {"reason": "Every check passes", "result": {"summary": "Delivered with gaps."},
                                                 "acceptance": {"outcome": "incomplete", "failed": False, "gaps": ["size_target_unmet"]}})

    def journal(self, extra=()):
        author = {"role": "implement", "scope": "scope-1", "instructions": INSTRUCTIONS}
        rows = [
            {"kind": "session", "seq": 1, "session": 1, "reason": "start", "time": at(4, 1)},
            op(2, "create_workspace", 4, 2, "created", caller=MAINLINE, second=2, result={"capabilities": 1, "retained_checks": 2}),
            op(3, "capture_baseline", 4, 60, "ready", caller=MAINLINE, second=5, artifacts=["baseline-1"]),
            op(4, "design_leaf_tests", 5, 30, "done", caller=MAINLINE, second=10),
            op(5, "seal_contract", 5, 1, "done", caller=MAINLINE, second=45),
            decision(6, 1, 7, 30, [("run_agent", author), ("save_candidate", {"reason": "First implementation"}),
                                   ("compare_behavior", {}),
                                   ("deliver", {"require": "succeeded"}, {"call": 3, "outcome": ["checks_passed"]})],
                     reason="Nothing is written yet, so I write the first implementation and compare it."),
            op(7, "run_agent", 7, 600, "completed", ref={"round": 1, "index": 0}, second=1, artifacts=["agent-2"], params=author,
               result={"role": "implement", "mode": "initial", "attempt": 1, "exit_code": 0}),
            op(8, "save_candidate", 17, 3, "done", ref={"round": 1, "index": 1}, second=2, artifacts=["candidate-1"],
               params={"reason": "First implementation"}, result={"candidate_id": "candidate-1", "attempt": 1}),
            op(9, "compare_behavior", 17, 40, "regressed", ref={"round": 1, "index": 2}, second=6, candidate="candidate-1",
               artifacts=["verification-3"], result={"scope": "full", "failed_checks": ["check-2"], "failed_checks_total": 1,
                                                     "failures": 1, "artifact": "verification-3"}),
            {"kind": "op", "seq": 10, "session": 1, "tool": "deliver", "caller": CONTROLLER, "status": "not_triggered",
             "outcome": "not_triggered", "params": {"require": "succeeded"}, "ref": {"round": 1, "index": 3},
             "result": {"reason": "Its condition was not met: call 3 ended regressed"}, "candidate": "candidate-1"},
            decision(11, 2, 19, 20, [("run_agent", {"role": "repair", "instructions": "Keep a stored zero."}),
                                     ("save_candidate", {"reason": "The repair"}), ("compare_behavior", {}),
                                     ("deliver", {"reason": "Every check passes"})]),
            op(12, "run_agent", 19, 120, "completed", ref={"round": 2, "index": 0}, second=1, candidate="candidate-1",
               artifacts=["agent-4"], params={"role": "repair", "instructions": "Keep a stored zero."},
               result={"role": "repair", "mode": "behavior_repair", "attempt": 2, "exit_code": 0}),
            op(13, "save_candidate", 21, 3, "done", ref={"round": 2, "index": 1}, second=2, candidate="candidate-1",
               artifacts=["candidate-2"], result={"candidate_id": "candidate-2", "attempt": 2}),
            op(14, "compare_behavior", 21, 40, "checks_passed", ref={"round": 2, "index": 2}, second=6, candidate="candidate-2",
               artifacts=["verification-5"], result={"scope": "full", "failed_checks": [], "failed_checks_total": 0, "failures": 0}),
            op(15, "deliver", 21, 5, "completed_with_gaps", ref={"round": 2, "index": 3}, second=50, candidate="candidate-2",
               artifacts=["delivery-6"], params={"reason": "Every check passes"},
               result={"candidate": "candidate-2", "gaps": ["size_target_unmet"], "failed": False}),
            *extra]
        self.lines("operations.jsonl", rows)
        return rows

    def sessions(self):
        usage = lambda tokens: {"input_tokens": tokens, "cached_input_tokens": tokens // 2, "output_tokens": tokens // 10,
                                "reasoning_output_tokens": 0, "total_tokens": tokens + tokens // 10, "observed_turns": 2,
                                "status": "complete"}
        record = lambda role, seconds, tokens: {"schema_version": 1, "role": role, "duration_seconds": seconds, "exit_code": 0,
                                                "status": "completed", "error": None, "usage": usage(tokens),
                                                "settings": {"model": None, "reasoning_effort": None, "sandbox": None},
                                                "result": {"reason": "PRIVATE ANSWER"}}
        self.write("controller/0001/run/run.json", record("controller", 30.0, 1000))
        self.write("controller/0002/run/run.json", record("controller", 20.0, 1000))
        self.write("controller/0001/workspace/context.json", {"acceptance": {
            "status": "completed_with_gaps", "best_reachable": True, "reason": ROUND_REASON,
            "gaps": [{"gap": "installation_not_passed", "failed": False, "closable": True, "stale": ROUND_STALE}]}})
        ran = record("test_designer", 20.0, 5000)
        designer = self.write(DESIGNED + "/runner/run.json", ran)
        os.utime(designer, (epoch(5, 35), epoch(5, 35)))  # it ended while design_leaf_tests ran (13:05:10 to 13:05:40)
        # The design was taken again, and its second call took that session over (design_sessions._taken): the
        # session's directory of that call holds the earlier receipt with no time and no usage of its own and with
        # where it came from, and no request, since none was sent.
        taken = self.write(TAKEN_OVER + "/runner/run.json", {
            **ran, "duration_seconds": 0.0,
            "usage": {**dict.fromkeys(ran["usage"], 0), "status": "complete", "source": None, "observed_turns": 0,
                      "reason": "taken_over"},
            "taken_over": {"from": str(self.job_dir / DESIGNED), "sha256": "5" * 64, "invocation_id": None,
                           "duration_seconds": 20.0, "usage": ran["usage"]}})
        os.utime(taken, (epoch(5, 38), epoch(5, 38)))
        self.lines("author-usage.jsonl", [
            {"time": at(17, 0), "workspace": "job", "duration_seconds": 598.0, "exit_code": 0, "status": "reported",
             "tokens": 90000, "input_tokens": 80000, "cached_input_tokens": 60000, "output_tokens": 10000},
            {"time": at(21, 0), "workspace": "job", "duration_seconds": 118.0, "exit_code": 0, "status": "reported",
             "tokens": 30000, "input_tokens": 27000, "output_tokens": 3000}])

    def records(self, events=None):
        self.write("public.json", {
            "job_id": self.job_id, "status": "completed_with_gaps", "phase": "completed", "branch": "codex/nanolize-" + self.job_id,
            "events": events if events is not None else [
                {"time": at(4), "phase": "queued", "message": "Selection accepted; waiting for an execution slot."},
                FILES_EVENT,
                {"time": at(21, 55), "phase": "completed", "message": "Delivered with gaps.", "codes": ["delivered"]}],
            "result": {"summary": "Delivered with gaps (size target unmet); no full preservation claim is made.",
                       "candidate": "candidate-2", "acceptance": {"outcome": "incomplete", "failed": False, "gaps": ["size_target_unmet"]},
                       "size": {"total_tokens": 520, "baseline_tokens": 1000, "target_tokens": 500, "retained_percent": 52.0},
                       "performance": measured_performance(), "export": {"path": str(self.root) + "-nanolized"}}})
        self.write("rewrite-progress.json", {"author_attempts": 2, "repair_attempts": 1, "optimization_attempts": 0, "run": {
            "candidate": "candidate-2", "selected": {"id": "candidate-2", "reason": "Every check passes", "by": "deliver"},
            "delivered": True}})
        self.write("budget.json", {"consumed_seconds": 900.0})
        self.write("clarifications.json", {"clarification-1": {
            "question": "Must a stored zero be returned as it is?", "answer": "Yes: only a missing key takes the default.",
            "asked_at": at(18), "answered_at": at(18, 30), "capabilities": ["core"], "evidence": ["verification-3"], "waiting": False}})
        self.write("flagged-checks.json", {"check-2": {"check": "check-2", "reason": "It pins an example only.",
                                                       "flagged_at": at(22), "evidence": ["verification-5"]}})

    def run(self, events=None):
        self.write("run.json", {
            "schema_version": 1, "run_id": RUN, "project": "tiny-config", "repository": str(self.root), "language": "zh-CN",
            "created_at": at(0), "review_id": REVIEW, "linked_epoch": epoch(3),
            "stages": {"discover": {"status": "done", "summary": "Mapped 2 capabilities.", "updated_at": at(3),
                                    "metrics": [{"label": "Capabilities", "value": "2"}],
                                    "steps": [{"id": "env", "status": "done", "label": "Python 3.11"}, {"id": "knowledge", "status": "skipped"}]},
                       "scope": {"status": "done", "summary": HOST_SUMMARY, "updated_at": at(4)}},
            "events": events if events is not None else [{"time": at(0), "stage": "discover", "status": "active", "message": "Preparing."}]},
            self.state / "runs" / RUN)
        self.write("owner.json", {"execution_state_root": str(self.state / "jobs"), "owner_profile": "profile"},
                   self.state / "reviews" / REVIEW)

    def all(self, **config):
        self.config(**config)
        self.artifacts()
        self.journal()
        self.sessions()
        self.records()
        self.run()
        return self


def files(root):
    """Every file under ``root`` with its content's digest and its times."""
    return {str(path): (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in sorted(Path(root).rglob("*")) if path.is_file()}


class Recorded(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.made = State(temporary.name).all()
        self.document = trajectory.record(state_root=self.made.state)
        self.steps = {step["id"]: step for step in self.document["steps"]}

    def calls(self, document=None):
        return [step for step in (document or self.document)["steps"] if step["kind"] == "call"]


class StepTests(Recorded):
    def test_the_journal_becomes_steps_in_its_order(self):
        steps = self.document["steps"]
        self.assertEqual([step["kind"] for step in steps],
                         ["session", *["call"] * 4, "round", *["call"] * 4, "round", *["call"] * 4])
        self.assertEqual([step["n"] for step in steps], list(range(1, 16)))
        self.assertEqual([step["tool"] for step in self.calls()],
                         ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract", "run_agent", "save_candidate",
                          "compare_behavior", "deliver", "run_agent", "save_candidate", "compare_behavior", "deliver"])
        document = json.loads(json.dumps(self.document))  # it is plain JSON
        self.assertEqual((document["kind"], document["schema_version"]), ("nanolize.trajectory", 1))
        self.assertEqual(document["project"], "tiny-config")
        self.assertTrue(document["recorder"]["complete"])
        self.assertEqual(document["recorder"]["snapshots"], 1)

    def test_a_call_says_who_chose_it_what_it_ran_on_and_what_it_made(self):
        freeze, compare, save = self.steps["op-3"], self.steps["op-9"], self.steps["op-8"]
        self.assertEqual((freeze["by"], freeze["stage"], freeze["actor"], freeze["round"]), ("policy", "freeze", "verifier", None))
        self.assertEqual((compare["by"], compare["round"], compare["index"], compare["stage"], compare["actor"]),
                         ("controller", 1, 2, "verify", "verifier"))
        self.assertEqual((compare["status"], compare["outcome"], compare["tone"], compare["candidate"]),
                         ("ok", "regressed", "bad", "candidate-1"))
        self.assertEqual((compare["started_at"], compare["seconds"], compare["ended_at"]), (at(17, 6), 40, at(17, 46)))
        self.assertEqual(save["made"], "candidate-1")
        self.assertEqual(save["artifacts"], [{"id": "candidate-1", "kind": "candidate"}])
        self.assertEqual(self.steps["op-7"]["params"]["instructions"], INSTRUCTIONS)  # as the journal keeps it
        self.assertEqual(compare["result"]["failed_checks"], ["check-2"])
        self.assertEqual(compare["detail"]["failed_checks_total"], 1)

    def test_a_call_that_never_ran_keeps_its_receipt_and_its_condition(self):
        [skipped] = [step for step in self.calls() if step["status"] == "not_triggered"]
        self.assertEqual((skipped["tool"], skipped["round"], skipped["index"], skipped["tone"], skipped["moves"]),
                         ("deliver", 1, 3, "warn", False))
        self.assertEqual(skipped["when"], {"call": 3, "outcome": ["checks_passed"]})
        self.assertIsNone(skipped.get("started_at"))
        self.assertIn("condition was not met", skipped["result"]["reason"])

    def test_a_round_keeps_its_reason_what_it_was_advised_and_the_calls_it_chose(self):
        first = self.steps["round-1"]
        self.assertEqual(first["reason"], "Nothing is written yet, so I write the first implementation and compare it.")
        self.assertEqual((first["round"], first["outcome"], first["default"], first["followed"]), (1, "applied", "run_agent", True))
        self.assertEqual(first["advice"]["action"], "behavior_repair")
        self.assertEqual((first["tokens"], first["cached_input_tokens"]), (1200, 700))
        # Its line is written when it has answered: it began its seconds before.
        self.assertEqual((first["started_at"], first["seconds"], first["ended_at"]), (at(6, 30), 30, at(7)))
        self.assertEqual([call["tool"] for call in first["calls"]], ["run_agent", "save_candidate", "compare_behavior", "deliver"])
        self.assertEqual(first["calls"][3]["when"], {"call": 3, "outcome": ["checks_passed"]})
        self.assertEqual(first["calls"][0]["params"]["scope"], "scope-1")
        # Where the job stood against delivery when the round was asked, from the round's own context.
        self.assertEqual(first["acceptance"]["status"], "completed_with_gaps")
        self.assertEqual([gap["gap"] for gap in first["acceptance"]["gaps"]], ["installation_not_passed"])
        self.assertNotIn("acceptance", self.steps["round-2"])

    def test_what_a_calls_artifacts_say_is_a_few_fields_of_each(self):
        compared = self.steps["op-9"]["records"]["verification-3"]
        self.assertEqual((compared["kind"], compared["scope"], compared["status"]), ("verification", "full", "regressed"))
        self.assertEqual(compared["checks"], {"total": 2, "passed": 1, "not_passed": 1, "retained": 2, "retired": 0, "not_run": 0})
        self.assertEqual(compared["not_passed"], [{"name": "zero-is-kept", "status": "regressed", "capabilities": ["core"]}])
        self.assertEqual((compared["size"]["total_tokens"], compared["size"]["target_tokens"]), (480, 500))
        author = self.steps["op-7"]["records"]["agent-2"]
        self.assertEqual((author["role"], author["mode"], author["changes"]), ("implement", "initial", {"added": 2, "modified": 0, "removed": 0}))
        self.assertEqual(author["files"], {"added": ["core.py", "helper.py"]})
        self.assertEqual(author["overlap"]["limit_percent"], 40)
        delivered = self.steps["op-15"]["records"]["delivery-6"]
        self.assertEqual((delivered["gaps"], delivered["failed"]), (["size_target_unmet"], False))
        self.assertEqual(self.steps["op-3"]["records"]["baseline-1"], {"kind": "baseline", "status": "baseline_captured",
                                                                       "verification_status": "ready", "checks": 1, "passed": 1})

    def test_the_path_through_the_stages_is_the_run_pages(self):
        visits = self.document["visits"]
        self.assertEqual([(visit["stage"], visit["lap"]) for visit in visits],
                         [("freeze", 0), ("rewrite", 0), ("verify", 0), ("rewrite", 1), ("verify", 1), ("deliver", 1)])
        self.assertEqual(visits[0]["steps"], ["session-1", "op-2", "op-3", "op-4", "op-5", "round-1"])
        self.assertEqual((visits[2]["started_at"], visits[2]["ended_at"]), (at(17, 6), at(19)))  # the comparison, then round 2
        self.assertEqual(self.steps["op-9"]["visit"], 2)

    def test_a_running_jobs_newest_round_shows_the_calls_that_wait(self):
        self.made.write("public.json", {"job_id": JOB, "status": "running", "phase": "controller", "events": []})
        self.made.journal(extra=[decision(16, 3, 23, 10, [("run_agent", {"role": "optimize"}), ("save_candidate", {})])])
        document = trajectory.record(job_dir=self.made.job_dir)
        waiting = [step for step in self.calls(document) if step["status"] == "pending"]
        self.assertEqual([(step["tool"], step["round"], step["index"], step["by"]) for step in waiting],
                         [("run_agent", 3, 0, "controller"), ("save_candidate", 3, 1, "controller")])
        self.assertFalse(document["recorder"]["complete"])
        self.assertIsNone(document["job"]["ended_at"])


class SessionTests(Recorded):
    def test_every_model_session_is_found_and_belongs_to_a_step(self):
        sessions = self.document["sessions"]
        self.assertEqual([(item["role"], item["step"]) for item in sessions],
                         [("test_designer", "op-4"), ("controller", "round-1"), ("author", "op-7"), ("controller", "round-2"),
                          ("author", "op-12")])
        self.assertEqual([item["id"] for item in sessions], ["s1", "s2", "s3", "s4", "s5"])
        controller, author, designer = sessions[1], sessions[2], sessions[0]
        # A round's session takes the round's clock; an author's line says when it ended; a role's record has no clock.
        self.assertEqual((controller["clock"], controller["started_at"], controller["ended_at"]), ("journal", at(6, 30), at(7)))
        self.assertEqual((author["clock"], author["started_at"], author["ended_at"], author["seconds"]), ("journal", at(7, 2), at(17), 598.0))
        self.assertEqual((designer["clock"], designer["seconds"]), ("file_time", 20.0))
        self.assertEqual(author["tokens"], {"total": 90000, "input": 80000, "cached_input": 60000, "output": 10000})
        self.assertEqual(controller["tokens"]["total"], 1100)
        self.assertEqual(self.steps["op-7"]["sessions"], ["s3"])
        self.assertEqual(self.steps["round-1"]["sessions"], ["s2"])
        self.assertNotIn("PRIVATE ANSWER", json.dumps(self.document))  # a call record's answer is no part of it

    def test_the_sums_are_by_role_and_a_cost_is_only_what_was_reported(self):
        totals = self.document["totals"]
        roles = totals["sessions"]["by_role"]
        self.assertEqual({role: row["sessions"] for role, row in roles.items()}, {"test_designer": 1, "controller": 2, "author": 2})
        self.assertEqual(roles["author"]["tokens"], 120000)
        self.assertEqual(roles["author"]["seconds"], 716.0)
        self.assertEqual(totals["sessions"]["tokens"], 120000 + 2200 + 5500)
        self.assertIsNone(totals["sessions"]["cost_usd"])  # no runner reported one: that is no cost of zero
        self.assertEqual((totals["rounds"]["recorded"], totals["rounds"]["applied"], totals["rounds"]["tokens"]), (2, 2, 2400))
        self.assertEqual(totals["calls"]["by_status"], {"ok": 11, "not_triggered": 1})
        self.assertEqual((totals["candidates"], totals["comparisons"]), (2, {"recorded": 2, "full": 2}))
        self.assertEqual((totals["started_at"], totals["ended_at"], totals["wall_seconds"], totals["active_seconds"]),
                         (at(4), at(21, 55), 1075.0, 900.0))
        self.assertEqual(totals["size"]["total_tokens"], 520)  # of the newest full comparison
        self.assertEqual(totals["author"], {"author_attempts": 2, "repair_attempts": 1, "optimization_attempts": 0})

    def adapter(self, name, kind, workspace, started, seconds, cost, role=None):
        """A Claude Code adapter's own record of one call, in the directory the job's author command names."""
        records = self.made.base / "claude-records"
        self.made.write("metadata.json", {"cli": "claude", "adapter": kind, "role": role, "workspace": str(workspace),
                                          "model": "claude-fable-5-2", "effort": "high", "sandbox": "bwrap", "started": started},
                        records / name)
        self.made.write("result.json", {"exit_code": 0, "seconds": seconds, "model": "claude-fable-5-2", "turns": 12,
                                        "usage": {"input_tokens": 80000, "output_tokens": 10000, "cached_input_tokens": 60000},
                                        "usage_complete": True, "cost_usd": cost, "cost_complete": cost is not None,
                                        "sessions": [{"attempt": 1, "cost_usd": cost}]}, records / name)
        return records

    def test_the_receipt_of_a_session_that_a_design_taken_again_took_over_is_no_session(self):
        job = self.made.job_dir
        receipt = job / TAKEN_OVER / "runner" / "run.json"
        # The receipt is the one a design that is taken again writes for the session it takes over.
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            session.mkdir()
            written = design_sessions._taken(job / DESIGNED, session, design_sessions.DESIGNER, {}, "5" * 64)
            self.assertEqual(json.loads(receipt.read_text()), json.loads((session / "runner" / "run.json").read_text()))
            self.assertEqual(sorted(path.name for path in (session / "runner").iterdir()), ["run.json"])
        self.assertEqual((written["duration_seconds"], written["usage"]["total_tokens"], written["status"]), (0.0, 0, "completed"))
        # No model ran for it: the designer's one session is the one of the first call, in the list and in the sums.
        designers = [item for item in self.document["sessions"] if item["role"] == "test_designer"]
        self.assertEqual([(item["where"], item["seconds"], item["tokens"]["total"]) for item in designers],
                         [(DESIGNED + "/runner", 20.0, 5500)])
        totals = self.document["totals"]["sessions"]
        self.assertEqual((totals["recorded"], totals["by_role"]["test_designer"]["sessions"]), (5, 1))
        self.assertEqual(self.document["sources"]["call records"], "4 read, 1 taken over")
        # Every session that ran reported its cost: the receipt that was taken over does not make the cost a lower bound.
        records = self.adapter("one", "author", job / "authoring", epoch(7, 2), 598.0, 17.03)
        self.adapter("two", "author", job / "authoring", epoch(19, 2), 118.0, 2.5)
        self.adapter("three", "controller", job / "controller" / "0001" / "workspace", epoch(6, 30), 30.0, 0.59, role="controller")
        self.adapter("four", "controller", job / "controller" / "0002" / "workspace", epoch(18, 40), 20.0, 0.4, role="controller")
        self.adapter("five", "role", job / DESIGNED / "workspace", epoch(5, 15), 20.0, 1.25, role="test_designer")
        priced = trajectory.record(job_dir=job, call_records=[records])
        self.assertEqual([item.get("cost_usd") for item in priced["sessions"]], [1.25, 0.59, 17.03, 0.4, 2.5])
        self.assertEqual((priced["totals"]["sessions"]["cost_usd"], priced["totals"]["sessions"]["cost_complete"]), (21.77, True))
        self.assertIn("$21.77 reported\n", trajectory.summary(priced) + "\n")  # and not "(a lower bound)"
        # The trajectory is what it is without the receipt, but for what its sources say was read.
        receipt.unlink()
        without = trajectory.record(job_dir=job, call_records=[records])
        self.assertEqual(without["sources"]["call records"], "3 read")
        for part in ("sessions", "totals", "steps"):
            self.assertEqual(without[part], priced[part], part)
        # Only a receipt that says where it was taken over from is none: any other record of a role is a session.
        self.made.write(TAKEN_OVER + "/runner/run.json", {**json.loads((job / DESIGNED / "runner" / "run.json").read_text()),
                                                           "taken_over": None})
        again = trajectory.record(job_dir=job)
        self.assertEqual((again["totals"]["sessions"]["by_role"]["test_designer"]["sessions"], again["sources"]["call records"]),
                         (2, "4 read"))

    def test_a_finishing_sessions_and_a_reviewers_receipt_that_were_taken_over_are_no_sessions_either(self):
        job = self.made.job_dir
        ran = json.loads((job / DESIGNED / "runner" / "run.json").read_text())
        # The first call also ran a finishing session for the designer's drafts and a reviewer.
        self.made.write(DESIGNED + "/finish/runner/run.json", {**ran, "duration_seconds": 12.0})
        self.made.write("design/review/1/runner/run.json", {**ran, "role": "test_reviewer", "duration_seconds": 9.0})
        # The call that was taken again took both over, as the design writes it, and ran one session of its own. A third
        # call took the designer's session over once more: from the first call, since a receipt taken over is no source.
        for place, call, role in ((DESIGNED + "/finish", 2, design_sessions.DESIGNER), ("design/review/1", 2, "test_reviewer"),
                                  (DESIGNED, 3, design_sessions.DESIGNER)):
            session = job / place.replace("design/", "design/call-%d/" % call, 1)
            session.mkdir(parents=True)
            self.assertEqual(design_sessions._taken(job / place, session, role, {}, "6" * 64)["taken_over"]["from"], str(job / place))
        (job / "design" / "call-4").mkdir()
        self.assertIsNone(design_sessions._taken(job / TAKEN_OVER, job / "design" / "call-4", design_sessions.DESIGNER, {}, "6" * 64))
        self.made.write("design/call-2/round-2/core_1a2b/runner/run.json", {**ran, "duration_seconds": 15.0})
        document = trajectory.record(job_dir=job)
        # The sessions that ran, each once: three of the first call and the one the retaken call ran.
        self.assertEqual(sorted((item["role"], item["where"], item["seconds"]) for item in document["sessions"]
                                if item["role"].startswith("test_")),
                         [("test_designer", "design/call-2/round-2/core_1a2b/runner", 15.0), ("test_designer", DESIGNED + "/finish/runner", 12.0),
                          ("test_designer", DESIGNED + "/runner", 20.0), ("test_reviewer", "design/review/1/runner", 9.0)])
        roles = document["totals"]["sessions"]["by_role"]
        self.assertEqual([(roles[role]["sessions"], roles[role]["seconds"], roles[role]["tokens"]) for role in ("test_designer", "test_reviewer")],
                         [(3, 47.0, 16500), (1, 9.0, 5500)])
        self.assertEqual(document["sources"]["call records"], "10 read, 4 taken over")  # six sessions' records and four receipts

    def test_an_adapters_own_record_adds_what_a_session_cost(self):
        adapter = self.adapter
        records = self.made.base / "claude-records"
        job = self.made.job_dir
        adapter("one", "author", job / "authoring", epoch(7, 2), 598.0, 17.03)
        adapter("two", "author", job / "authoring", epoch(19, 2), 118.0, 2.5)
        adapter("three", "controller", job / "controller" / "0001" / "workspace", epoch(6, 30), 30.0, 0.59, role="controller")
        adapter("other", "author", self.made.base / "another-job" / "authoring", epoch(7, 2), 598.0, 99.0)  # not this job's
        # The job's author command names its settings file, whose record_dir is read without being named again.
        self.made.write("settings.json", {"record_dir": str(records)}, self.made.base)
        document = trajectory.record(job_dir=job)
        costs = {item["step"]: item.get("cost_usd") for item in document["sessions"]}
        self.assertEqual(costs, {"op-4": None, "round-1": 0.59, "op-7": 17.03, "round-2": None, "op-12": 2.5})
        self.assertEqual(len(document["sessions"]), 5)  # each record was joined to its session, none added
        author = next(item for item in document["sessions"] if item["step"] == "op-7")
        self.assertEqual((author["model"], author["effort"], author["sandbox"], author["turns"]), ("claude-fable-5-2", "high", "bwrap", 12))
        totals = document["totals"]["sessions"]
        self.assertEqual((totals["cost_usd"], totals["cost_complete"]), (20.12, False))  # two sessions reported none
        self.assertEqual(totals["by_role"]["author"]["cost_usd"], 19.53)
        self.assertEqual(document["sources"]["adapter records"], "3 of this job in 1 directories")
        self.assertEqual(trajectory.record(job_dir=job, call_records=[records])["totals"]["sessions"]["cost_usd"], 20.12)


class LedgerTests(Recorded):
    def test_candidates_say_how_each_was_made_and_which_comparisons_ran_on_it(self):
        first, second = self.document["candidates"]
        self.assertEqual((first["id"], first["step"], first["saved_at"], first["files"]), ("candidate-1", "op-8", at(17, 5), 2))
        self.assertEqual((first["made"]["by"], first["made"]["mode"], first["comparisons"]), ("author", "initial", ["verification-3"]))
        self.assertEqual((first["current"], first["selected"], first["delivered"]), (False, False, False))
        self.assertEqual((second["current"], second["selected"], second["delivered"], second["comparisons"]),
                         (True, True, True, ["verification-5"]))
        self.assertEqual(second["commit"], "000000000000")

    def test_comparisons_say_what_each_found(self):
        first, second = self.document["comparisons"]
        self.assertEqual((first["id"], first["step"], first["candidate"], first["scope"], first["outcome"]),
                         ("verification-3", "op-9", "candidate-1", "full", "regressed"))
        self.assertEqual((first["checks"]["passed"], first["checks"]["total"], first["size"]["total_tokens"]), (1, 2, 480))
        self.assertEqual((second["outcome"], second["checks"]["passed"], second["budget_status"]), ("checks_passed", 2, "unmet"))
        self.assertEqual((first["not_passed"][0]["name"], second["not_passed"]), ("zero-is-kept", []))

    def test_a_comparison_over_the_general_bound_of_records_is_read(self):
        # detectron2, a full run: two of its comparisons were 34 MB, over the 32 MiB a record is read with, and the
        # trajectory left them out: its tiles showed an earlier comparison's 127 of 268 checks as the last.
        from nanolize import records
        path = self.made.job_dir / "artifacts" / "verification-5.json"
        self.made.write("artifacts/verification-5.json", {**json.loads(path.read_text()), "padding": "x" * records.MAX_RECORD_BYTES})
        with self.assertRaises(records.RecordTooLarge):
            records.read_json(path)
        document = trajectory.record(state_root=self.made.state)
        self.assertEqual(document["comparisons"], self.document["comparisons"])
        self.assertEqual(document["totals"]["size"], self.document["totals"]["size"])

    def test_a_comparison_too_large_to_read_is_told_from_its_calls_line_and_stays_the_last(self):
        # Over the bound a comparison is read with, the record is not read at all. The comparison stays in the
        # trajectory, at its place, with what the journal's line of its call says of it, and says that its record
        # was too large: the comparison before it is not taken for the last one.
        path = self.made.job_dir / "artifacts" / "verification-5.json"
        self.made.write("artifacts/verification-5.json", {**json.loads(path.read_text()), "padding": "x" * 4000})
        size = path.stat().st_size
        with unittest.mock.patch.object(trajectory, "MAX_COMPARISON_BYTES", size - 1), \
                unittest.mock.patch.object(run_dashboard, "MAX_COMPARISON_BYTES", size - 1):
            document = trajectory.record(state_root=self.made.state)
        first, second = document["comparisons"]
        self.assertEqual(first, self.document["comparisons"][0])
        self.assertEqual(second, {"id": "verification-5", "step": "op-14", "at": at(21, 6), "seconds": 40, "candidate": "candidate-2",
                                  "outcome": "checks_passed", "scope": "full", "status": "checks_passed",
                                  "unreadable": {"reason": "too_large", "bytes": size}})
        self.assertEqual(document["candidates"][1]["comparisons"], ["verification-5"])
        # The sums count it, and say no size rather than the first comparison's (this line of the journal has none).
        self.assertEqual((document["totals"]["comparisons"], document["totals"]["size"]), ({"recorded": 2, "full": 2}, {}))
        self.assertEqual(self.document["totals"]["size"]["total_tokens"], 520)
        self.assertEqual(document["sources"]["artifacts/verification-5.json"],
                         "too large to read (%d bytes): the comparison is as its call's line tells it" % size)
        # The run page's reading of the candidates is there too: whether the second is accepted is not known.
        self.assertEqual(document["sources"]["candidate evidence"], "as the run page counts it")
        self.assertEqual([row["accepted"] for row in document["candidates"]], [self.document["candidates"][0]["accepted"], None])
        # A controller job's line also holds the size the comparison measured.
        told = trajectory._unread_comparison({"scope": "targeted", "outcome": "regressed", "size": {
            "total_tokens": 520, "target_tokens": 500, "baseline_tokens": 1000, "retained_percent": 52.0, "complete": True,
            "status": "unmet"}})(size)
        self.assertEqual(told, {"unreadable": {"reason": "too_large", "bytes": size}, "scope": "targeted", "status": "regressed",
                                "budget_status": "unmet", "size": {"total_tokens": 520, "target_tokens": 500, "baseline_tokens": 1000,
                                                                   "retained_percent": 52.0, "complete": True}})

    def test_the_owners_part_and_the_host_agents_part(self):
        owner = self.document["owner"]
        [question] = owner["questions"]
        self.assertEqual((question["id"], question["question"], question["answer"], question["answered"]),
                         ("clarification-1", "Must a stored zero be returned as it is?", "Yes: only a missing key takes the default.", True))
        self.assertEqual((question["asked_at"], question["answered_at"], question["evidence"]), (at(18), at(18, 30), ["verification-3"]))
        self.assertEqual([(flag["check"], flag["reason"]) for flag in owner["flagged_checks"]], [("check-2", "It pins an example only.")])
        self.assertEqual(owner["unknowns"], [])
        run = self.document["run"]
        self.assertEqual((run["run_id"], run["project"], run["language"], run["created_at"]), (RUN, "tiny-config", "zh-CN", at(0)))
        self.assertEqual(run["stages"]["discover"]["steps"], [{"id": "env", "label": "Python 3.11", "status": "done"},
                                                              {"id": "knowledge", "status": "skipped"}])
        self.assertEqual(run["stages"]["discover"]["metrics"], [{"label": "Capabilities", "value": "2"}])
        self.assertEqual(run["stages"]["scope"]["status"], "done")

    def test_the_job_and_its_settings_are_numbers_switches_and_names(self):
        job = self.document["job"]
        self.assertEqual((job["job_id"], job["status"], job["strategy"], job["created_at"], job["ended_at"]),
                         (JOB, "completed_with_gaps", "controller", at(4), at(21, 55)))
        settings = job["settings"]
        self.assertEqual(settings["strategy"]["parallel"], {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True})
        self.assertEqual(settings["runners"], {"author": "nanolize.runners.claude_author", "controller": "custom"})
        self.assertEqual(settings["checks"], {"behavior": 1, "delivery": 0, "installation": 1, "preparation": 0})
        self.assertEqual(settings["capabilities"], {"declared": 2, "excluded": 1})
        self.assertEqual((settings["retain_percent"], settings["runtime"]), (50, "1.0"))
        self.assertNotIn("runtime_history", settings)  # only a job that ran on more than one code has it
        self.assertEqual(job["result"]["candidate"], "candidate-2")
        self.assertEqual(self.document["catalog"]["tools"]["compare_behavior"]["title"], "Compare with the original")
        self.assertEqual([stage["id"] for stage in self.document["catalog"]["stages"]],
                         ["discover", "scope", "freeze", "rewrite", "verify", "deliver"])

    def test_a_job_its_owner_took_onto_other_code_names_the_codes_it_ran_on_before(self):
        settings = trajectory._settings({"runtime": {"version": "0.8.1", "digest": "b" * 64, "history": [
            {"version": "0.8.0", "digest": "a" * 64, "left": "2026-11-28T17:40:00+00:00"},
            {"version": "0.8.2", "digest": "c" * 64, "left": "2026-11-28T18:40:00+00:00", "started": False}]}})
        self.assertEqual((settings["runtime"], settings["runtime_history"]),
                         ("0.8.1", [{"version": "0.8.0", "digest": "a" * 12, "left": "2026-11-28T17:40:00+00:00"},
                                    {"version": "0.8.2", "digest": "c" * 12, "left": "2026-11-28T18:40:00+00:00", "started": False}]))


class PrivacyTests(Recorded):
    def test_no_command_output_environment_or_path_of_the_owner_is_in_a_trajectory(self):
        text = json.dumps(self.document)
        for private in (SECRET, "PRIVATE COMMAND", "TOKEN-OF-THE-OWNER", "/opt/private", str(self.made.base), str(Path.home()),
                        "/data/scratch"):
            self.assertNotIn(private, text, private)
        # A path a record names is written with what it stands for.
        self.assertEqual(self.document["candidates"][0]["made"]["reason"], "Saved from <job>/authoring")
        self.assertEqual(self.document["job"]["result"]["export"]["path"], "<repository>-nanolized")
        self.assertEqual(self.document["sources"]["operations.jsonl"], "15 lines")
        self.assertEqual({name for name, state in self.document["sources"].items() if state in ("missing", "unreadable")}, set())
        # This job's records hold no plan: it has no function graph, which is its state and no record that is missing.
        self.assertEqual((self.document["sources"]["function graph"], "graph" in self.document), ("no plan yet", False))

    def test_public_detail_keeps_the_words_of_the_runs_public_records_as_they_were_written(self):
        # The run page's record and the job's public record are what a run page shows to whoever opens it. Public
        # detail keeps their words as written, also where they name files of the project or the scheduler's
        # partition; it is of the owner's records that it keeps ids, enums, counts and times.
        public = trajectory.record(state_root=self.made.state, detail="public")
        self.assertEqual((public["events"], public["run"]), (self.document["events"], self.document["run"]))
        self.assertIn(FILES_EVENT, public["events"])
        self.assertEqual(public["run"]["stages"]["scope"]["summary"], HOST_SUMMARY)
        page = trajectory_site.render([public])
        for word in ("docs/usage.md", "tools/report.py", "partition batch", "reading speed", "Mapped 2 capabilities.", "Python 3.11",
                     "Preparing.", "Delivered with gaps (size target unmet)", "codex/nanolize-" + JOB, "setup.cfg", "tools/install.py"):
            self.assertIn(word, json.dumps(public), word)
            self.assertIn(word, page, word)
        # Where the job stood against delivery when a round was asked, with the tool's two sentences (the run page
        # shows them): 300 characters of each. The controller's own reason for the round is the owner's.
        rounds = {step["id"]: step for step in public["steps"] if step["kind"] == "round"}
        stood = rounds["round-1"]["acceptance"]
        self.assertEqual((stood["reason"], stood["gaps"][0]["stale"]), (ROUND_REASON, ROUND_STALE))
        self.assertEqual(stood, self.steps["round-1"]["acceptance"])
        self.assertNotIn("reason", rounds["round-1"])
        self.made.write("controller/0002/workspace/context.json", {"acceptance": {"status": "blocked", "reason": "r" * 400, "gaps": [
            {"gap": "candidate_evidence_stale", "failed": True, "closable": True, "stale": "s" * 400}]}})
        stood = [step for step in trajectory.record(state_root=self.made.state, detail="public")["steps"]
                 if step["id"] == "round-2"][0]["acceptance"]
        self.assertEqual((stood["reason"], stood["gaps"][0]["stale"]), ("r" * 300, "s" * 300))
        # What the controller left for its owner: each text's first 300 characters, and never an answer.
        [question], [flag] = public["owner"]["questions"], public["owner"]["flagged_checks"]
        self.assertEqual((question["question"], "answer" in question, flag["reason"]),
                         ("Must a stored zero be returned as it is?", False, "It pins an example only."))
        # An event may name the very file a performance claim stands in: the files a candidate does not hold are
        # listed by name. The event stays as it was written, and the claim still says nothing of where it stands.
        stands = CLAIMS[0]["source"]["file"]
        named = {**FILES_EVENT, "message": "pyproject.toml names " + stands + "."}
        self.made.records(events=[named])
        again = trajectory.record(state_root=self.made.state, detail="public")
        self.assertEqual(again["events"], [named])
        self.assertEqual(json.dumps(again).count(stands), 1)
        self.assertEqual(again["job"]["result"]["performance"]["claims"], performance_evidence.claim_outcomes(CLAIMS))
        # The job's record in words beside its events: an error (its first 300 characters), why it waits where the
        # record says it, and the names the record gives.
        record = json.loads((self.made.job_dir / "public.json").read_text())
        said = "The check runner could not read tests/conftest.py. " + "x" * 300
        waits = {"waits_for": "check_executor_unavailable", "message": "Partition batch lets no job run that long."}
        self.made.write("public.json", {**record, "status": "paused", "phase": "paused", "error": said, "pause": waits,
                                        "failed_checks": ["check-2"], "failed_capabilities": ["core"]})
        paused = trajectory.record(state_root=self.made.state, detail="public")["job"]
        self.assertEqual((paused["error"], paused["pause"], paused["failed_checks"], paused["failed_capabilities"], paused["phase"]),
                         (said[:300] + "\n[… 51 more characters]", waits, ["check-2"], ["core"], "paused"))
        self.assertEqual(trajectory.record(state_root=self.made.state)["job"]["error"], said)

    def test_public_detail_holds_of_the_owners_records_ids_enums_counts_and_times_only(self):
        public = trajectory.record(state_root=self.made.state, detail="public")
        text = json.dumps(public)
        for private in ("Nothing is written yet", "Write core.py", "Keep a stored zero", "helper.py", "zero-is-kept",
                        "Yes: only a missing key", "First implementation", "core_1a2b", "Every check passes", "Saved from",
                        *CLAIM_WORDS):
            self.assertNotIn(private, text, private)
        self.assertEqual(public["candidates"][0]["made"], {"by": "author", "mode": "initial", "restored_from": None})
        # The owner's next recording, in the same process, still has every word: a summary is never changed in place.
        again = trajectory.record(state_root=self.made.state)
        self.assertEqual(again["candidates"][0]["made"]["reason"], "Saved from <job>/authoring")
        self.assertEqual(again["steps"][7]["records"]["candidate-1"]["made"]["reason"], "Saved from <job>/authoring")
        self.assertEqual(again["steps"], self.document["steps"])
        steps = {step["id"]: step for step in public["steps"]}
        self.assertNotIn("params", steps["op-7"])
        self.assertNotIn("result", steps["op-9"])
        self.assertEqual(steps["op-7"]["detail"], {"role": "implement", "scope": "scope-1", "mode": "initial", "attempt": 1, "exit_code": 0})
        self.assertEqual(steps["round-1"]["calls"][0], {"tool": "run_agent", "detail": {"role": "implement", "scope": "scope-1"}})
        self.assertNotIn("reason", steps["round-1"])
        self.assertEqual(steps["round-1"]["errors"], 0)
        self.assertEqual(steps["op-9"]["records"]["verification-3"]["checks"]["not_passed"], 1)  # counted, not named
        self.assertNotIn("not_passed", [key for key in steps["op-9"]["records"]["verification-3"] if key != "checks"])
        self.assertEqual(steps["op-7"]["records"]["agent-2"]["changes"], {"added": 2, "modified": 0, "removed": 0})
        self.assertEqual([item["where"] for item in public["sessions"] if item["role"] == "test_designer"], ["design"])
        [question] = public["owner"]["questions"]
        self.assertNotIn("answer", question)
        self.assertEqual(public["recorder"]["detail"], "public")
        # What stays is what the run page shows: the tools, their outcomes and times, the numbers.
        self.assertEqual([step["id"] for step in public["steps"]], [step["id"] for step in self.document["steps"]])
        self.assertEqual(public["totals"], self.document["totals"])

    def test_public_detail_keeps_how_each_performance_claim_ended_and_no_word_of_it(self):
        # The job's result lists the project's performance claims as its owner's pages show them: each with the file and
        # the line it stands at, the words it quotes, what is measured and the project's own command, and beside them
        # the model of the GPU. Owner detail has the result as the job wrote it, and so has its page.
        measured = self.document["job"]["result"]["performance"]
        self.assertEqual(measured, measured_performance())
        self.assertEqual([sorted(claim["source"]) for claim in measured["claims"]], [["file", "line", "quote"]] * 2)
        self.assertEqual([claim["claimed_gpus"] for claim in measured["claims"]], [8, 2])
        owners = trajectory_site.render([self.document])
        for word in CLAIM_WORDS:
            self.assertIn(word, json.dumps(self.document), word)
            self.assertIn(word, owners, word)
        # Public detail keeps of each claim its id, capability and device, how it ended and with how many GPUs
        # (performance_evidence.claim_outcomes): ids, enums and counts.
        public = trajectory.record(state_root=self.made.state, detail="public")
        kept = public["job"]["result"]["performance"]
        self.assertEqual(kept["claims"], [
            {"id": "claim-1", "device": "gpu", "status": "measured", "compared": True, "gpus": 1, "outcome": "passed",
             "capability": "core"},
            {"id": "claim-2", "device": "cpu", "status": "not_measured", "gpus": 0, "reason": "designer_declined",
             "capability": "core"}])
        self.assertEqual(kept["claims"], performance_evidence.claim_outcomes(CLAIMS))
        self.assertNotIn("gpu_models", kept)
        # Every other number of the measurement and every other key of the result are as the job wrote them.
        self.assertEqual({key: value for key, value in kept.items() if key != "claims"},
                         {key: value for key, value in measured.items() if key not in ("claims", "gpu_models")})
        rest = lambda document: {key: value for key, value in document["job"]["result"].items() if key != "performance"}
        self.assertEqual(rest(public), rest(self.document))
        # Neither the document nor the page `nanolize trajectory site` writes of it holds a word of a claim.
        page = self.made.base / "pages" / "public.html"
        trajectory_site.build([public], page)
        written = page.read_text(encoding="utf-8")
        self.assertEqual(trajectory_site.held(written)["trajectories"], [public])
        for word in CLAIM_WORDS:
            self.assertNotIn(word, json.dumps(public), word)
            self.assertNotIn(word, written, word)
        # The job's record is read, not changed: the owner's next recording, in the same process, has every word.
        self.assertEqual(trajectory.record(state_root=self.made.state)["job"]["result"], self.document["job"]["result"])

    def test_public_detail_keeps_of_a_results_performance_what_is_listed_and_nothing_else(self):
        job, record = self.made.job_dir, json.loads((self.made.job_dir / "public.json").read_text())

        def results(measured):
            """The job's result with ``measured`` as its performance (None: without one), at either detail."""
            record["result"] = {key: value for key, value in record["result"].items() if key != "performance"}
            if measured is not None:
                record["result"]["performance"] = measured
            self.made.write("public.json", record)
            return [trajectory.record(job_dir=job, detail=detail)["job"]["result"] for detail in ("owner", "public")]
        # A job without performance acceptance, one that measures its leaves (it lists no claim) and one whose project
        # declares nothing: the result is the one the job wrote.
        for measured in (None, {"status": "passed", "scope": "leaves", "passed": 3,
                                "capabilities": {"core": {"criteria": 3, "passed": 3, "slower": 0, "inconclusive": 0}}},
                         {"status": "not_declared", "scope": "declared", "claims": []}):
            owner, public = results(measured)
            self.assertEqual(public, owner, measured)
            self.assertEqual(owner.get("performance"), measured)
        # What is kept is listed (main's own view of such a record, performance_evidence.public_view), so what another
        # writer put there is not public by itself: a key the view does not know, words where an enum or a number
        # belongs, claims that are no list, the models of the GPUs under their own name or another.
        words = "WORDS OF ANOTHER WRITER"
        owner, public = results({"status": "passed", "passed": 2, "note": words, "node": {"gpu": [GPU_MODEL]}, "reason": words,
                                 "place": words, "scope": words, "benchmarks": words, "claims": {"claim-1": words},
                                 "capabilities": {"core": {"criteria": words}, words: {"criteria": 1}},
                                 "not_criteria": {"total": 1, "by_reason": {words: 1}}, "gpu_models": [GPU_MODEL]})
        self.assertEqual((owner["performance"]["note"], owner["performance"]["gpu_models"]), (words, [GPU_MODEL]))
        self.assertEqual(public["performance"], {"status": "passed", "passed": 2, "capabilities": {},
                                                 "not_criteria": {"total": 1, "by_reason": {}}})
        # A performance that is no such record leaves a public result without one, as a job without the switch has it:
        # no object, no status or one the view does not know, and a number no float holds, on which main's view raises.
        for measured in ("no record of a measurement", [words], {"status": words}, {"passed": 2},
                         {**measured_performance(), "tolerance_percent": HUGE}, {"status": "passed", "largest_slower_percent": HUGE}):
            owner, public = results(measured)
            self.assertEqual(owner["performance"], measured)
            self.assertEqual(public, {key: value for key, value in owner.items() if key != "performance"}, measured)
        # A row that has no claim's id and status is no claim: nothing of it is kept, whatever it holds. Of a claim the
        # keys of a tool's answer are kept, each only as an id, an enum or a count.
        rows = ["WORDS IN PLACE OF A ROW", {"id": "claim-9", "note": "WORDS WITHOUT A STATUS"},
                {"id": "Not an id", "status": "measured", "source": {"quote": "WORDS UNDER NO ID"}},
                {"id": "claim-3", "status": "measured", "outcome": "WORDS FOR AN OUTCOME", "reason": "Words for a reason",
                 "capability": "core", "device": "WORDS FOR A DEVICE"},
                {"id": "claim-4", "status": "measured", "compared": False, "uncompared": "no_gpu_available", "device": "gpu",
                 "capability": "core", "kind": "statement", "criteria": 2, "claimed_gpus": 4, "measures": words, "run": words,
                 "source": {"file": "docs/speed.md", "line": 30, "quote": words}}]
        owner, public = results({"status": "passed", "claims": rows})
        self.assertEqual(owner["performance"]["claims"], rows)
        self.assertEqual(public["performance"]["claims"], [
            {"id": "claim-3", "device": "cpu", "status": "measured", "compared": False, "gpus": 0, "capability": "core"},
            {"id": "claim-4", "device": "gpu", "status": "measured", "compared": False, "gpus": 0, "uncompared": "no_gpu_available",
             "capability": "core"}])
        # Nine keys in all: a claim that was compared has its outcome, one that was not measured its reason, one that
        # was measured and left out of the comparison says why.
        self.assertEqual(sorted({key for claim in (*performance_evidence.claim_outcomes(CLAIMS), *public["performance"]["claims"])
                                 for key in claim}),
                         ["capability", "compared", "device", "gpus", "id", "outcome", "reason", "status", "uncompared"])

    def test_a_public_recording_goes_on_past_a_performance_its_view_does_not_know_and_its_sources_say_so(self):
        job, output = self.made.job_dir, self.made.base / "out" / "public.json"
        record = json.loads((job / "public.json").read_text())
        said = "left out of public detail: no record the job's public view knows"

        def recorded(measured, detail="public"):
            """The job's trajectory, written by the command's own function, with ``measured`` as its result's performance."""
            self.made.write("public.json", {**record, "result": {**record["result"], "performance": measured}})
            return trajectory.record_to(output.with_name(detail + ".json"), state_root=self.made.state, detail=detail)
        # Main's view of a record takes a number for a float, and an integer of more than 308 digits is none: it raises.
        unreadable = {**measured_performance(), "tolerance_percent": HUGE}
        with self.assertRaises(OverflowError):
            performance_evidence.public_view(unreadable)
        for measured in (unreadable, {"status": "of a later version", "passed": 2}, "no record of a measurement"):
            public = recorded(measured)
            self.assertNotIn("performance", public["job"]["result"])
            self.assertEqual(public["sources"]["result.performance"], said)
            self.assertEqual(trajectory.load(output.with_name("public.json")), public)  # the file is written
            owner = recorded(measured, "owner")
            self.assertEqual(owner["job"]["result"]["performance"], measured)  # the owner's is the record as it is
            self.assertNotIn("result.performance", owner["sources"])
        # Whatever the view raises of a record it was not made for, the recording goes on without that record.
        for error in (ArithmeticError, TypeError, ValueError):
            with unittest.mock.patch.object(performance_evidence, "public_view", side_effect=error("no such record")):
                public = recorded(measured_performance())
            self.assertEqual(("performance" in public["job"]["result"], public["sources"]["result.performance"]), (False, said), error)
        # A record the view knows, and a job without one, say nothing of it.
        self.assertNotIn("result.performance", recorded(measured_performance())["sources"])
        self.assertNotIn("result.performance", recorded(None)["sources"])  # a result whose performance is null
        self.made.records()
        self.made.write("public.json", {**record, "result": {key: value for key, value in record["result"].items() if key != "performance"}})
        self.assertNotIn("result.performance", trajectory.record(state_root=self.made.state, detail="public")["sources"])
        # The draft job of a pair: its record does not end the main job's recording, and the sources name whose it is.
        self.made.records()
        draft = State(self.made.base, DRAFT)
        draft.config(pair={"role": "draft", "partner_job_id": JOB, "partner_job_dir": str(self.made.job_dir)})
        draft.artifacts()
        draft.journal()
        draft.write("public.json", {**record, "job_id": DRAFT, "result": {**record["result"], "performance": unreadable}})
        self.made.config(pair={"role": "main", "partner_job_id": DRAFT, "partner_job_dir": str(draft.job_dir)})
        public = trajectory.record(state_root=self.made.state, detail="public")
        self.assertEqual((public["sources"]["draft job"], public["sources"]["draft job's result.performance"]), ("read", said))
        self.assertNotIn("result.performance", public["sources"])
        self.assertNotIn("performance", public["draft"]["job"]["result"])
        self.assertEqual(public["job"]["result"]["performance"]["claims"], performance_evidence.claim_outcomes(CLAIMS))
        owner = trajectory.record(state_root=self.made.state)
        self.assertEqual(owner["draft"]["job"]["result"]["performance"], unreadable)
        self.assertEqual([name for name in owner["sources"] if "performance" in name], [])

    def test_public_detail_keeps_no_word_of_a_claim_of_the_draft_job_either(self):
        draft = State(self.made.base, DRAFT)
        draft.config(pair={"role": "draft", "partner_job_id": JOB, "partner_job_dir": str(self.made.job_dir)})
        draft.artifacts()
        draft.journal()
        draft.records()
        self.made.config(pair={"role": "main", "partner_job_id": DRAFT, "partner_job_dir": str(draft.job_dir)})
        owner = trajectory.record(state_root=self.made.state)
        public = trajectory.record(state_root=self.made.state, detail="public")
        self.assertEqual(owner["draft"]["job"]["result"]["performance"], measured_performance())
        self.assertEqual(public["draft"]["job"]["result"]["performance"]["claims"], performance_evidence.claim_outcomes(CLAIMS))
        self.assertNotIn("gpu_models", public["draft"]["job"]["result"]["performance"])
        for word in CLAIM_WORDS:
            self.assertNotIn(word, json.dumps(public), word)

    def test_recording_changes_no_file_of_the_state(self):
        before = files(self.made.base)
        trajectory.record(state_root=self.made.state)
        trajectory.record(job_dir=self.made.job_dir, detail="public")
        self.assertEqual(files(self.made.base), before)


class LocateTests(Recorded):
    def test_a_run_is_named_by_its_state_its_run_its_job_or_its_job_directory(self):
        state, job = self.made.state, self.made.job_dir
        self.assertEqual(trajectory.locate(state_root=state), (state, RUN, job))
        self.assertEqual(trajectory.locate(state_root=state, run_id=RUN), (state, RUN, job))
        self.assertEqual(trajectory.locate(state_root=state, job_id=JOB), (state, RUN, job))
        self.assertEqual(trajectory.locate(job_dir=job), (state, RUN, job))
        for refused in ({}, {"state_root": state, "run_id": "e" * 32}, {"state_root": state, "job_id": "not-a-job"},
                        {"job_dir": job, "state_root": state}, {"state_root": state, "run_id": RUN, "job_id": JOB},
                        {"job_dir": self.made.base}, {"state_root": self.made.base / "nowhere"}):
            with self.assertRaises(ValueError, msg=refused):
                trajectory.locate(**refused)

    def test_a_job_outside_a_state_directory_has_no_run_and_a_run_without_a_job_has_no_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            fork = Path(directory).resolve() / "fork"
            fork.mkdir()
            (fork / "config.json").write_text(json.dumps({"job_id": JOB, "job_dir": str(fork), "root": str(fork / "repository")}))
            self.assertEqual(trajectory.locate(job_dir=fork), (None, None, fork))
            document = trajectory.record(job_dir=fork)
            self.assertIsNone(document["run"])
            self.assertEqual((document["project"], document["steps"], document["job"]["status"]), ("repository", [], None))
            self.assertEqual(document["sources"]["public.json"], "missing")
        (self.made.state / "reviews" / REVIEW / "owner.json").unlink()  # the review of a run that was not submitted yet
        self.assertEqual(trajectory.locate(state_root=self.made.state), (self.made.state, RUN, None))
        document = trajectory.record(state_root=self.made.state)
        self.assertEqual((document["job"], document["steps"], document["sessions"]), (None, [], []))
        self.assertEqual(document["run"]["stages"]["discover"]["status"], "done")
        self.assertFalse(document["recorder"]["complete"])
        self.assertIn("no job yet", trajectory.summary(document))

    def test_the_main_job_of_a_pair_holds_its_draft_jobs_parts(self):
        draft = State(self.made.base, DRAFT)
        draft.config(pair={"role": "draft", "partner_job_id": JOB, "partner_job_dir": str(self.made.job_dir)})
        draft.artifacts()
        draft.journal()
        draft.records()
        self.made.config(pair={"role": "main", "partner_job_id": DRAFT, "partner_job_dir": str(draft.job_dir)})
        document = trajectory.record(state_root=self.made.state)  # the run's job is the main job, never the draft
        self.assertEqual(document["job"]["pair"], {"role": "main", "partner_job_id": DRAFT})
        self.assertEqual(document["draft"]["job"]["job_id"], DRAFT)
        self.assertEqual(document["draft"]["job"]["pair"]["role"], "draft")
        self.assertEqual([step["id"] for step in document["draft"]["steps"]], [step["id"] for step in document["steps"]])
        self.assertEqual(len(document["draft"]["candidates"]), 2)
        self.assertEqual(document["sources"]["draft job"], "read")
        self.assertNotIn("draft", trajectory.record(job_dir=draft.job_dir))


class AgainTests(Recorded):
    def events(self, first, last):
        return [{"time": at(30 + number // 60, number % 60), "phase": "controller", "message": "event %d" % number}
                for number in range(first, last)]

    def test_recording_again_keeps_the_events_the_public_record_no_longer_holds(self):
        output = self.made.base / "out" / "run.json"
        self.made.records(events=self.events(0, 100))
        self.made.run(events=[{"time": at(0), "stage": "discover", "status": "active", "message": "first"}])
        first = trajectory.record_to(output, state_root=self.made.state, label="the first run")
        self.assertEqual(len(first["events"]), 100)
        # The job went on: its record keeps the newest hundred of its 160 events, and the run page's record its newest.
        self.made.records(events=self.events(60, 160))
        self.made.run(events=[{"time": at(1), "stage": "scope", "status": "done", "message": "second"}])
        second = trajectory.record_to(output, state_root=self.made.state)
        self.assertEqual([event["message"] for event in second["events"]], ["event %d" % number for number in range(160)])
        self.assertEqual([event["message"] for event in second["run"]["events"]], ["first", "second"])
        self.assertEqual((second["recorder"]["snapshots"], second["label"]), (2, "the first run"))
        self.assertEqual(second["recorder"]["first_recorded_at"], first["recorder"]["first_recorded_at"])
        self.assertEqual(trajectory.load(output), second)
        # Without the earlier file, only what the record holds now.
        self.assertEqual(len(trajectory.record(state_root=self.made.state)["events"]), 100)

    def test_what_is_true_only_while_it_happens_is_kept_as_samples_from_one_recording_to_the_next(self):
        output = self.made.base / "out" / "run.json"
        far = lambda done: {"tool": "compare_behavior", "checks": {"total": 4, "done": done, "workers": 2}}
        seen = []
        for status, phase, progress in (("running", "verifying", far(1)), ("running", "verifying", far(1)), ("running", "verifying", far(3)),
                                        ("completed_with_gaps", "completed", None)):
            self.made.write("public.json", {"job_id": JOB, "status": status, "phase": phase, "events": [],
                                            **({"step_progress": progress} if progress else {})})
            seen.append(trajectory.record_to(output, state_root=self.made.state)["samples"])
        # A recording that finds the job as the one before did adds nothing; one that finds it further adds a sample.
        self.assertEqual([len(samples) for samples in seen], [1, 1, 2, 3])
        self.assertEqual([(item["status"], item["phase"], item.get("step_progress", {}).get("checks", {}).get("done")) for item in seen[-1]],
                         [("running", "verifying", 1), ("running", "verifying", 3), ("completed_with_gaps", "completed", None)])
        self.assertEqual(seen[-1][0]["step_progress"]["tool"], "compare_behavior")
        times = [item["at"] for item in seen[-1]]
        self.assertEqual(times, sorted(times))
        self.assertEqual(seen[2][:1], seen[0])  # an earlier sample is kept as it was taken
        # Without the earlier file a recording has the state it finds, once.
        self.assertEqual([item["status"] for item in trajectory.record(state_root=self.made.state)["samples"]], ["completed_with_gaps"])

    def test_samples_are_the_changes_only_and_never_more_than_their_limit(self):
        public = {"status": "running", "phase": "controller"}
        first = trajectory_state.samples(public, [], at(1))
        self.assertEqual(first, [{"at": at(1), "status": "running", "phase": "controller"}])
        self.assertEqual(trajectory_state.samples(public, first, at(2)), first)
        self.assertEqual(trajectory_state.samples(public, ["not a sample", *first], at(2)), first)
        many = [{"at": at(0, number % 60), "status": "running", "phase": "phase-%d" % number} for number in range(trajectory_state.MAX_SAMPLES)]
        kept = trajectory_state.samples(public, many, at(3))
        self.assertEqual((len(kept), kept[0], kept[-1]["phase"]), (trajectory_state.MAX_SAMPLES, many[1], "controller"))

    def test_an_event_that_names_a_path_is_one_event_however_often_it_is_recorded(self):
        output = self.made.base / "out" / "run.json"
        copied = {"time": at(40), "phase": "completed", "message": "A local copy is at " + str(self.made.root) + "-nanolized."}
        self.made.records(events=[*self.events(0, 3), copied])
        for _ in range(3):
            document = trajectory.record_to(output, state_root=self.made.state)
        self.assertEqual([event["message"] for event in document["events"]][3:], ["A local copy is at <repository>-nanolized."])
        self.assertEqual(document["recorder"]["snapshots"], 3)

    def test_following_goes_on_past_a_record_that_cannot_be_read_for_a_moment(self):
        output, seen = self.made.base / "out" / "run.json", []
        running = {"job_id": JOB, "status": "running", "phase": "controller", "events": self.events(0, 2)}
        self.made.write("public.json", running)
        config = (self.made.job_dir / "config.json").read_text()

        def said(document):
            seen.append(document["job"]["status"])
            if len(seen) == 1:
                (self.made.job_dir / "config.json").write_text("{ half a rec")  # as a reader may meet a file being replaced
        slept = []

        def sleep(seconds):
            slept.append(seconds)
            if len(slept) == 2:  # the record is whole again, and the job has ended
                (self.made.job_dir / "config.json").write_text(config)
                self.made.records()
        with unittest.mock.patch.object(trajectory.time, "sleep", sleep):
            document = trajectory.record_to(output, follow=True, interval=1, said=said, state_root=self.made.state)
        self.assertEqual((seen, len(slept)), (["running", "completed_with_gaps"], 2))
        self.assertTrue(document["recorder"]["complete"])
        # A first recording that fails is the answer, and so is a record that stays unreadable.
        (self.made.job_dir / "config.json").write_text("{ half a rec")
        with self.assertRaises(ValueError):
            trajectory.record_to(self.made.base / "out" / "other.json", follow=True, interval=1, job_dir=self.made.job_dir)
        # Recorded once more without following, the job that cannot be read does not take the place of the one on file.
        with self.assertRaisesRegex(ValueError, "left as it is"):
            trajectory.record_to(output, state_root=self.made.state)
        self.assertEqual(trajectory.load(output)["job"]["status"], "completed_with_gaps")

    def test_a_file_of_another_run_is_not_continued(self):
        output = self.made.base / "out" / "run.json"
        trajectory.record_to(output, state_root=self.made.state)
        with tempfile.TemporaryDirectory() as directory:
            other = State(directory, "9" * 32).all()
            with self.assertRaisesRegex(ValueError, "another run"):
                trajectory.record_to(output, job_dir=other.job_dir)
        output.write_text(json.dumps({"kind": "something else"}))
        with self.assertRaisesRegex(ValueError, "no nanolize trajectory"):
            trajectory.record_to(output, state_root=self.made.state)
        output.write_text(json.dumps({"kind": trajectory.KIND, "schema_version": trajectory.SCHEMA_VERSION + 1}))
        with self.assertRaisesRegex(ValueError, "schema"):
            trajectory.load(output)

    def test_following_records_until_the_job_has_ended(self):
        output, seen = self.made.base / "out" / "run.json", []
        self.made.write("public.json", {"job_id": JOB, "status": "running", "phase": "controller", "events": self.events(0, 3)})

        def said(document):
            seen.append((document["job"]["status"], len(document["events"]), document["recorder"]["snapshots"]))
            if len(seen) == 2:  # the job ends between two recordings
                self.made.records(events=self.events(0, 5))
        with unittest.mock.patch.object(trajectory.time, "sleep") as slept:
            document = trajectory.record_to(output, follow=True, interval=7, said=said, state_root=self.made.state)
        self.assertEqual(seen, [("running", 3, 1), ("running", 3, 2), ("completed_with_gaps", 5, 3)])
        self.assertEqual([call.args for call in slept.call_args_list], [(7,), (7,)])  # it waits the interval between two
        self.assertTrue(document["recorder"]["complete"])
        # With a limit it stops though the job goes on.
        self.made.write("public.json", {"job_id": JOB, "status": "running", "phase": "controller", "events": self.events(0, 6)})
        with unittest.mock.patch.object(trajectory.time, "sleep"), \
                unittest.mock.patch.object(trajectory.time, "monotonic", side_effect=[0, 5, 11]):
            limited = trajectory.record_to(output, follow=True, interval=5, limit=10, state_root=self.made.state)
        self.assertEqual((limited["recorder"]["complete"], limited["recorder"]["snapshots"]), (False, 5))
        with self.assertRaises(ValueError):
            trajectory.record_to(output, follow=True, interval=0, state_root=self.made.state)
        for refused in ({"detail": "everything"}, {"label": "x" * 201}):
            with self.assertRaises(ValueError):
                trajectory.record(state_root=self.made.state, **refused)


class SiteTests(Recorded):
    def held(self, html):
        """The data a page holds, as its script reads it."""
        return json.loads(re.search(r'<script type="application/json" id="trajectory-data">(.*?)</script>', html, re.S).group(1))

    def test_the_page_is_one_file_that_holds_the_trajectories_and_loads_nothing(self):
        html = trajectory_site.render([self.document])
        self.assertEqual(self.held(html), {"schema_version": 1, "title": None, "language": "zh-CN", "trajectories": [self.document]})
        self.assertTrue(html.startswith('<!doctype html>\n<html lang="zh-CN">'))
        self.assertIn("<title>tiny-config · nanolize trajectory</title>", html)
        self.assertIn("default-src 'none'", html)  # the page's own policy lets it load and send nothing
        for mark in ("{{", "/*__STYLE__*/", "/*__DATA__*/", "/*__SCRIPT__*/", "/*__DASHBOARD__*/", "/*__GRAPH__*/", "<link", "src="):
            self.assertNotIn(mark, html, mark)
        # A name, not an address: the page's own drawing and the function graph's each name it.
        self.assertEqual(set(re.findall(r"https?://[^\"' )]+", html)), {"http://www.w3.org/2000/svg"})

    def test_the_page_holds_the_run_pages_function_graph_and_answers_its_request_itself(self):
        html = trajectory_site.render([self.document])
        # The panel's place, as the run page has it; it stands hidden until the page moves it into its section.
        self.assertIn('<div id="graph-host" hidden>', html)
        self.assertIn('<div id="detail-graph" class="fgraph" hidden></div>', html)
        self.assertIn('<div id="detail-main" hidden><div class="detail-h" data-stage="freeze">', html)
        # Its script, the script whose words it shares, and its styles, each whole and once.
        for name in ("run-dashboard.js", "run-graph.js"):
            source = trajectory_site._asset(name)
            self.assertNotIn("</script", source)
            self.assertEqual(html.count(source), 1, name)
        style = trajectory_site.graph_style()
        self.assertTrue(style.startswith("/* Function graph (run-graph.js)"))
        self.assertIn(".fg-node", style)
        self.assertNotIn("/* A table of the stage's detail", style)
        self.assertEqual(html.count(style), 1)
        # The request the panel makes is answered in the page, before either script runs: nothing is asked of a server.
        stub = html.index("window.fetch = async function")
        self.assertLess(stub, html.index(trajectory_site._asset("run-dashboard.js")))
        self.assertLess(html.index(trajectory_site._asset("run-dashboard.js")), html.index(trajectory_site._asset("run-graph.js")))
        self.assertLess(html.index(trajectory_site._asset("run-graph.js")), html.index(trajectory_site._asset("trajectory.js")))
        self.assertIn('String(url) !== "/api/graph"', html)
        # Every color the graph's styles name is one the theme or the page defines.
        page_style = trajectory_site._asset("theme.css") + trajectory_site._asset("trajectory.css")
        for name in set(re.findall(r"var\((--[a-z0-9-]+)", style)):
            self.assertIn(name + ":", page_style, name)
        # The run page's own script does not start on this page: it has no flow to draw.
        self.assertNotIn('id="flow"', html)
        with unittest.mock.patch.object(trajectory_site, "GRAPH_STYLE", ("/* no such comment", "/* A table of the stage's detail")):
            with self.assertRaises(ValueError):
                trajectory_site.render([self.document])

    def test_a_page_is_written_again_from_the_runs_it_holds(self):
        other = {**self.document, "label": "second"}
        page = self.made.base / "pages" / "kept.html"
        trajectory_site.build([self.document, other], page, title="Kept runs", language="en")
        self.assertEqual(trajectory_site.held(page.read_text(encoding="utf-8")),
                         {"schema_version": 1, "title": "Kept runs", "language": "en", "trajectories": [self.document, other]})
        self.assertEqual(trajectory_site.refresh(page, check=True), {"output": str(page), "changed": False, "trajectories": 2})
        # A page made with other scripts than today's is written again with today's, and keeps its runs, title and language.
        stale = page.read_text(encoding="utf-8").replace("function momentAt(", "function momentAt_of_another_day(", 1)
        page.write_text(stale, encoding="utf-8")
        self.assertTrue(trajectory_site.refresh(page, check=True)["changed"])
        self.assertEqual(page.read_text(encoding="utf-8"), stale)  # a check writes nothing
        self.assertTrue(trajectory_site.refresh(page)["changed"])
        self.assertEqual(page.read_text(encoding="utf-8"), trajectory_site.render([self.document, other], title="Kept runs", language="en"))
        with self.assertRaises(ValueError):
            trajectory_site.held("<html>no page of trajectories</html>")

    def test_the_committed_example_page_shows_the_trajectory_page_that_ships(self):
        committed = Path(__file__).resolve().parents[1] / "docs" / "trajectory-demo.html"
        self.assertFalse(trajectory_site.refresh(committed, check=True)["changed"],
                         "run python scripts/trajectory_demo.py refresh after changing an asset of the trajectory page")
        runs = trajectory_site.held(committed.read_text(encoding="utf-8"))["trajectories"]
        self.assertGreaterEqual(len(runs), 3)
        text = json.dumps(runs)
        for private in (str(Path.home()), "/data/", "127.0.0.1"):
            self.assertNotIn(private, text, private)  # nothing of a machine is in a page meant for others

    def test_a_page_of_no_trajectory_opens_files_in_the_browser(self):
        html = trajectory_site.render([], language="zh-CN")
        self.assertEqual(self.held(html), {"schema_version": 1, "title": None, "language": "zh-CN", "trajectories": []})
        self.assertIn("<title>nanolize trajectory</title>", html)
        self.assertEqual(self.held(trajectory_site.render([]))["language"], "en")
        output = self.made.base / "pages" / "viewer.html"
        result = trajectory_site.build([], output)
        self.assertEqual((result["trajectories"], result["bytes"]), ([], output.stat().st_size))
        script = trajectory_site._asset("trajectory.js")
        self.assertIn("FileReader", script)  # read in the browser
        for sent in ("XMLHttpRequest", "sendBeacon", "WebSocket", "fetch("):
            self.assertNotIn(sent, script, sent)  # and sent nowhere

    def test_text_an_agent_wrote_cannot_end_the_pages_data(self):
        html = trajectory_site.render([self.document], title="A <b>title</b>", language="en")
        # The data's element, the answer to the graph's request, the two scripts of the graph and the page's own: none from a text.
        self.assertEqual(html.count("</script>"), 5)
        self.assertNotIn("<script>alert(1)", html)
        self.assertEqual(self.held(html)["trajectories"][0]["steps"][6]["params"]["instructions"], INSTRUCTIONS)
        self.assertIn("<title>A &lt;b&gt;title&lt;/b&gt; · nanolize trajectory</title>", html)
        self.assertIn('<html lang="en">', html)

    def test_a_page_of_several_trajectories_and_what_is_refused(self):
        other = {**self.document, "label": "second", "run": None}
        output = self.made.base / "pages" / "runs.html"
        result = trajectory_site.build([self.document, other], output, title="Two runs")
        self.assertEqual((result["operation"], result["bytes"], [item["label"] for item in result["trajectories"]]),
                         ("trajectory_site", output.stat().st_size, [None, "second"]))
        self.assertEqual(len(self.held(output.read_text(encoding="utf-8"))["trajectories"]), 2)
        self.assertEqual(self.held(trajectory_site.render([other]))["language"], "en")  # no run page names a language
        for refused in ([{"kind": "other"}], ["not a trajectory"], [self.document, {"kind": "other"}]):
            with self.assertRaises(ValueError):
                trajectory_site.render(refused)
        with self.assertRaises(ValueError):
            trajectory_site.render([self.document], language="fr")


class CommandTests(Recorded):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli(["trajectory", *map(str, argv)])
        return status, out.getvalue(), err.getvalue()

    def test_record_site_and_show(self):
        output, page = self.made.base / "out" / "run.json", self.made.base / "out" / "run.html"
        status, out, _ = self.run_cli("record", "--state-root", self.made.state, "--output", output, "--site", page,
                                      "--label", "first", "--json")
        answer = json.loads(out)
        self.assertEqual((status, answer["operation"], answer["job_id"], answer["status"], answer["complete"], answer["steps"]),
                         (0, "trajectory_record", JOB, "completed_with_gaps", True, 15))
        self.assertEqual(answer["site"]["bytes"], page.stat().st_size)
        self.assertEqual(trajectory.load(output)["label"], "first")
        status, out, _ = self.run_cli("record", "--job-dir", self.made.job_dir, "--output", output, "--detail", "public")
        self.assertEqual(status, 0)
        self.assertIn("recorded 2 time(s), complete; detail: public", out)
        both = self.made.base / "out" / "both.html"
        status, out, _ = self.run_cli("site", output, output, "--output", both, "--title", "Twice", "--en")
        self.assertEqual(status, 0)
        self.assertIn("2 trajectories", out)
        self.assertNotIn("owner detail", out)  # the warning of owner detail is not for a page of public trajectories
        self.assertIn('<html lang="en">', both.read_text(encoding="utf-8"))
        status, out, _ = self.run_cli("show", output)
        self.assertEqual(status, 0)
        self.assertIn("2 controller rounds, 12 tool calls, 5 model sessions, 2 candidates, 2 comparisons", out)
        status, out, _ = self.run_cli("show", output, "--json")
        self.assertEqual(json.loads(out)["totals"]["candidates"], 2)
        # A page of no trajectory: a viewer that opens the files chosen in the browser.
        viewer = self.made.base / "out" / "viewer.html"
        status, out, _ = self.run_cli("site", "--output", viewer, "--cn")
        self.assertEqual(status, 0)
        self.assertIn("0 trajectories", out)
        self.assertIn('<html lang="zh-CN">', viewer.read_text(encoding="utf-8"))

    def test_the_command_says_of_a_page_it_wrote_what_is_to_be_read_before_it_is_shared(self):
        owner, public, page = (self.made.base / "out" / name for name in ("owner.json", "public.json", "page.html"))
        of_owner, of_public = trajectory_cli.OWNER_PAGE, trajectory_cli.PUBLIC_PAGE
        said = lambda out: [line for line in out.splitlines() if line.startswith("It holds")]
        self.assertEqual(of_owner, "It holds owner detail (what agents wrote, names of files and checks): look before publishing it.")
        for words in ("It holds public detail", "the run's public records", "among them the job's events", "the host agent reported",
                      "files of the project", "the scheduler's partitions", "Read it before you share it."):
            self.assertIn(words, of_public)
        self.assertNotIn("only", of_public)  # the two it names are examples
        self.assertNotIn("\n", of_public)
        record = ("record", "--state-root", self.made.state)
        # `record --site` of public detail says it as its last line. Of owner detail it says nothing, as before, and
        # neither where it wrote no page.
        status, out, _ = self.run_cli(*record, "--output", public, "--detail", "public", "--site", page)
        self.assertEqual((status, said(out), out.splitlines()[-2:]), (0, [of_public], ["Written: %s and %s" % (public, page), of_public]))
        self.assertEqual(trajectory_site.held(page.read_text(encoding="utf-8"))["trajectories"][0]["recorder"]["detail"], "public")
        status, out, _ = self.run_cli(*record, "--output", owner, "--site", page)
        self.assertEqual((status, said(out)), (0, []))
        status, out, _ = self.run_cli(*record, "--output", public, "--detail", "public")
        self.assertEqual((status, said(out)), (0, []))
        # `site` says one line by what the page holds: the warning of owner detail as soon as one trajectory has it,
        # what a public page holds where every trajectory is public, nothing for a page of no trajectory.
        for files, expected in (((public,), [of_public]), ((public, public), [of_public]), ((owner,), [of_owner]),
                                ((owner, public), [of_owner]), ((public, owner), [of_owner]), ((), [])):
            status, out, _ = self.run_cli("site", *files, "--output", page)
            self.assertEqual((status, said(out)), (0, expected), files)
        # With --json the answer is JSON alone, and names the detail of each trajectory of the page.
        status, out, _ = self.run_cli("site", public, owner, "--output", page, "--json")
        self.assertEqual((status, [item["detail"] for item in json.loads(out)["trajectories"]]), (0, ["public", "owner"]))
        status, out, _ = self.run_cli(*record, "--output", public, "--detail", "public", "--site", page, "--json")
        self.assertEqual((status, json.loads(out)["site"]["trajectories"][0]["detail"]), (0, "public"))
        # A recording that was followed and stopped wrote its page too: the line follows the notice, where the notice is.
        for detail, expected in (("public", [of_public]), ("owner", [])):
            def stopped(output, said=None, **named):
                said(trajectory.record(state_root=self.made.state, detail=named["detail"]))
                raise KeyboardInterrupt
            with unittest.mock.patch.object(trajectory, "record_to", stopped):
                status, out, err = self.run_cli(*record, "--output", public, "--detail", detail, "--site", page, "--follow")
            self.assertEqual((status, out, err.splitlines()[1:]), (130, "", ["Stopped; the file holds the last recording.", *expected]))

    def test_what_the_command_refuses(self):
        output = self.made.base / "out" / "run.json"
        for argv, said in ((("record", "--output", output), "Name the run"),
                           (("record", "--state-root", self.made.state, "--output", output, "--max-seconds", "5"), "--follow"),
                           (("record", "--state-root", self.made.base / "nowhere", "--output", output), "No such state directory"),
                           (("site", self.made.job_dir / "config.json", "--output", output), "no nanolize trajectory"),
                           (("show", self.made.base / "missing.json"), "missing.json")):
            status, _, err = self.run_cli(*argv)
            self.assertEqual(status, 2, argv)
            self.assertIn(said, err)
        self.assertFalse(output.exists())


class WorkingTests(unittest.TestCase):
    """Which capabilities a model session works on, as the job's records say it (trajectory_state.working)."""

    def test_a_designer_gets_its_leaf_and_an_author_the_capabilities_of_its_request(self):
        with tempfile.TemporaryDirectory() as base:
            job_dir = Path(base).resolve()
            slug = leaf_test_design._slug("core")
            for name in ("round-1/" + slug, "round-2/" + slug, "round-2/" + slug + "-b2", "round-2/unknown-leaf"):
                (job_dir / "design" / name / "runner").mkdir(parents=True)
            members = {"scope-1": ["core"], "scope-2": ["extra", "more"]}
            history = [{"seq": 9, "tool": "run_parallel_agents", "status": "ok", "result": {"requests": [
                {"workspace_id": "workspace-aa", "scope": "scope-2"}, {"workspace_id": "workspace-bb", "capabilities": ["more", 7]},
                {"workspace_id": "workspace-cc", "scope": "no-such-scope"}, {"scope": "scope-1"}, "not a request"]}},
                {"seq": 12, "tool": "compare_behavior", "status": "ok", "result": {"requests": [{"workspace_id": "workspace-dd", "scope": "scope-1"}]}}]
            sessions = [{"id": "s1", "role": "test_designer", "where": "design/round-1/" + slug + "/runner"},
                        {"id": "s2", "role": "test_designer", "where": "design/round-2/" + slug + "-b2/runner"},
                        {"id": "s3", "role": "test_designer", "where": "design/round-2/unknown-leaf/runner"},
                        {"id": "s4", "role": "test_reviewer", "where": "design/review/1/runner"},
                        {"id": "s5", "role": "author", "where": "workspaces/workspace-aa/runner", "step": "op-9"},
                        {"id": "s6", "role": "author", "where": "workspaces/workspace-bb/runner", "step": "op-9"},
                        {"id": "s7", "role": "author", "where": "workspaces/workspace-cc/runner", "step": "op-9"},
                        {"id": "s8", "role": "author", "where": "workspaces/workspace-dd/runner", "step": "op-12"},
                        {"id": "s9", "role": "author", "where": "job", "step": "op-15"},
                        {"id": "s10", "role": "controller", "where": "controller/0001/run", "step": "round-1"}]
            before = files(job_dir)
            self.assertIs(trajectory_state.working(job_dir, [], sessions, history, members), sessions)
            self.assertEqual(files(job_dir), before)  # names are read and nothing is written
            said = {item["id"]: (item.get("capabilities"), item.get("round"), item.get("batch")) for item in sessions}
            self.assertEqual(said, {
                "s1": (["core"], 1, None), "s2": (["core"], 2, 2),  # its leaf, the round, and the batch past the first
                "s3": (None, None, None), "s4": (None, None, None),  # a name that is no leaf's, and a reviewer of many leaves
                "s5": (["extra", "more"], None, None),  # its scope's capabilities
                "s6": (["more"], None, None),  # the ones its request names
                "s7": (None, None, None), "s8": (None, None, None),  # a scope the plan has not, and a tool that writes nothing
                "s9": (None, None, None), "s10": (None, None, None)})  # a call for the whole selection, and no author


class RealJobTests(loop.Loop, unittest.TestCase):
    """A job that really ran, recorded: the trajectory against the job's own records."""

    def test_the_function_graph_is_the_run_pages_with_what_places_it_in_time(self):
        result = self.drive(loop.follow, bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        before = files(self.job_dir)
        document = trajectory.record(job_dir=self.job_dir)
        public = trajectory.record(job_dir=self.job_dir, detail="public")
        self.assertEqual(files(self.job_dir), before)  # recording wrote nothing into the job
        graph, shown = document["graph"], run_dashboard._function_graph(self.job_dir)
        self.assertEqual(document["sources"]["function graph"], "read")
        # The capabilities, the checks of each with their tests, and every round's result of every check: the run page's.
        self.assertEqual(graph["nodes"], shown["nodes"])
        self.assertEqual([(node["id"], node["parent"]) for node in graph["nodes"]], [("app", None), ("core", "app"), ("extra", "app")])
        self.assertEqual([{key: value for key, value in check.items() if key != "designed"} for check in graph["checks"]], shown["checks"])
        self.assertEqual([check["designed"] for check in graph["checks"]], [False, False])  # no test design ran
        self.assertEqual([{key: value for key, value in item.items() if key not in ("at", "candidate")} for item in graph["rounds"]], shown["rounds"])
        self.assertEqual((graph["truncated"], graph["provisional"], graph["scopes"]), (False, False, {"scope-1": ["core"]}))
        # What places it in time: the plan, the first baseline, and each round's results at the end of its comparison.
        ended = lambda tool: [step["ended_at"] for step in document["steps"] if step["kind"] == "call" and step["tool"] == tool]
        self.assertEqual((graph["planned_at"], graph["baselined_at"], graph["designed_at"]),
                         (ended("create_workspace")[0], ended("capture_baseline")[0], None))
        self.assertEqual([(item["n"], item["candidate"], item["status"], item["at"]) for item in graph["rounds"]],
                         [(1, "candidate-1", "regressed", ended("compare_behavior")[0]), (2, "candidate-2", "checks_passed", ended("compare_behavior")[1])])
        failed = graph["rounds"][0]["checks"]["parts-contract"]
        self.assertEqual((failed["status"], len(failed["failed_tests"])), ("failed", 4))
        self.assertLess(graph["planned_at"], graph["baselined_at"])
        self.assertLess(graph["baselined_at"], graph["rounds"][0]["at"])
        # The seal, from which a page shows results by round; no second baseline, since no test design ran.
        self.assertEqual((graph["sealed_at"], graph["rebaselined_at"]), (ended("seal_contract")[0], None))
        self.assertLess(graph["sealed_at"], graph["rounds"][0]["at"])
        # Which leaves have no valid test of their own, as this recording found it: one entry, and a recording that
        # finds the same adds none, while one that finds another state keeps the earlier one before it.
        self.assertEqual([entry["leaf_test"] for entry in graph["history"]], [{}])
        self.assertLessEqual(graph["history"][0]["at"], document["recorder"]["recorded_at"])  # taken while this was recorded
        self.assertGreater(graph["history"][0]["at"], graph["rounds"][-1]["at"])
        steps, rows, compared = document["steps"], document["candidates"], document["comparisons"]
        same = trajectory_state.graph(self.job_dir, steps, rows, compared, previous=graph, now="2030-01-01T00:00:00+00:00")
        self.assertEqual(same["history"], graph["history"])
        earlier = {"history": [{"at": "2020-01-01T00:00:00+00:00", "leaf_test": {"core": "missing"}}, "not an entry"]}
        changed = trajectory_state.graph(self.job_dir, steps, rows, compared, previous=earlier, now="2030-01-01T00:00:00+00:00")
        self.assertEqual(changed["history"], [earlier["history"][0], {"at": "2030-01-01T00:00:00+00:00", "leaf_test": {}}])
        # The job's records of its freeze, its limits and its counters, as the run page reads them.
        progress = document["job"]["progress"]
        self.assertEqual((progress["freeze"]["baseline"]["status"], progress["freeze"]["readiness"]["usable_checks"]), ("ready", 2))
        self.assertEqual((progress["counters"]["author_attempts"], progress["counters"]["repair_attempts"]), (2, 1))
        self.assertEqual(progress["limits"]["max_attempts"], 3)
        self.assertEqual([(item["status"], item["phase"]) for item in document["samples"]], [("completed_with_gaps", "completed")])
        # Public detail: a capability by its id alone, a check by its number, no test and no file named.
        text = json.dumps({"graph": public["graph"], "progress": public["job"]["progress"]})
        for private in ("parts-contract", "core-contract", "test_parts", "tests/"):
            self.assertNotIn(private, text, private)
        self.assertEqual([(node["id"], node["label"], node["parent"]) for node in public["graph"]["nodes"]],
                         [("app", "app", None), ("core", "core", "app"), ("extra", "extra", "app")])
        self.assertEqual(sorted({key for node in public["graph"]["nodes"] for key in node}),
                         ["depends_on", "features", "files", "id", "in_scope", "label", "leaf_test", "leaf_test_problems", "locked", "parent",
                          "required", "uncovered"])
        self.assertEqual([(check["name"], check["capabilities"], check["tests"], check["named"], check["tests_total"], check["baseline"])
                          for check in public["graph"]["checks"]],
                         [("check-1", ["core"], [], [], 0, "passed"), ("check-2", ["core"], [], [], 5, "passed")])
        self.assertEqual([item["checks"] for item in public["graph"]["rounds"]],
                         [{"check-1": {"status": "failed"}, "check-2": {"status": "failed"}},
                          {"check-1": {"status": "passed"}, "check-2": {"status": "passed"}}])
        self.assertEqual([(item["n"], item["at"]) for item in public["graph"]["rounds"]], [(item["n"], item["at"]) for item in graph["rounds"]])
        self.assertEqual(sorted(public["job"]["progress"]), ["counters", "freeze", "limits"])
        self.assertEqual(sorted(public["job"]["progress"]["freeze"]), ["baseline", "checkpoint", "designed_tests", "leaf_tests", "readiness"])
        # A terminal's few lines name the graph, and a trajectory says what its graph of an earlier moment is.
        self.assertIn("- function graph: 3 capabilities, 2 checks, 2 rounds with results; 1 samples of the job's state", trajectory.summary(document))
        self.assertEqual(len(document["limitations"]), 6)
        self.assertIn("The function graph of an earlier moment is the recorded graph with the results known by then", document["limitations"][4])

    def test_a_job_that_repaired_its_first_candidate_is_recorded_as_its_journal_and_ledger_hold_it(self):
        result = self.drive(loop.follow, bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        before = files(self.job_dir)
        document = trajectory.record(job_dir=self.job_dir)
        self.assertEqual(files(self.job_dir), before)  # recording wrote nothing into the job
        journal = read_journal(self.job_dir)
        operations = _operations(journal, 1)
        calls = [step for step in document["steps"] if step["kind"] == "call"]
        rounds = [step for step in document["steps"] if step["kind"] == "round"]
        # Every operation and every round of the journal, once and in order, with what the journal says of it.
        self.assertEqual([(step["tool"], step["status"], step["outcome"]) for step in calls],
                         [(entry["tool"], entry["status"], entry["outcome"]) for entry in operations])
        self.assertEqual([step["round"] for step in rounds],
                         [entry["result"]["round"] for entry in journal if entry["kind"] == "decision"])
        self.assertEqual([step["params"] for step in calls], [entry["params"] for entry in operations])
        self.assertEqual([step["outcome"] for step in rounds], self.outcomes())
        # The run page reads the same journal: stage, actor, who chose it and how it reads, call by call.
        page = [step for step in run_flow.job_steps({"job": {"status": result["status"], "events": []}}, journal, self.config)
                if step["kind"] == "tool"]
        self.assertEqual([(step["id"], step["stage"], step["actor"], step["by"], step["tone"], step["round"]) for step in calls],
                         [(step["id"], step["stage"], step["actor"], step["by"], step["tone"], step["round"]) for step in page])
        # Two author calls, each a session that belongs to its call; one controller session a round.
        authors = [step for step in calls if step["tool"] == "run_agent"]
        self.assertEqual([step["detail"]["mode"] for step in authors], ["initial", "behavior_repair"])
        sessions = document["sessions"]
        self.assertEqual([item["step"] for item in sessions if item["role"] == "author"], [step["id"] for step in authors])
        self.assertEqual(document["totals"]["author"]["repair_attempts"], 1)
        # The candidates are the ledger's, the delivered one is the job's result, and each full comparison is there.
        state = loop.read_state(self.config)
        self.assertEqual([row["id"] for row in document["candidates"]], [item["id"] for item in ledger.recorded(state.history, state.progress)])
        delivered = [row["id"] for row in document["candidates"] if row["delivered"]]
        self.assertEqual(delivered, [result["result"]["candidate"]])
        self.assertEqual([row["outcome"] for row in document["comparisons"]], ["regressed", "checks_passed"])
        self.assertEqual([row["accepted"] for row in document["candidates"]], [False, True])  # as the run page counts it
        self.assertEqual(document["sources"]["candidate evidence"], "as the run page counts it")
        self.assertEqual(document["comparisons"][0]["checks"]["not_passed"], len(document["comparisons"][0]["not_passed"]))
        self.assertEqual((document["job"]["status"], document["job"]["result"]["candidate"]), (result["status"], delivered[0]))
        self.assertEqual([event["message"] for event in document["events"]], [event["message"] for event in result["events"]])
        # Nothing of the fixture's directories is written out, and the page of it is built.
        text = json.dumps(document)
        self.assertNotIn(str(self.base), text)
        html = trajectory_site.render([document])
        self.assertIn(document["job"]["job_id"], html)
        self.assertTrue(document["recorder"]["complete"])


if __name__ == "__main__":
    unittest.main()
