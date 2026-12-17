# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An offline controller agent that a real job worker launches each round (no model, no network).

Controller jobs ask an agent through ``effort_runner.run_agent`` (strategies/controller.py
``consult``). Stubbing ``run_agent`` in the test process cannot reach a detached worker, so this
module writes a stdlib-only script that the worker's own runner protocol launches:

- argv: ``controller_policy["runner_argv"]``, with ``{worktree}``, ``{result_path}`` and
  ``{schema_path}`` replaced by the round's workspace, its private result file and the answer
  schema. A per-round effort_runner supervisor starts it in its own session with cwd = the
  workspace, a filtered environment (no PYTHONPATH, so the script imports nothing of ours) and
  stdin = the prompt (the guide, the round's context and the isolation notice; this agent
  ignores it and reads the same context from ``context.json``).
- answer: one JSON object written to ``{result_path}``, checked against the schema
  ``{"calls": [{"tool", "arguments_json", "request_id", "background", "when"}], "reason", "follow"}``. Exit 0 with a
  valid answer is a ``completed`` run; any other exit or no result makes the round
  ``unavailable`` and the job takes the advice's step.
- usage: read only from stdout events. One ``turn.completed`` line meters the round
  (``TOKENS`` per answered round), so token budgets and the run summary have numbers.
- the workspace is read-only: a changed workspace makes the round ``invalid``. The agent writes
  only its result and, when traced, a copy of each round's context outside the workspace.

The policy is data (a JSON file the script reads every round, so a test may rewrite it between
launches): ``rounds[n - 1]`` answers round ``n`` and ``otherwise`` (default "follow") every later
round. Round 1 is the first round the job holds, which is not its first step: a worker's job runs
under the rule of the first comparison (strategies.controller.admission), so its mainline takes
the freeze, the first implementation, its save and its comparison before anybody is asked, and a
script begins at the selection of that candidate, or at its repair when the comparison failed. A
round's item is "follow" (the single call in ``context["advice"]["step"]``), a batch
``[[tool, params], ...]`` (``[tool, params, request_id[, background[, when]]]`` names a call), "fail" (exit 1
without an answer or usage), "empty" (exit 0 without an answer), ``{"pause": seconds, "calls":
item}`` (answer ``item`` after a pause, so a test can act while the round runs; with ``"delegate":
{"until", "max_steps"}`` the answer delegates to the mainline after its calls, none by default) or
``{"corrected": [first, second]}`` (answer ``first``, and ``second`` when the prompt on stdin asks
for a correction of a refused answer: its line "Correction. ...").
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

TOKENS = 110  # input 100 + output 10, per answered round

SCRIPT = r'''"""Offline controller agent written by tests/controller_fixture.py (stdlib only)."""
import json, pathlib, sys, time
policy_path, workspace, result_path = map(pathlib.Path, sys.argv[1:4])
policy = json.loads(policy_path.read_text())
context = json.loads((workspace / "context.json").read_text())
number = context["round"]
if policy.get("trace"):  # outside the workspace; renamed into place so a waiting test never reads half a file
    trace = pathlib.Path(policy["trace"]) / ("context-%04d.json" % number)
    trace.with_suffix(".tmp").write_text(json.dumps(context))
    trace.with_suffix(".tmp").replace(trace)
rounds = policy.get("rounds") or []
item = rounds[number - 1] if number <= len(rounds) else policy.get("otherwise", "follow")
if isinstance(item, dict) and "corrected" in item:  # the round's second answer follows a correction line
    item = item["corrected"]["\nCorrection. " in sys.stdin.read()]
delegated = None
if isinstance(item, dict):
    time.sleep(item.get("pause", 0))
    delegated = item.get("delegate")
    item = item.get("calls", [] if delegated else "follow")
if item == "fail":
    sys.exit(1)
if item != "empty":
    if item == "follow":
        step = context["advice"]["step"]
        item = [[step["tool"], step["params"]]]
    calls = [{"tool": call[0], "arguments_json": json.dumps(call[1]), "request_id": call[2] if len(call) > 2 else None,
              "background": call[3] if len(call) > 3 else None, "when": call[4] if len(call) > 4 else None}
             for call in item]
    result_path.write_text(json.dumps({"calls": calls, "reason": "scripted round %d" % number, "follow": delegated}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 10}}))
'''


def batch(*tools):
    """A batch of parameterless calls."""
    return [[tool, {}] for tool in tools]


class ControllerAgent:
    """The script, its policy and the trace of contexts it saw, in one directory (outside the job state)."""

    def __init__(self, directory, rounds=(), otherwise="follow"):
        self.directory = Path(directory)
        self.trace = self.directory / "trace"
        self.trace.mkdir(parents=True, exist_ok=True)
        self.script = self.directory / "controller_agent.py"
        self.script.write_text(SCRIPT)
        self.policy_path = self.directory / "policy.json"
        self.set(rounds, otherwise)

    def set(self, rounds=(), otherwise="follow"):
        """Write the policy the next rounds read."""
        self.policy_path.write_text(json.dumps({"rounds": list(rounds), "otherwise": otherwise,
                                                "trace": str(self.trace)}))

    def policy(self, **settings):
        """``controller_policy`` for ExecutionController: this agent plus any budget settings.
        ``-I`` keeps the agent's interpreter from importing anything beside the standard library."""
        return {"runner_argv": [sys.executable, "-I", "-B", str(self.script), str(self.policy_path),
                                "{worktree}", "{result_path}"], **settings}

    def contexts(self):
        """Every round's context.json the agent read, by round number."""
        return {int(path.stem.split("-")[1]): json.loads(path.read_text())
                for path in sorted(self.trace.glob("context-*.json"))}

    def await_round(self, number, timeout=60):
        """The context of round ``number`` once the agent has read it (it may still be answering)."""
        path = self.trace / ("context-%04d.json" % number)
        deadline = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() > deadline:
                raise AssertionError("The controller agent never reached round " + str(number))
            time.sleep(0.05)
        return json.loads(path.read_text())
