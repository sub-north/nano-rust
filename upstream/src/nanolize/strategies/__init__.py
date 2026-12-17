# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strategies choose a job's next tool (see nanolize.job_tools); they never do stage work themselves.

``controller`` (the default for new jobs) lets a source-free agent choose batches of tool
calls; ``fixed`` is plugin's pipeline order, chosen with ``strategy="fixed"`` and kept by every
job saved without a strategy. When the agent cannot answer, the controller takes the step of
the repair policy's advice (strategies.advice).
"""
from __future__ import annotations

from dataclasses import dataclass, field

NAMES = ("fixed", "controller")


@dataclass(frozen=True)
class Step:
    tool: str
    params: dict = field(default_factory=dict)
    caller: str = "strategy:fixed"
    ref: dict | None = None  # the controller decision (round, call index) that chose this step
    request_id: str | None = None  # the caller's name for the call (see job_tools.recorded)
    background: bool = False  # run it in the background (see job_tools.background)


@dataclass(frozen=True)
class Stop:
    """End the job with ``error`` (a stop the lifecycle classifies as resumable or not).
    ``overridable``: a controller's agent may choose instead, so the stop is what happens only
    when it does not answer (strategies.controller._choice); one that would end the job for good
    then pauses it where a resume asks the agent again (strategies.controller._unanswered)."""
    error: BaseException
    overridable: bool = False


DONE = "done"


def load(config):
    name = config.get("strategy", {}).get("name", "fixed")  # saved without a strategy: fixed
    if name == "controller":
        from . import controller
        return controller
    from . import fixed
    return fixed


def normalize(name="controller", policy=None, job_runner=("codex",), job_timeout=None):
    """The owner's strategy setting, frozen with the job's configuration (``job_timeout``: its time
    limit in seconds, which sizes a controller's rounds when the owner names none)."""
    if name not in NAMES:
        raise ValueError("strategy must be one of: " + ", ".join(NAMES))
    if name == "fixed":
        if policy:
            raise ValueError("controller_policy applies only to strategy controller")
        return {"name": "fixed"}
    from .controller import normalize_policy
    return {"name": "controller", **normalize_policy(policy, job_runner, job_timeout)}


def public_summary(config, journal):
    """Counts and enums only: the strategy, its controller rounds and what each chose, from the
    job's journal entries (decision and operation lines)."""
    strategy = config.get("strategy") or {"name": "fixed"}
    summary = {"name": strategy.get("name", "fixed")}
    if summary["name"] != "controller":
        return summary
    from .controller import CONSULTED
    rounds = [entry.get("result") or {} for entry in journal if entry.get("kind") == "decision"]
    ops = [entry for entry in journal if entry.get("kind") == "op"]
    consulted = [item for item in rounds if item.get("outcome") in CONSULTED]
    return {**summary, "max_rounds": strategy.get("max_rounds"), "rounds": len(consulted),
            "applied": sum(item.get("outcome") == "applied" for item in rounds),
            # Controller calls that ran (not the receipts of invalid, skipped or not triggered ones).
            "calls": sum(1 for op in ops if op.get("ref") and op.get("status") not in {"invalid", "skipped",
                                                                                       "not_triggered"}),
            "fixed_steps": sum(1 for op in ops if op.get("caller") == "strategy:fixed"),
            "tokens": sum(item.get("tokens") or 0 for item in consulted),
            "cached_input_tokens": sum(item.get("cached_input_tokens") or 0 for item in consulted),  # within tokens
            # A round whose correction reported no usage keeps the first answer's tokens, in part (controller._both).
            "usage_complete": all(type(item.get("tokens")) is int and item.get("usage_complete", True)
                                  for item in consulted),
            "seconds": round(sum(item.get("duration_seconds") or 0 for item in consulted), 3),
            "decisions": [{"round": item.get("round"), "outcome": item.get("outcome"),
                           "tools": [call.get("tool") for call in item.get("calls") or []][:20]}
                          for item in rounds][-40:]}
