# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job's records say beyond its steps, for a trajectory that a page replays.

A trajectory's steps, sessions, candidates and comparisons (nanolize.trajectory) say what a job did
and when. A page that shows the run at a chosen moment needs four things more, which this module
reads from the same saved records, without running or changing anything:

- ``graph``: the job's function graph as its run page has it (run_dashboard._function_graph): the
  capabilities with their parents, the checks of each capability with their tests and the
  original's result, and every round's result of every check. Beside it what places it in time:
  when the plan was made, when the baseline was first captured, when the test design ended
  (``designed`` marks the checks it added, which are part of the plan from then on), when each
  round's results came (``at``), and the capabilities of each scope (``scopes``).
- ``progress``: the records the job keeps of its freeze (the readiness audit, the baseline's and the
  leaf tests' counts, the designed tests), its limits and its counters, as the run page reads them
  (run_dashboard._job_progress).
- who works on what: each model session gets the ``capabilities`` it works on (a test designer its
  leaf, an author the capabilities of its scope or the ones its call names), so a page can mark them
  in the graph while the session runs.
- ``samples``: what is true only while it happens and is in no record afterwards: the job's status
  and phase and how far its long step is (a comparison's checks done, a capture's knockouts, a
  design's stage and round). One sample is added whenever a recording finds them changed, so a run
  that is followed while it runs keeps them all, and a run recorded once has the last.

``public`` detail keeps of all this ids, counts, states and times, as it does of the journal, the
artifacts and the model sessions (the words of the run's public records are kept as written: see
trajectory): a capability keeps its id (a job's result names it by that id too) and loses its title,
its description, its features and its files; a check is named by its number (``check-7``), as public
detail counts checks and never names them; no test is named."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

MAX_SAMPLES = 20000  # a run followed every five seconds for a day, were every reading a change
MAX_HISTORY = 400    # the states of the leaves' own tests, one entry whenever a recording finds them changed


def _iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _ended(steps, tool):
    """When each call of ``tool`` that ran to its end did so, oldest first."""
    return [step["ended_at"] for step in steps if step.get("kind") == "call" and step.get("tool") == tool
            and step.get("status") == "ok" and step.get("ended_at")]


PUBLIC_NODE = ("in_scope", "required", "locked", "uncovered")
PUBLIC_CHECK = ("role", "group", "compare", "baseline", "baseline_status", "mixed", "usable", "uninspected", "designed", "tests_total")


def graph(job_dir, steps, candidates, comparisons, detail="owner", previous=None, now=None):
    """The job's function graph with what places it in time (see the module); None for a job without a plan.

    ``previous``: the graph an earlier recording of the same run holds, and ``now`` the time of this one. Which
    leaves have no valid test of their own (``leaf_test``) changes while the contract is frozen: the first
    baseline finds them, the test design closes most. The job keeps the newest state only, so each recording
    that finds another one adds it to ``history`` ({at, leaf_test: {capability: state}}), as samples keep a
    step's progress: a run that was followed is replayed with the state of each moment, and a run recorded
    once has its last (a page then shows it from the last capture of the baseline on)."""
    from . import run_dashboard as rd
    from .trajectory import _later
    job_dir = Path(job_dir)
    if not (job_dir / "plan.json").is_file():
        return None
    try:
        found = rd._function_graph(job_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not found.get("nodes"):
        return None
    record = rd._maybe(job_dir / "designed-tests.json") or {}
    designed = {item.get("check") for key in ("accepted", "pinned") for item in record.get(key) or [] if isinstance(item, dict)}
    by_attempt = {row.get("attempt"): row for row in candidates if isinstance(row.get("attempt"), int)}
    compared = {row["id"]: row for row in comparisons}
    rounds = []
    for item in found["rounds"]:
        # When the round's results came: the end of its candidate's comparison (the full one of a complete round),
        # as the journal times it; else the time its record was written, which a copy of the state may not keep.
        candidate = by_attempt.get(item["n"])
        its = [compared[name] for name in (candidate or {}).get("comparisons") or [] if name in compared]
        full = [row for row in its if row.get("scope") == "full"]
        chosen = (full or its)[-1] if (full if item.get("complete") else its) else None
        at = _later(chosen["at"], chosen.get("seconds") or 0) if chosen and chosen.get("at") else None
        if at is None:
            for name in ("verification.json", "targeted-verification.json"):
                try:
                    at = _iso((job_dir / "attempts" / str(item["n"]) / name).stat().st_mtime)
                    break
                except OSError:
                    continue
        rounds.append({**item, "at": at, "candidate": (candidate or {}).get("id")})
    members = (rd._cached(job_dir / "plan.json", rd._partition) or {}).get("members") or {}
    checks = [{**check, "designed": check["name"] in designed} for check in found["checks"]]
    nodes = found["nodes"]
    scopes = {scope: list(ids) for scope, ids in members.items()}
    if detail == "public":
        # What stays is listed, key by key: a field a later version adds to a node or a check is not public by itself.
        alias = {check["name"]: "check-%d" % number for number, check in enumerate(checks, 1)}
        state = lambda value: value if isinstance(value, str) and len(value) <= 40 else None
        checks = [{**{key: check.get(key) for key in PUBLIC_CHECK}, "name": alias[check["name"]], "adapts": alias.get(check.get("adapts")),
                   "capabilities": list(check.get("capabilities") or []), "tests": [], "named": [], "baseline_failed_tests": []}
                  for check in checks]
        rounds = [{**item, "checks": {alias[name]: {"status": state(result.get("status"))} for name, result in item["checks"].items()
                                      if name in alias}} for item in rounds]
        nodes = [{**{key: node.get(key) for key in PUBLIC_NODE}, "id": node["id"], "label": node["id"], "parent": node.get("parent"),
                  "leaf_test": state(node.get("leaf_test")), "depends_on": list(node.get("depends_on") or []),
                  "features": [], "files": [], "leaf_test_problems": []} for node in nodes]
    history = [entry for entry in (previous or {}).get("history") or [] if isinstance(entry, dict) and isinstance(entry.get("leaf_test"), dict)]
    states = {node["id"]: node["leaf_test"] for node in nodes if isinstance(node.get("leaf_test"), str)}
    if not history or history[-1]["leaf_test"] != states:
        history.append({"at": now or datetime.now(timezone.utc).isoformat(), "leaf_test": states})
    captures, designed_at = _ended(steps, "capture_baseline"), (_ended(steps, "design_leaf_tests") or [None])[-1]
    return {"nodes": nodes, "checks": checks, "rounds": rounds, "truncated": found.get("truncated") is True,
            "provisional": found.get("provisional") is True,
            "planned_at": next(iter(_ended(steps, "create_workspace")), None),
            "baselined_at": next(iter(captures), None),
            "designed_at": designed_at,
            # The baseline captured again with the designed tests: from then on their results on the original are known.
            "rebaselined_at": next((at for at in captures if designed_at and at > designed_at), None),
            "sealed_at": next(iter(_ended(steps, "seal_contract")), None),
            "history": history[-MAX_HISTORY:], "scopes": scopes}



PUBLIC_FREEZE = ("readiness", "baseline", "designed_tests", "checkpoint")


def progress(job_dir, config, journal, status, detail="owner"):
    """The job's records of its freeze, its limits and its counters, as the run page reads them; {} where they
    cannot be read."""
    from . import run_dashboard as rd
    try:
        found = rd._job_progress(Path(job_dir), config, journal, running=status in {"queued", "running"}, status=status)
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    kept = {key: found[key] for key in ("freeze", "limits", "counters", "quality", "unresolved", "export", "scope_check")
            if found.get(key) is not None}
    if detail == "public":
        freeze = kept.get("freeze") or {}
        leaves = freeze.get("leaf_tests") or {}
        kept = {"limits": kept.get("limits"), "counters": kept.get("counters"),
                "freeze": {**{key: freeze.get(key) for key in PUBLIC_FREEZE},
                           "leaf_tests": {key: value for key, value in leaves.items() if key != "missing_ids"} or None}}
    return kept


def working(job_dir, steps, sessions, history, members):
    """Give each session the ``capabilities`` it works on, where the job's records say them: a test designer the
    leaf its directory is named after (with its ``round``), an author of a parallel group the capabilities of its
    request (its scope's, or the ones the request names), an author called by itself those of its call
    (run_dashboard._call_writes). ``members``: the capabilities of each scope."""
    from . import leaf_test_design as design
    from . import run_dashboard as rd
    job_dir = Path(job_dir)
    leaves = [capability for values in members.values() for capability in values]
    places = {}
    try:
        for number, leaf, batch, runners in design.session_directories(job_dir / "design", leaves):
            for runner in runners:
                places[runner.relative_to(job_dir).as_posix()] = (leaf, number, batch)
    except (OSError, ValueError):
        pass
    try:
        alone = rd._call_writes(job_dir, history)
    except (OSError, ValueError, KeyError, TypeError):
        alone = {}
    grouped = {}  # workspace id -> the capabilities of the request that wrote in it
    for op in history:
        result = op.get("result") if isinstance(op.get("result"), dict) else {}
        for entry in result.get("requests") or [] if op.get("tool") == "run_parallel_agents" else []:
            if not isinstance(entry, dict) or not isinstance(entry.get("workspace_id"), str):
                continue
            named = entry.get("capabilities") if isinstance(entry.get("capabilities"), list) else members.get(entry.get("scope"))
            grouped[entry["workspace_id"]] = [value for value in named or [] if isinstance(value, str)][:rd.MAX_SCOPE_CAPABILITIES]
    for session in sessions:
        where = str(session.get("where") or "")
        if where in places:
            leaf, number, batch = places[where]
            session.update(capabilities=[leaf], round=number, **({"batch": batch} if batch > 1 else {}))
        elif session.get("role") == "author":
            workspace = next((part for part in where.split("/") if part.startswith("workspace-")), None)
            found = grouped.get(workspace) if workspace else alone.get(session.get("step"))
            if found:
                session["capabilities"] = list(found)
    return sessions


def samples(public, previous, now):
    """The samples of a job's passing state (see the module): ``previous`` and, where the job's record says
    something else than the last of them did, one more, taken at ``now``."""
    from . import run_dashboard as rd
    kept = [item for item in previous or [] if isinstance(item, dict)]
    current = {"status": public.get("status"), "phase": public.get("phase")}
    far = rd._step_progress(public)
    if far:
        current["step_progress"] = far
    last = {key: value for key, value in kept[-1].items() if key != "at"} if kept else None
    if last is None or json.dumps(last, sort_keys=True) != json.dumps(current, sort_keys=True):
        kept.append({"at": now, **current})
    return kept[-MAX_SAMPLES:]
