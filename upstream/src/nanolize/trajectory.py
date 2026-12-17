# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A run's trajectory: one structured, portable record of what a nanolize run did.

A run leaves its records in a state directory: what the host agent reported to the run page, the
job's journal (``operations.jsonl``), its ledger of artifacts, its public record with the newest
hundred events, one record for every model call, and more. They are many files of several shapes,
some are bounded (the events), and ``reset`` removes all of them. ``record`` reads them, and only
reads, into one JSON document with a version. The document stays when the state is gone, and a
page (trajectory_site), a script or an agent reads it without knowing how a job directory is laid
out. docs/trajectory.md is the reference of its fields.

What it holds, oldest first wherever there is an order:

  ``run``          what the host agent reported of discovery and the selection (the run page's record)
  ``job``          the job: its status, its settings as numbers and names, its public result
  ``steps``        everything the job did: each worker launch, each controller round (its reason, what
                   it was advised, the calls it chose, what it cost) and each tool call (who chose it,
                   its parameters and result as the journal keeps them, the candidate it ran on, what
                   its artifacts say in a few fields)
  ``visits``       the path through the stages as the run page draws it (laps)
  ``sessions``     every model session: its role, time, tokens and cost, and the step it belongs to
  ``candidates``, ``comparisons``: every candidate and every comparison with the original
  ``events``       the job's events, also those its public record no longer holds (see below)
  ``owner``        the controller's questions with the owner's answers, the checks it flagged, its open questions
  ``draft``        for the main job of a pair: the same parts of its draft job
  ``totals``, ``sources``: the sums, and which records were read or missing

Two levels of detail. ``owner`` (the default) keeps what an agent wrote (a round's reason, the
instructions of an author call) and each call's parameters and result as journaled, with the names
of files and checks, and the job's result as the job wrote it: with each performance claim's
place in the project, the words it quotes there, what is measured and how the project runs it.

``public`` keeps two kinds of things. What the run's public records hold in words, as written:
the run page's record (the stages the host agent reported, with their summaries, steps, metrics
and events) and the job's public record (its events, an error, why it waits, the names that record
itself gives, its result), and with them the first characters of what the controller asked its
owner or flagged and, of each round, where the job stood against delivery with the tool's sentence
of why nothing can be delivered and of what went stale. A run page shows these to whoever opens
it, which is why they stay, and they can name files of the project or the scheduler's partitions.
And from the owner's records (the journal, the artifacts, the model sessions, the plan, the
function graph) ids, enums, counts and times. Of the result's performance it keeps what is listed
(_public_result): of a claim how it ended, never where it stands or what it quotes. So a public
trajectory is read before it is shared.

Beyond the words a claim quotes in ``owner`` detail neither holds a file's content, and neither a
check's command or output, an environment or a credential, and paths under the state directory,
the repository and the home directory are written with a placeholder.

Recording again into the same file keeps what the state no longer has: a job's public record holds
its newest hundred events, so a trajectory recorded while the job runs (``follow``) holds them all,
and one recorded only at the end holds the last hundred.

A trajectory says what was done. It is no evidence of preserved behavior beyond what its
comparisons observed, and it makes no claim of semantic equivalence.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import __version__
from .records import MAX_COMPARISON_BYTES, RecordTooLarge, read_json, write_json

KIND = "nanolize.trajectory"
SCHEMA_VERSION = 1
DETAILS = ("owner", "public")
JOB_ID = re.compile(r"[a-f0-9]{32}\Z")
ENDED = frozenset({"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled", "draft_ready"})
MAX_TEXT = 20000    # a longer text of a record is cut here, and says so
MAX_NAMES = 200     # names of files or checks one summary lists; the count says how many there were
MAX_SESSIONS = 5000  # call records read from one job directory
# Directories of a job that hold no call record: code, archives and what the tools keep for themselves.
NO_CALLS = frozenset({"worktree", "original-worktree", "authoring", "candidates", "checkpoints", "baselines", "artifacts",
                      "attempts", "plans", "source-reference", "workspace", "tree", "launches", "requests", ".git",
                      "knowledge", "claude-session", "agy-session", "scope-baseline"})
LIMITATIONS = (
    "A trajectory records what a run did; it is no evidence of preserved behavior beyond what its comparisons observed.",
    "Passing checks is evidence for the exercised cases, not proof of semantic equivalence.",
    "Times of role sessions without a recorded clock are read from their record's file time.",
    "A cost is what a runner reported; a session that was stopped reports none, so a total is a lower bound.",
    "The function graph of an earlier moment is the recorded graph with the results known by then; what a plan changed later is shown as recorded.",
    "How far a long step was is known only for the moments a recording was made while it ran.",
)


# ---------------------------------------------------------------- small helpers

def _now():
    return datetime.now(timezone.utc).isoformat()


def _time(value):
    """A record's time (ISO 8601 with a zone) as a datetime, or None."""
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) and value else None
    except ValueError:
        return None
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def _later(value, seconds):
    """The time ``seconds`` after ``value`` (before it, when negative), or None when either is unknown."""
    moment = _time(value)
    if moment is None or type(seconds) not in (int, float):
        return None
    return (moment + timedelta(seconds=seconds)).isoformat()


def _epoch(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if type(value) in (int, float) else None


def _between(start, end):
    """Seconds from ``start`` to ``end``, or None."""
    first, last = _time(start), _time(end)
    return round((last - first).total_seconds(), 3) if first is not None and last is not None else None


def _number(value):
    return value if type(value) in (int, float) else None


def _list(value):
    return value if isinstance(value, list) else []


def _dict(value):
    return value if isinstance(value, dict) else {}


def _clip(value, limit=MAX_TEXT):
    """A text of a record, cut at ``limit`` with a note that says how much was left out."""
    if not isinstance(value, str):
        return None
    return value if len(value) <= limit else value[:limit] + "\n[… " + str(len(value) - limit) + " more characters]"


def _load(sources, name, path):
    """The JSON object at ``path``, or None; ``sources`` keeps whether it was read, missing or unreadable."""
    try:
        value = read_json(path)
    except FileNotFoundError:
        sources.setdefault(name, "missing")
        return None
    except (OSError, ValueError):
        sources[name] = "unreadable"
        return None
    sources[name] = "read"
    return value


def _lines(sources, name, path):
    """The JSON objects of a file of one object a line; a line that is none is skipped."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        sources.setdefault(name, "missing")
        return []
    except OSError:
        sources[name] = "unreadable"
        return []
    sources[name] = "read"
    found = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


_ARTIFACTS = {}  # (path, modification time, size) -> the summary made of it: an artifact is never rewritten


def _artifact(job_dir, identifier, build, too_large=None):
    """build(content) of the job's artifact ``identifier``, or None when it cannot be read. A large
    report is read once for each summary of it, however often a job is recorded (follow).

    An artifact is read with the bound a comparison has (records.MAX_COMPARISON_BYTES): the job that
    saved it read it without one, and a comparison of more than the general bound was left out of
    the trajectory, whose last readable comparison then stood as its last. For one over that bound
    too, ``too_large(its bytes)`` is returned where the caller gives it: what stands in the
    summary's place (_unread_comparison)."""
    path = Path(job_dir) / "artifacts" / (str(identifier) + ".json")
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size, build)
    if key not in _ARTIFACTS:
        try:
            _ARTIFACTS[key] = build(read_json(path, limit=MAX_COMPARISON_BYTES))
        except RecordTooLarge as error:
            return too_large(error.size) if too_large else None
        except (OSError, ValueError):
            return None
        while len(_ARTIFACTS) > 4000:
            _ARTIFACTS.pop(next(iter(_ARTIFACTS)))
    return _ARTIFACTS[key]


# ---------------------------------------------------------------- where the records are

def _state_of(job_dir):
    """The state directory a job directory lies in (<state>/jobs/jobs/<job id>), or None."""
    parents = job_dir.parents
    return parents[2] if len(parents) > 2 and job_dir.parent.name == "jobs" and parents[1].name == "jobs" else None


def _job_of_run(state, run):
    """The job directory of the run page's record ``run``, or None before a job exists (the run page's rule:
    the newest main job of the review the run is linked to)."""
    from .run_dashboard import _latest_job
    review = run.get("review_id")
    if not isinstance(review, str) or not JOB_ID.fullmatch(review):
        return None
    try:
        found = _latest_job(state, review, run.get("linked_epoch"))
    except (KeyError, ValueError, OSError, TypeError):
        return None
    return state / "jobs" / "jobs" / found[1] if found else None


def _runs(state):
    """The run records of a state directory, newest first: (run id, record)."""
    found = []
    for path in sorted((state / "runs").glob("*/run.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            found.append((path.parent.name, read_json(path)))
        except (OSError, ValueError):
            continue
    return found


def locate(job_dir=None, state_root=None, run_id=None, job_id=None):
    """Where a run's records are: ``(state directory or None, run id or None, job directory or None)``.

    A job is named by its directory, or by its id or its run in a state directory; a state directory
    alone names its newest run. A run that has no job yet has no job directory, and a job that was
    not started from a run page (or whose state directory is not around it) has no run."""
    if job_dir is not None:
        if state_root is not None or run_id is not None or job_id is not None:
            raise ValueError("Name a job by its directory, or by a state root with a run or a job id, not both")
        job_dir = Path(job_dir).expanduser().resolve()
        if not (job_dir / "config.json").is_file():
            raise ValueError("No job in this directory (no config.json): " + str(job_dir))
        state = _state_of(job_dir)
        run = next((key for key, value in _runs(state) if _job_of_run(state, value) == job_dir), None) if state else None
        return state, run, job_dir
    if state_root is None:
        raise ValueError("Name a job directory or a state root")
    state = Path(state_root).expanduser().resolve()
    if not state.is_dir():
        raise ValueError("No such state directory: " + str(state))
    if job_id is not None:
        if run_id is not None:
            raise ValueError("Name a run or a job, not both")
        if not JOB_ID.fullmatch(str(job_id)):
            raise ValueError("A job id is 32 hexadecimal characters")
        return locate(job_dir=state / "jobs" / "jobs" / job_id)
    runs = _runs(state)
    if run_id is None:
        if not runs:
            raise ValueError("No nanolize run in this state directory yet: " + str(state))
        run_id = runs[0][0]
    run = next((value for key, value in runs if key == run_id), None)
    if run is None:
        raise ValueError("No such run in this state directory: " + str(run_id))
    return state, run_id, _job_of_run(state, run)


# ---------------------------------------------------------------- the run page's record

def _run(state, run_id, sources):
    """What the host agent reported: the two stages before the job, their steps, numbers and events."""
    record = _load(sources, "run.json", state / "runs" / run_id / "run.json")
    if record is None:
        return None
    stages = {}
    for name in ("discover", "scope"):
        stage = _dict(_dict(record.get("stages")).get(name))
        stages[name] = {"status": stage.get("status") or "pending",
                        **{key: stage[key] for key in ("summary", "updated_at") if isinstance(stage.get(key), str)},
                        **({"metrics": [{"label": str(row.get("label")), "value": str(row.get("value"))}
                                        for row in _list(stage.get("metrics")) if isinstance(row, dict)]}
                           if _list(stage.get("metrics")) else {}),
                        **({"steps": [{key: row[key] for key in ("id", "label", "status") if isinstance(row.get(key), str)}
                                      for row in _list(stage.get("steps")) if isinstance(row, dict)]}
                           if _list(stage.get("steps")) else {})}
    return {"run_id": run_id, "project": record.get("project"), "created_at": record.get("created_at"),
            "language": record.get("language") if record.get("language") in ("en", "zh-CN") else "en",
            "stages": stages,
            "events": [{key: event.get(key) for key in ("time", "stage", "status", "message")}
                       for event in _list(record.get("events")) if isinstance(event, dict)]}


# ---------------------------------------------------------------- the job

def _runner(argv):
    """What a runner command is, in a word: the adapter module it starts, the program it runs, or
    ``custom``; ``default`` for a job that names none (the built-in command). Never the command."""
    if argv is None:
        return "default"
    if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
        return "custom"
    from .runners import started_module
    try:
        started = started_module(argv)
    except (IndexError, ValueError, TypeError):
        started = None
    if started and re.fullmatch(r"nanolize\.runners\.[a-z_]+", started.get("module") or ""):
        return started["module"]
    name = Path(argv[0]).name
    return name if name in {"codex", "claude", "agy"} else "custom"


def _settings(config):
    """The job's settings as numbers, switches and names: what the owner configured, without a command,
    a path or an environment."""
    strategy, validation = _dict(config.get("strategy")), _dict(config.get("check_validation"))
    manifest, selection = _dict(config.get("manifest")), _dict(config.get("selection"))
    keep = lambda value, keys: {key: value[key] for key in keys if key in value and not isinstance(value[key], (dict, list))}
    return {
        "strategy": {"name": strategy.get("name", "fixed"),
                     **keep(strategy, ("max_rounds", "max_failures", "max_parallel_agents", "owner_attends", "evidence_reuse",
                                       "run_timeout", "total_seconds", "total_tokens")),
                     **({"parallel": keep(_dict(strategy["parallel"]), ("enabled", "max_agents", "speculation", "widen"))}
                        if isinstance(strategy.get("parallel"), dict) else {})},
        **keep(config, ("mode", "scope_policy", "retain_percent", "size_target_policy", "max_attempts",
                        "max_optimization_attempts", "job_timeout", "runner_timeout")),
        "check_executor": keep(_dict(config.get("check_executor")), ("kind", "workers")),
        "execution_backend": keep(_dict(config.get("execution_backend")), ("kind",)),
        "runners": {"author": _runner(config.get("runner_argv")), "controller": _runner(strategy.get("runner_argv")),
                    **({"test_agents": _runner(validation.get("runner_argv"))} if validation else {})},
        "checks": {"behavior": len(_list(manifest.get("checks"))), "delivery": len(_list(config.get("candidate_checks"))),
                   "installation": len(_list(config.get("installation_checks"))),
                   "preparation": len(_list(config.get("prepare_checks")))},
        "capabilities": {"declared": len(_list(manifest.get("capabilities"))),
                         "excluded": len(_list(selection.get("excluded")))},
        **({"leaf_tests": keep(validation, ("design", "facts", "strict", "knockout_scope", "repetitions", "max_workers"))}
           if validation else {}),
        "performance": "performance" in config,
        "task_effort": _dict(config.get("task_effort")).get("enabled") is True,
        "runtime": _dict(config.get("runtime")).get("version"),
        # A job its owner took onto other nanolize code (execution._adopt_runtime) ran on more than one: the
        # codes it ran on before, oldest first, each with the time it was left. No job else has the key.
        **({"runtime_history": history} if (history := [
            {"version": str(entry.get("version")), "digest": str(entry.get("digest"))[:12], "left": str(entry.get("left")),
             **({"started": False} if entry.get("started") is False else {})}  # a code no worker of which started
            for entry in _list(_dict(config.get("runtime")).get("history")) if isinstance(entry, dict)]) else {}),
    }


def _events(public, previous=(), named=()):
    """The job's events: those an earlier recording held and the public record no longer does, then the
    record's (it keeps its newest hundred). ``named``: the paths a trajectory writes with a placeholder,
    as the earlier recording wrote its events."""
    current = [{key: event[key] for key in ("time", "phase", "message", "codes") if key in event}
               for event in _list(_dict(public).get("events")) if isinstance(event, dict)]
    return _merged([event for event in previous if isinstance(event, dict)], _scrub(current, named))


def _merged(earlier, current):
    """``earlier`` followed by what ``current`` adds to it. Both are ordered by time and ``current`` is the
    newest part of the whole, so what it adds starts after the last event the two share."""
    if not earlier:
        return current
    key = lambda event: json.dumps(event, sort_keys=True, default=str)
    known = {key(event) for event in earlier}
    first_new = next((index for index, event in enumerate(current) if key(event) not in known), len(current))
    return earlier + current[first_new:]


# ---------------------------------------------------------------- what artifacts say, in a few fields

def _agent_summary(detail):
    def build(content):
        changes, overlap = _dict(content.get("changes")), _dict(content.get("original_overlap"))
        counts = _dict(changes.get("counts")) or {key: value for key, value in changes.items() if _number(value) is not None}
        files = _dict(changes.get("files"))
        return {"role": content.get("role"), "mode": content.get("mode"), "status": content.get("status") or content.get("outcome"),
                "exit_code": content.get("exit_code"), "seconds": _number(content.get("seconds")),
                "attempt": _number(content.get("attempt")), "source": content.get("source"),
                "workspace": content.get("workspace_id"),
                "changes": {key: counts.get(key) for key in ("added", "modified", "removed") if _number(counts.get(key)) is not None},
                **({"overlap": {key: overlap[key] for key in ("call", "drafts", "limit_percent", "function_limit_percent")
                                if key in overlap}} if overlap else {}),
                **({"files": {key: [str(name) for name in _list(files.get(key))[:MAX_NAMES]]
                              for key in ("added", "modified", "removed") if _list(files.get(key))},
                    "instruction": _clip(content.get("instruction")) or None,
                    "problem": _clip(content.get("problem"), 2000)} if detail == "owner" else {})}
    return build


_NOT_PASSED = frozenset({"passed", "checks_passed", "out_of_scope"})


def _verification_summary(detail):
    def build(content):
        size, tests = _dict(content.get("actual_size")), _dict(content.get("tests"))
        checks = [check for check in _list(content.get("checks")) if isinstance(check, dict)]
        failed = [check for check in checks if check.get("status") not in _NOT_PASSED and check.get("scope") != "retired"]
        return {"scope": content.get("verification_scope") or "full", "status": content.get("status"),
                "budget_status": content.get("budget_status"),
                "checks": {"total": len(checks), "passed": sum(check.get("status") in {"passed", "checks_passed"} for check in checks),
                           "not_passed": len(failed),
                           **{key: tests[key] for key in ("retained", "retired", "not_run") if _number(tests.get(key)) is not None}},
                "size": {key: size[key] for key in ("total_tokens", "source_tokens", "configuration_tokens", "baseline_tokens",
                                                    "target_tokens", "target_percent", "retained_percent", "source_files",
                                                    "source_lines") if _number(size.get(key)) is not None}
                        | {"complete": size.get("complete") is True},
                **({"not_passed": [{"name": str(check.get("name"))[:200], "status": str(check.get("status"))[:60],
                                    "capabilities": [str(item)[:80] for item in _list(check.get("capabilities"))[:20]]}
                                   for check in failed[:MAX_NAMES]]} if detail == "owner" else {})}
    return build


def _candidate_summary(content):
    made, archive = _dict(content.get("made")), _dict(content.get("archive"))
    group = _dict(made.get("group"))
    parts = lambda key, field: [{"id": item.get(field), "files": _number(item.get("files")),
                                 **({"since": item["changed_since"]} if isinstance(item.get("changed_since"), str) else {}),
                                 **({"request": item["request"]} if type(item.get("request")) is int else {})}
                                for item in _list(made.get(key))[:40] if isinstance(item, dict)]
    return {"attempt": _number(content.get("attempt")), "commit": str(content.get("commit") or "")[:12] or None,
            "contract": content.get("contract"), "files": len(_dict(archive.get("files"))),
            "made": {"by": made.get("by"), "mode": made.get("mode"), "reason": _clip(made.get("reason"), 2000),
                     "restored_from": made.get("restored_from"),
                     **({"parts": parts("parts", "candidate_id")} if _list(made.get("parts")) else {}),
                     **({"workspaces": parts("workspaces", "workspace_id")} if _list(made.get("workspaces")) else {}),
                     **({"group": {key: group[key] for key in ("operation", "kind", "request") if key in group}} if group else {})}}


def _installation_summary(content):
    results = [item for item in _list(content.get("results")) if isinstance(item, dict)]
    return {"status": content.get("status"), "checks": len(results),
            "passed": sum(item.get("status") == "passed" for item in results)}


def _checks_summary(content):
    results = [item for item in _list(content.get("results") or content.get("checks")) if isinstance(item, dict)]
    return {"all_passed": content.get("all_passed") if isinstance(content.get("all_passed"), bool) else None,
            "checks": len(results), "passed": sum(item.get("status") == "passed" for item in results)}


def _baseline_summary(content):
    checks = [item for item in _list(content.get("checks")) if isinstance(item, dict)]
    return {"status": content.get("status"), "verification_status": content.get("verification_status"),
            "checks": len(checks), "passed": sum(item.get("status") == "passed" for item in checks)}


def _delivery_summary(content):
    result, acceptance = _dict(content.get("result")), _dict(content.get("acceptance"))
    return {"reason": _clip(content.get("reason"), 2000), "summary": _clip(result.get("summary"), 2000),
            "outcome": acceptance.get("outcome"), "failed": acceptance.get("failed") is True,
            "gaps": [str(gap)[:80] for gap in _list(acceptance.get("gaps"))[:40]]}


def _unread_comparison(result):
    """too_large(bytes): what stands for a comparison whose record is too large to read (_artifact), made of
    the journal's line of the call that saved it (``result``: job_tools.verify.observe_behavior). It says
    that the record was not read and how large it is (``unreadable``), and what the call returned of the
    comparison: its scope, its outcome as ``status``, and the size it measured where the line has it (a
    controller job's). It has no counts of checks: the line names failed checks by id and counts no total.
    So the comparison is in the trajectory at its place, and no earlier one is taken for the last."""
    size = _dict(result.get("size"))
    told = {"scope": result.get("scope") if result.get("scope") in ("full", "targeted") else "full",
            "status": result.get("outcome") if isinstance(result.get("outcome"), str) else None,
            **({"budget_status": size["status"]} if isinstance(size.get("status"), str) else {}),
            **({"size": {key: size[key] for key in ("total_tokens", "baseline_tokens", "target_tokens", "retained_percent")
                         if _number(size.get(key)) is not None} | {"complete": size.get("complete") is True}} if size else {})}
    return lambda count: {"unreadable": {"reason": "too_large", "bytes": count}, **told}


def _records(job_dir, references, detail, result=None):
    """What the artifacts a call saved say, by artifact id: a few fields of each kind that has a summary.
    ``result``: what the call returned with its outcome, as its journal line holds them, which stands
    for a comparison whose record is too large to read (_unread_comparison)."""
    summaries = {"agent": _AGENT[detail], "verification": _VERIFICATION[detail], "candidate": _candidate_summary,
                 "installation": _installation_summary, "checks": _checks_summary, "baseline": _baseline_summary,
                 "delivery": _delivery_summary}
    found = {}
    for reference in references:
        build = summaries.get(reference.get("kind"))
        summary = _artifact(job_dir, reference["id"], build, _unread_comparison(_dict(result))
                            if reference.get("kind") == "verification" else None) if build else None
        if summary is not None:
            found[reference["id"]] = {"kind": reference["kind"], **(summary if detail == "owner" else _unworded(summary))}
    return found


def _unworded(summary):
    """A summary without the reasons an agent gave (a candidate's, a delivery's), for ``public`` detail. A copy:
    a summary is kept for the next recording, which may be the owner's."""
    return {key: ({name: item for name, item in value.items() if name != "reason"} if key == "made" and isinstance(value, dict) else value)
            for key, value in summary.items() if key not in ("reason", "summary")}


_AGENT = {detail: _agent_summary(detail) for detail in DETAILS}
_VERIFICATION = {detail: _verification_summary(detail) for detail in DETAILS}


# ---------------------------------------------------------------- steps

def _catalog():
    """The names a reader needs: the stages, the actors, and each tool's title, stage and actor (the run
    page's catalog, run_flow.catalog)."""
    from . import run_flow
    catalog = run_flow.catalog()
    return {"stages": [{key: stage[key] for key in ("id", "title", "does")} for stage in catalog["stages"]],
            "actors": [{key: actor[key] for key in ("id", "title", "kind", "does")} for actor in catalog["actors"]],
            "tools": {name: {key: entry[key] for key in ("title", "stage", "actor", "moves", "query", "summary")}
                      for name, entry in catalog["tools"].items()},
            "host_steps": dict(catalog["host_steps"])}


def _references(op):
    return [{"id": item["id"], "kind": item.get("kind")} for item in _list(op.get("artifacts"))
            if isinstance(item, dict) and isinstance(item.get("id"), str)]


def _steps(job_dir, config, journal, status, detail):
    """The job's journal as steps, oldest first: worker launches, controller rounds, tool calls and the
    owner's writes, and for a job that has not ended the calls of its newest round that wait their turn."""
    from . import run_flow
    from .job_tools import OWNER, _operations, operation_id
    strategy = _dict(config.get("strategy")).get("name", "fixed")
    session = max((entry.get("session", 0) for entry in journal if entry.get("kind") == "session"), default=0)
    operations = _operations(journal, session)
    chosen = {(entry["result"].get("round"), index): call for entry in journal
              if entry.get("kind") == "decision" and isinstance(entry.get("result"), dict)
              for index, call in enumerate(run_flow._planned(entry["result"]))}
    rows, receipts = [], set()
    for op in operations:
        ref = _dict(op.get("ref"))
        receipts.add((ref.get("round"), ref.get("index")))
        identifier = operation_id(op)
        started = re.fullmatch(r"op-(\d+)", identifier)
        order = int(started.group(1)) if started else op.get("seq", 0)
        references = _references(op)
        if op.get("kind") == OWNER:
            rows.append((order, {"kind": "owner", "id": identifier, "name": op.get("tool") or "authorize", "at": op.get("time"),
                                 "artifacts": references}))
            continue
        name = str(op.get("tool") or "?")
        entry, outcome = run_flow._tool(name), op.get("outcome") or op.get("status")
        result = _dict(op.get("result"))
        off = outcome in run_flow.OFF or outcome == "not_run" and result.get("reason") == "not_configured"
        cleared = op.get("status") == "ok" and run_flow._cleared(name, result)
        call = chosen.get((ref.get("round"), ref.get("index"))) if "index" in ref else None
        when = run_flow.condition(call)
        made = (result.get("candidate_id") if name == "run_parallel_agents" else
                next((item["id"] for item in references if item["kind"] == "candidate"), None))
        seconds = _number(op.get("duration_seconds"))
        tone = ("neutral" if op.get("status") == "running"
                else "warn" if op.get("status") in {"blocked", "invalid", "skipped", "interrupted", "stopped", "cancelled",
                                                    "not_triggered"}
                else "bad" if op.get("status") == "error" else "good" if cleared else run_flow.tone(outcome))
        step = {
            "kind": "call", "id": identifier, "seq": op.get("seq"), "session": op.get("session"), "tool": name,
            "stage": entry["stage"], "actor": entry["actor"], "by": run_flow._chosen_by(op.get("caller"), strategy),
            "moves": bool(entry["moves"]) and not off and op.get("status") != "not_triggered",
            **({"off": True} if off else {}),
            "round": _number(ref.get("round")), "index": _number(ref.get("index")),
            **({"follow": _number(ref.get("follow"))} if "follow" in ref else {}),
            **({"when": when} if when else {}),
            "started_at": op.get("started_at"), "seconds": seconds, "ended_at": _later(op.get("started_at"), seconds),
            "status": op.get("status"), "outcome": outcome, "tone": tone,
            **({"background": True} if op.get("background") is True else {}),
            "candidate": op.get("candidate"), "made": made, "artifacts": references,
            "detail": {**run_flow._detail(op.get("params"), result), **({"cleared": True} if cleared else {}),
                       **(run_flow._facts(name, result) if strategy == "controller" else {})},
            **({"params": op.get("params") if isinstance(op.get("params"), dict) else {}, "result": result,
                **({"error": _clip(str(op["error"]), 2000)} if op.get("error") else {})} if detail == "owner" else {}),
            "records": _records(job_dir, references, detail, {"outcome": outcome, **result})}
        rows.append((order, step))
    latest, consulted = None, {}
    for entry in journal:
        kind = entry.get("kind")
        if kind == "session":
            rows.append((entry.get("seq", 0), {"kind": "session", "id": "session-" + str(entry.get("session")),
                                               "session": entry.get("session"), "reason": entry.get("reason") or "start",
                                               "at": entry.get("time")}))
        result = entry.get("result") if kind == "decision" and isinstance(entry.get("result"), dict) else None
        if result is None:
            continue
        number, outcome = _number(result.get("round")), result.get("outcome")
        planned, seconds = run_flow._planned(result), _number(result.get("duration_seconds"))
        advice = _dict(result.get("advice"))
        latest = (entry.get("seq", 0), number, planned) if outcome == "applied" else None
        consulted[number] = consulted.get(number, 0) + 1
        calls = [{"tool": str(call.get("tool") or "?"),
                  **({"params": _dict(call.get("params"))} if detail == "owner"
                     else {"detail": run_flow._detail(call.get("params"), None)}),
                  **({"when": when} if (when := run_flow.condition(call)) else {}),
                  **({"request_id": call["request_id"]} if isinstance(call.get("request_id"), str) else {}),
                  **({"background": True} if call.get("background") is True else {}),
                  **({"dropped": True} if index >= len(_list(result.get("calls"))) else {})}
                 for index, call in enumerate(planned)]
        rows.append((entry.get("seq", 0), {
            "kind": "round", "id": "round-" + str(number) + ("" if consulted[number] == 1 else "." + str(consulted[number])),
            "seq": entry.get("seq"), "session": entry.get("session"), "round": number, "stage": None, "actor": "controller",
            "started_at": _later(entry.get("time"), -seconds if seconds is not None else None) or entry.get("time"),
            "seconds": seconds, "ended_at": entry.get("time"), "outcome": outcome,
            "tone": "neutral" if outcome == "applied" else "warn",
            "default": result.get("default"), "advice": advice or None,
            "followed": (calls[0]["tool"] == result.get("default")) if outcome == "applied" and calls else None,
            "tokens": _number(result.get("tokens")), "cached_input_tokens": _number(result.get("cached_input_tokens")),
            **({"usage_complete": False} if result.get("usage_complete") is False else {}),
            **({"follow": {key: _dict(result["follow"]).get(key) for key in ("until", "max_steps")}}
               if isinstance(result.get("follow"), dict) else {}),
            **({"corrected": True} if isinstance(result.get("correction"), dict) else {}),
            "calls": calls,
            **({"reason": _clip(result.get("reason")), "errors": [_clip(str(item), 2000) for item in _list(result.get("errors"))]}
               if detail == "owner" else {"errors": len(_list(result.get("errors")))}),
            **_round_context(job_dir, number)}))
    if latest and status not in ENDED:
        seq = max((order for order, _ in rows), default=0) + 1
        _, number, planned = latest
        for index, call in enumerate(planned):
            if (number, index) in receipts or not isinstance(call, dict):
                continue
            name = str(call.get("tool") or "?")
            entry = run_flow._tool(name)
            rows.append((seq + (index + 1) / 1000, {
                "kind": "call", "id": "round-" + str(number) + "-call-" + str(index + 1), "tool": name, "stage": entry["stage"],
                "actor": entry["actor"], "by": "controller", "moves": False, "round": number, "index": index,
                "status": "pending", "outcome": None, "tone": "neutral", "artifacts": [], "records": {},
                "detail": run_flow._detail(call.get("params"), None),
                **({"params": _dict(call.get("params"))} if detail == "owner" else {})}))
    steps = [step for _, step in sorted(rows, key=lambda row: row[0])]
    for position, step in enumerate(steps, 1):
        step["n"] = position
    return steps


def _round_context(job_dir, number):
    """Where the job stood against delivery when a round was asked, from the round's own context (the run
    page's reading of it, run_dashboard._round_context): enums, flags and ids, and two sentences of the
    tool, why nothing can be delivered (``reason``) and what went stale (a gap's ``stale``), 300 characters
    of each. The same at either detail: the run page shows them."""
    if type(number) is not int:
        return {}
    from .run_dashboard import _round_context as read
    path = Path(job_dir) / "controller" / "{:04d}".format(number) / "workspace" / "context.json"
    try:
        found = read(path) if path.is_file() and not path.is_symlink() else {}
    except (OSError, ValueError, TypeError, KeyError):
        found = {}
    return {"acceptance": found["acceptance"]} if found.get("acceptance") else {}


def _visits(steps, catalog):
    """The path through the stages as the run page draws it: consecutive steps of one stage are one
    visit, and a visit of an earlier stage than the one before it starts a new lap (run_flow._visits)."""
    order = {stage["id"]: index for index, stage in enumerate(catalog["stages"])}
    stages = [entry["stage"] for entry in catalog["tools"].values() if entry["stage"] in order]
    first = min(stages, key=order.get, default=None)
    visits, lap = [], 0
    for step in steps:
        stage = step.get("stage")
        moves = step["kind"] == "call" and step.get("moves") and stage in order
        current = visits[-1] if visits else None
        if not moves and current is None and first is not None:
            stage, moves = first, True
        if moves and (current is None or current["stage"] != stage):
            if current is not None and order[stage] < order[current["stage"]]:
                lap += 1
            current = {"stage": stage, "lap": lap, "steps": [], "started_at": None, "ended_at": None}
            visits.append(current)
        current["steps"].append(step["id"])
        step["visit"] = len(visits) - 1
        begun, ended = step.get("started_at") or step.get("at"), step.get("ended_at") or step.get("at")
        current["started_at"] = current["started_at"] or begun
        current["ended_at"] = ended or current["ended_at"]
    return visits


# ---------------------------------------------------------------- model sessions

def _usage(value):
    """Token counts under the names a trajectory uses, from a harness record's usage or a runner's."""
    value = _dict(value)
    total = value.get("total_tokens") if _number(value.get("total_tokens")) is not None else value.get("tokens")
    found = {"total": _number(total), "input": _number(value.get("input_tokens")),
             "cached_input": _number(value.get("cached_input_tokens")), "output": _number(value.get("output_tokens")),
             "reasoning_output": _number(value.get("reasoning_output_tokens"))}
    return {key: item for key, item in found.items() if item is not None}


def _call_records(job_dir, sources):
    """The harness's record of every role call under the job directory (effort_runner's run.json: the
    controller's rounds, the test agents): where it lies, its role, how it ended and what it used.

    A design that is taken again takes over the sessions an earlier call of it completed
    (design_sessions._taken): the directory of each gets the earlier session's receipt again, with
    ``taken_over``, no time and no usage, and no request beside it. No model ran for such a record,
    and the session that did run is the earlier call's, which has its own record. So it is no
    session here, as it is none in the job's own count (job_tools.freeze): it is in no list and in
    no sum, it is no session "without a cost", and ``sources`` say how many of the records read
    were such ("15 read, 4 taken over": 15 records, 4 of them taken over, so 11 sessions)."""
    found, taken = [], 0
    for directory, names, files in os.walk(job_dir):
        names[:] = sorted(name for name in names if name not in NO_CALLS and not name.startswith("report-site"))
        if Path(directory).relative_to(job_dir).parts[:1] == ("implementation-workspaces",):
            names[:] = []  # an author's workspaces hold no role call
        if "run.json" not in files or len(found) >= MAX_SESSIONS:
            continue
        path = Path(directory) / "run.json"
        try:
            record, stat = read_json(path, limit=4 * 1024 * 1024), path.stat()
        except (OSError, ValueError):
            continue
        if not isinstance(record.get("role"), str):
            continue
        if isinstance(record.get("taken_over"), dict):
            taken += 1
            continue
        settings, seconds = _dict(record.get("settings")), _number(record.get("duration_seconds"))
        ended = _epoch(stat.st_mtime)
        found.append({
            "role": record["role"], "where": Path(directory).relative_to(job_dir).as_posix(),
            "started_at": _later(ended, -seconds) if seconds is not None else None, "seconds": seconds, "ended_at": ended,
            "clock": "file_time", "status": record.get("status"), "exit_code": record.get("exit_code"),
            "model": settings.get("model"), "effort": settings.get("reasoning_effort"), "sandbox": settings.get("sandbox"),
            "tokens": _usage(record.get("usage")), "turns": _number(_dict(record.get("usage")).get("observed_turns")),
            **({"synthetic": True} if record.get("synthetic") is True else {}),
            **_adapter_beside(Path(directory) / "claude-session"),
            **_adapter_beside(Path(directory) / "agy-session")})
    sources["call records"] = str(len(found) + taken) + " read" + (", " + str(taken) + " taken over" if taken else "")
    return found


def _adapter_result(directory):
    """What a Claude Code adapter's record of one call says (runners._claude_session: metadata.json and
    result.json): model, effort, sandbox, turns and what the command line said the call cost."""
    try:
        metadata = read_json(Path(directory) / "metadata.json", limit=1024 * 1024)
    except (OSError, ValueError):
        return None
    try:
        result = read_json(Path(directory) / "result.json", limit=1024 * 1024)
    except (OSError, ValueError):
        result = {}
    return {"adapter": metadata.get("adapter"), "role": metadata.get("role"), "workspace": metadata.get("workspace"),
            "started": _number(metadata.get("started")), "seconds": _number(result.get("seconds")),
            "model": result.get("model") or metadata.get("model"), "effort": metadata.get("effort"),
            "sandbox": metadata.get("sandbox"), "exit_code": result.get("exit_code"),
            "usage": _dict(result.get("usage")), "cost_usd": _number(result.get("cost_usd")),
            "cost_complete": result.get("cost_complete") is True, "turns": _number(result.get("turns")),
            "attempts": len(_list(result.get("sessions"))) or None}


def _adapter_fields(found):
    """The fields an adapter's record adds to a session."""
    return {key: found[key] for key in ("model", "effort", "sandbox", "turns", "cost_usd", "attempts") if found.get(key) is not None} | (
        {"cost_complete": False} if found.get("cost_usd") is not None and not found.get("cost_complete") else {})


def _adapter_beside(directory):
    found = _adapter_result(directory) if directory.is_dir() else None
    return _adapter_fields(found) if found else {}


def _adapter_records(job_dir, roots):
    """The adapters' records of this job's calls under the directories ``roots`` (an adapter's
    ``record_dir``: one directory a call). A record is this job's when the workspace it names lies in
    the job directory."""
    found = []
    for root in roots:
        root = Path(root).expanduser()
        for directory in sorted(root.iterdir()) if root.is_dir() else []:
            record = _adapter_result(directory) if directory.is_dir() else None
            workspace = record and isinstance(record.get("workspace"), str) and Path(record["workspace"])
            if not workspace:
                continue
            try:
                inside = workspace.resolve().relative_to(job_dir)
            except (ValueError, OSError):
                continue
            found.append({**record, "inside": inside.as_posix()})
    return found


def _settings_records(config):
    """The ``record_dir`` of the Claude Code adapters the job's runner commands name (their --settings file),
    so that an owner need not name it again. Reads the settings files only; a file that cannot be read names none."""
    from .runners import started_module
    roots = []
    commands = [config.get("runner_argv"), _dict(config.get("strategy")).get("runner_argv"),
                _dict(config.get("check_validation")).get("runner_argv"), _dict(config.get("task_effort")).get("runner_argv")]
    for argv in commands:
        if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
            continue
        try:
            started = started_module(argv)
        except (IndexError, ValueError, TypeError):
            started = None
        if not started or not str(started.get("module") or "").startswith("nanolize.runners.") or "--settings" not in argv:
            continue
        index = argv.index("--settings")
        try:
            settings = json.loads(Path(argv[index + 1]).expanduser().read_text(encoding="utf-8"))
        except (IndexError, OSError, ValueError):
            continue
        directory = settings.get("record_dir") if isinstance(settings, dict) else None
        if isinstance(directory, str) and directory not in roots:
            roots.append(directory)
    return roots


def _sessions(job_dir, config, steps, call_records, sources):
    """Every model session of the job, oldest first, each with the step it belongs to: a controller's by
    its round, an author's and a test agent's by the call that was running when it ended."""
    sessions = _call_records(job_dir, sources)
    rounds = {step["round"]: step for step in steps if step["kind"] == "round"}
    for item in sessions:
        match = re.match(r"controller/(\d{4})/", item["where"] + "/")
        step = rounds.get(int(match.group(1))) if match else None
        if step is not None:
            # A round's decision line has the round's clock: the session ended when the round was recorded.
            item.update({"step": step["id"], "ended_at": step["ended_at"], "clock": "journal",
                         "started_at": _later(step["ended_at"], -item["seconds"]) if item["seconds"] is not None
                         else step["started_at"]})
    for line in _lines(sources, "author-usage.jsonl", job_dir / "author-usage.jsonl"):
        seconds = _number(line.get("duration_seconds"))
        sessions.append({"role": "author", "where": str(line.get("workspace") or "job"),
                         "started_at": _later(line.get("time"), -seconds) if seconds is not None else None,
                         "seconds": seconds, "ended_at": line.get("time"), "clock": "journal",
                         "status": line.get("status"), "exit_code": line.get("exit_code"), "tokens": _usage(line)})
    roots = list(dict.fromkeys(str(Path(root).expanduser().resolve()) for root in (*call_records, *_settings_records(config))))
    adapters = _adapter_records(job_dir, roots) if roots else []
    if roots:
        sources["adapter records"] = str(len(adapters)) + " of this job in " + str(len(roots)) + " directories"
    for record in adapters:
        _join(sessions, record)
    calls = [step for step in steps if step["kind"] == "call" and _time(step.get("started_at")) is not None]
    for item in sessions:
        if "step" not in item:
            item["step"] = _call_of(calls, item)
    sessions.sort(key=lambda item: (item.get("started_at") or item.get("ended_at") or "", item["role"]))
    for number, item in enumerate(sessions, 1):
        item["id"] = "s" + str(number)
    return sessions


def _adapter_role(record):
    return "author" if record["adapter"] == "author" else "controller" if record["adapter"] == "controller" else record.get("role")


def _join(sessions, record):
    """Add an adapter's record to the session it is the record of: the one of its role in its workspace
    whose time is nearest (within two minutes), or a session of its own when the job's records name none."""
    role, started = _adapter_role(record), _epoch(record["started"])
    ended = _later(started, record["seconds"]) if record["seconds"] is not None else None
    place = record["inside"]
    workspace = ("job" if place == "authoring" else place.split("/")[1] if place.startswith("implementation-workspaces/")
                 else place)

    def near(item):
        if item["role"] != role or "cost_usd" in item or "joined" in item:
            return None
        if role == "author" and item["where"] != workspace:
            return None
        if role != "author" and not (place + "/").startswith(item["where"].rsplit("/", 1)[0] + "/"):
            return None
        gaps = [abs(gap) for gap in (_between(item.get("ended_at"), ended), _between(item.get("started_at"), started))
                if gap is not None]
        return min(gaps) if gaps else None
    best = min(((gap, index) for index, item in enumerate(sessions) if (gap := near(item)) is not None), default=None)
    if best is not None and (best[0] <= 120 or role != "author"):
        sessions[best[1]].update({**_adapter_fields(record), "joined": True})
        if "tokens" not in sessions[best[1]] or not sessions[best[1]]["tokens"]:
            sessions[best[1]]["tokens"] = _usage(record["usage"])
        return
    sessions.append({"role": role or "unknown", "where": workspace, "started_at": started, "seconds": record["seconds"],
                     "ended_at": ended, "clock": "adapter", "exit_code": record.get("exit_code"),
                     "tokens": _usage(record["usage"]), **_adapter_fields(record), "joined": True})


def _call_of(calls, session):
    """The call a session belongs to: the one that ran for the longest part of the session's time, among
    the calls whose work the session's role does (an author's among the author calls) when one of them ran
    then, else among all. Of calls that ran equally long with it, the shortest: the innermost.

    A session's record is written a moment after it ends and its clock may be a file's time, so a session
    that overlaps no call belongs to the one that had just ended (within two seconds)."""
    begun, ended = _time(session.get("started_at")), _time(session.get("ended_at"))
    begun, ended = begun or ended, ended or begun
    if begun is None:
        return None
    wanted = "author" if session["role"] == "author" else None
    best = None
    for step in calls:
        start = _time(step["started_at"])
        seconds = step.get("seconds")
        if seconds is None:
            seconds = 10 ** 9 if step.get("status") == "running" else 0
        stop = start + timedelta(seconds=min(seconds, 10 ** 9))
        shared = (min(stop, ended) - max(start, begun)).total_seconds()
        if shared < 0 and not (stop <= begun <= stop + timedelta(seconds=2)):
            continue
        fits = wanted is None and step.get("actor") != "author" or step.get("actor") == wanted
        rank = (fits, max(shared, 0), -seconds)
        if best is None or rank > best[0]:
            best = (rank, step["id"])
    return best[1] if best else None


# ---------------------------------------------------------------- candidates and comparisons

def _candidates(job_dir, config, steps, history, progress, sources, detail="owner"):
    """Every candidate the job made, oldest first: how it was made, the call that saved it, the comparisons
    that ran on it, and what the run page counts for it (whether its evidence shows its behavior accepted)."""
    from .job_tools import ledger
    head = ledger.head(progress)
    saved = {}
    for step in steps:
        if step["kind"] == "call":
            for reference in step["artifacts"]:
                if reference["kind"] == "candidate":
                    saved[reference["id"]] = step
    counted = {}
    try:
        from .run_dashboard import _candidates as page_candidates
        from .run_dashboard import _maybe
        plan = _maybe(job_dir / "plan.json") or {}
        for row in page_candidates(job_dir, config, plan, history, progress, _maybe(job_dir / "checkpoint.json")):
            counted[row["id"]] = row
        sources["candidate evidence"] = "as the run page counts it"
    except Exception as error:  # the page's reading of the ledger is an extra: a record it cannot read costs only that
        sources["candidate evidence"] = "unavailable (" + type(error).__name__ + ")"
    rows = []
    try:
        references = ledger.recorded(history, progress)
    except (KeyError, ValueError, TypeError):
        references = []
    selected = _dict(head.get("selected"))
    for reference in references:
        identifier = reference["id"]
        summary = _artifact(job_dir, identifier, _candidate_summary) or {}
        summary = summary if detail == "owner" else _unworded(summary)
        step, page = saved.get(identifier), counted.get(identifier) or {}
        rows.append({"id": identifier, "step": step["id"] if step else None,
                     "saved_at": (step.get("ended_at") or step.get("started_at")) if step else None,
                     **summary,
                     "current": identifier == head.get("candidate"), "selected": identifier == selected.get("id"),
                     "delivered": identifier == selected.get("id") and head.get("delivered") is True,
                     "comparisons": [], "accepted": page.get("accepted"),
                     **{key: page[key] for key in ("delivery_checks", "installation", "reused_evidence") if page.get(key)}})
    return rows


def _comparisons(steps, candidates):
    """Every comparison with the original, oldest first: the call, the candidate, its scope and what it
    found (the checks counted, the size it measured)."""
    by_id, rows = {row["id"]: row for row in candidates}, []
    for step in steps:
        if step["kind"] != "call":
            continue
        for identifier, record in step["records"].items():
            if record["kind"] != "verification":
                continue
            rows.append({"id": identifier, "step": step["id"], "at": step.get("started_at"), "seconds": step.get("seconds"),
                         "candidate": step.get("candidate"), "outcome": step.get("outcome"),
                         **{key: record[key] for key in ("scope", "status", "budget_status", "checks", "size", "not_passed",
                                                         "unreadable") if key in record}})
            if step.get("candidate") in by_id:
                by_id[step["candidate"]]["comparisons"].append(identifier)
    return rows


def _owner_records(job_dir, detail, sources):
    """What passed between the job and its owner, and what the controller left for the owner to judge:
    its questions with the owner's answers, the checks it flagged as over-constraining, and the open
    questions it recorded. ``public`` keeps a question's first 300 characters and no answer."""
    text = (lambda value: _clip(value)) if detail == "owner" else (lambda value: _clip(value, 300))
    ids = lambda value: [str(item)[:80] for item in _list(value)[:40]]
    questions = _load(sources, "clarifications.json", job_dir / "clarifications.json") or {}
    flags = _load(sources, "flagged-checks.json", job_dir / "flagged-checks.json") or {}
    unknowns = _load(sources, "unknowns.json", job_dir / "unknowns.json") or {}
    for name in ("clarifications.json", "flagged-checks.json", "unknowns.json"):
        if sources.get(name) == "missing":
            del sources[name]  # a job writes each only once it has one
    return {
        "questions": [{"id": key, "question": text(item.get("question")), "asked_at": item.get("asked_at"),
                       "answered_at": item.get("answered_at"), "answered": item.get("answer") is not None,
                       "waiting": item.get("waiting") is True, "capabilities": ids(item.get("capabilities")),
                       "evidence": ids(item.get("evidence")),
                       **({"answer": _clip(item.get("answer"))} if detail == "owner" else {})}
                      for key, item in questions.items() if isinstance(item, dict)],
        "flagged_checks": sorted(({"check": str(item.get("check"))[:80], "reason": text(item.get("reason")),
                                   "flagged_at": item.get("flagged_at"), "evidence": ids(item.get("evidence"))}
                                  for item in flags.values() if isinstance(item, dict)), key=lambda item: str(item["flagged_at"])),
        "unknowns": [{"id": key, "question": text(item.get("question")), "status": item.get("status"),
                      "capabilities": ids(item.get("capabilities")), "evidence": ids(item.get("evidence"))}
                     for key, item in unknowns.items() if isinstance(item, dict)],
    }


# ---------------------------------------------------------------- sums

def _totals(job, steps, sessions, candidates, comparisons, budget, progress):
    calls = [step for step in steps if step["kind"] == "call"]
    rounds = [step for step in steps if step["kind"] == "round"]
    roles = {}
    for item in sessions:
        row = roles.setdefault(item["role"], {"sessions": 0, "seconds": 0.0, "tokens": 0, "input_tokens": 0, "output_tokens": 0,
                                              "cached_input_tokens": 0, "cost_usd": None, "without_cost": 0})
        row["sessions"] += 1
        row["seconds"] = round(row["seconds"] + (item.get("seconds") or 0), 3)
        tokens = _dict(item.get("tokens"))
        row["tokens"] += tokens.get("total") or 0
        row["input_tokens"] += tokens.get("input") or 0
        row["output_tokens"] += tokens.get("output") or 0
        row["cached_input_tokens"] += tokens.get("cached_input") or 0
        if item.get("cost_usd") is not None:
            row["cost_usd"] = round((row["cost_usd"] or 0) + item["cost_usd"], 6)
        else:
            row["without_cost"] += 1
    costs = [row["cost_usd"] for row in roles.values() if row["cost_usd"] is not None]
    statuses = {}
    for step in calls:
        statuses[step["status"]] = statuses.get(step["status"], 0) + 1
    first = next((step.get("at") or step.get("started_at") for step in steps if step.get("at") or step.get("started_at")), None)
    last = next((step.get("ended_at") or step.get("at") or step.get("started_at") for step in reversed(steps)
                 if step.get("ended_at") or step.get("at") or step.get("started_at")), None)
    full = [row for row in comparisons if row.get("scope") == "full"]
    return {
        "started_at": job.get("created_at") or first, "ended_at": job.get("ended_at") or last,
        "wall_seconds": _between(job.get("created_at") or first, job.get("ended_at") or last),
        "active_seconds": _number(_dict(budget).get("consumed_seconds")),
        "rounds": {"recorded": len(rounds), "applied": sum(step["outcome"] == "applied" for step in rounds),
                   "seconds": round(sum(step.get("seconds") or 0 for step in rounds), 3),
                   "tokens": sum(step.get("tokens") or 0 for step in rounds)},
        "calls": {"recorded": len(calls), "by_status": statuses,
                  "seconds": round(sum(step.get("seconds") or 0 for step in calls), 3)},
        "author": {key: _number(progress.get(key)) for key in ("author_attempts", "repair_attempts", "optimization_attempts",
                                                              "restorations", "rejected_attempts") if key in progress},
        "sessions": {"recorded": len(sessions), "by_role": roles,
                     "seconds": round(sum(row["seconds"] for row in roles.values()), 3),
                     "tokens": sum(row["tokens"] for row in roles.values()),
                     "cost_usd": round(sum(costs), 6) if costs else None,
                     "cost_complete": bool(costs) and not any(row["without_cost"] for row in roles.values())},
        "candidates": len(candidates), "comparisons": {"recorded": len(comparisons), "full": len(full)},
        "size": _dict(full[-1].get("size")) if full else {},
    }


# ---------------------------------------------------------------- one job, and the document

PERFORMANCE = "result.performance"  # in ``sources``, for a job whose public result is without its performance
UNKNOWN = "left out of public detail: no record the job's public view knows"


def _public_result(result, sources):
    """A job's result for ``public`` detail: the result as the job wrote it, with of its
    ``performance`` what is listed here and nothing else.

    A job that holds what its project declares of performance lists the claims in its result as its
    owner's pages show them (performance_evidence.claim_rows): each with the file and the line it
    stands at, the words it quotes, the sentence of what is measured and the project's own command,
    and beside them the models of the GPUs a measurement ran on. Those are text of the project and
    the hardware of the owner's machine.

    What is kept of ``performance`` is what main's own view of such a record keeps
    (performance_evidence.public_view, made for a record that another process wrote): the status,
    the reason of a job that measured nothing, the scope, the place, the numbers of the comparison
    and the counts by reason, by leaf, by repair and by capability, each only where it has its
    form. Of that view's claims it keeps what a tool's answer says of each
    (performance_evidence.claim_outcomes): ``id``, ``capability``, ``device``, ``status``,
    ``compared``, ``gpus``, ``reason``, ``outcome`` and ``uncompared``.

    So nothing else of it is public: not a claim's ``source``, ``measures``, ``run``, ``kind``,
    ``criteria`` or ``claimed_gpus``, not the ``gpu_models``, and no key that view does not list (a
    field a later version adds is not public by itself). Claims that are no list are not kept.
    Every other key of the result stays.

    A ``performance`` that view does not know (no object, a status that is none of its own, or a
    record it raises on: it is made for what another process wrote and still takes for a float a
    number no float holds) leaves the result without one, which is what a job without performance acceptance
    has. A recording does not end on such a record, and its ``sources`` say that the job's
    performance was left out (PERFORMANCE), so that such a job is told from one that measured
    nothing."""
    from .performance_evidence import claim_outcomes, public_view
    kept = {key: value for key, value in result.items() if key != "performance"}
    if result.get("performance") is None:
        return kept
    try:
        measured = public_view(result["performance"])
        claims = claim_outcomes(measured["claims"]) if measured is not None and "claims" in measured else None
    except (ArithmeticError, TypeError, ValueError):
        measured = None
    if measured is None:
        sources[PERFORMANCE] = UNKNOWN
        return kept
    kept["performance"] = {**{key: value for key, value in measured.items() if key not in ("claims", "gpu_models")},
                           **({"claims": claims} if claims is not None else {})}
    return kept


def _job_parts(job_dir, *, call_records, detail, previous, sources, state=None, graphed=True):
    """The parts of a trajectory that are one job's (``job``, ``steps``, ``visits``, ``sessions``,
    ``candidates``, ``comparisons``, ``events``, ``owner``, ``totals``, ``samples`` and, with ``graphed``,
    its function ``graph``: see trajectory_state), and the job's configuration."""
    from . import run_dashboard, trajectory_state as more
    from .job_tools import _operations, read_journal
    config = read_json(job_dir / "config.json")
    public = _load(sources, "public.json", job_dir / "public.json") or {}
    try:
        journal = read_journal(job_dir)
        sources["operations.jsonl"] = str(len(journal)) + " lines" if journal or (job_dir / "operations.jsonl").is_file() else "missing"
    except OSError:
        journal, sources["operations.jsonl"] = [], "unreadable"
    progress = _load(sources, "rewrite-progress.json", job_dir / "rewrite-progress.json") or {}
    budget = _load(sources, "budget.json", job_dir / "budget.json") or {}
    status = public.get("status")
    events = _events(public, _list(_dict(previous).get("events")), _placeholders(state, job_dir, config))
    catalog = _catalog()
    steps = _steps(job_dir, config, journal, status, detail)
    visits = _visits(steps, catalog)
    sessions = _sessions(job_dir, config, steps, list(call_records), sources)
    session = max((entry.get("session", 0) for entry in journal if entry.get("kind") == "session"), default=0)
    history = _operations(journal, session)
    candidates = _candidates(job_dir, config, steps, history, progress, sources, detail)
    comparisons = _comparisons(steps, candidates)
    for row in comparisons:
        if row.get("unreadable"):  # shown from the journal's line: its record is over the bound it is read with
            sources["artifacts/" + str(row["id"]) + ".json"] = ("too large to read (" + str(row["unreadable"]["bytes"])
                                                                + " bytes): the comparison is as its call's line tells it")
    # What a page that shows the run at a moment needs beside the steps (trajectory_state): who works on which
    # capability, the function graph with its rounds in time, and the job's passing state.
    members = (run_dashboard._cached(job_dir / "plan.json", run_dashboard._partition) or {}).get("members") or {}
    more.working(job_dir, steps, sessions, history, members)
    shown = more.graph(job_dir, steps, candidates, comparisons, detail, _dict(_dict(previous).get("graph")), _now()) if graphed else None
    if graphed:
        # A job that has not planned yet has no graph to read: that is its state, not a record that is missing.
        sources["function graph"] = "read" if shown else "unreadable" if (job_dir / "plan.json").is_file() else "no plan yet"
    by_step = {}
    for item in sessions:
        if item.get("step"):
            by_step.setdefault(item["step"], []).append(item["id"])
    for step in steps:
        if step["id"] in by_step:
            step["sessions"] = by_step[step["id"]]
    pair = _dict(config.get("pair"))
    created = _epoch(config.get("created_epoch"))
    result = public.get("result") if isinstance(public.get("result"), dict) else None
    ended = events[-1].get("time") if status in ENDED and events else None
    job = {
        "job_id": config.get("job_id"), "status": status, "phase": public.get("phase"),
        "strategy": _dict(config.get("strategy")).get("name", "fixed"), "mode": config.get("mode"),
        "branch": public.get("branch") or config.get("branch"), "base_commit": config.get("base_commit"),
        "created_at": created, "ended_at": ended,
        **({"pair": {"role": pair.get("role"), "partner_job_id": pair.get("partner_job_id")}} if pair.get("role") else {}),
        **({"fork_of": config["fork_of"]} if config.get("fork_of") else {}),
        **{key: public[key] for key in ("error", "pause", "resume_available", "failed_checks", "failed_capabilities",
                                        "unverified_checks") if public.get(key) not in (None, [], {})},
        "settings": _settings(config),
        "result": _public_result(result, sources) if detail == "public" and result is not None else result,
        "progress": more.progress(job_dir, config, journal, status, detail),
    }
    if detail == "public" and isinstance(job.get("error"), str):
        job["error"] = _clip(job["error"], 300)
    if detail == "public":
        for item in sessions:  # a call record lies under a folder named after a check or a capability
            item["where"] = item["where"].split("/")[0] if "/" in item["where"] else item["where"]
    return {"job": job, "steps": steps, "visits": visits, "sessions": sessions, "candidates": candidates,
            "comparisons": comparisons, "events": events, "owner": _owner_records(job_dir, detail, sources),
            "totals": _totals(job, steps, sessions, candidates, comparisons, budget, progress),
            "samples": more.samples(public, _list(_dict(previous).get("samples")), _now()),
            **({"graph": shown} if shown else {})}, config


def _placeholders(state, job_dir, config):
    """Paths a trajectory writes with a placeholder, longest first."""
    named = [(str(job_dir), "<job>")] if job_dir else []
    if config:
        named += [(str(config.get(key)), label) for key, label in (("scratch", "<scratch>"), ("root", "<repository>"))
                  if isinstance(config.get(key), str) and config[key].startswith("/")]
    if state:
        named.append((str(state), "<state>"))
    named.append((str(Path.home()), "~"))
    return sorted({(path, label) for path, label in named if len(path) > 1}, key=lambda item: -len(item[0]))


def _scrub(value, named):
    """``value`` with every path of ``named`` written as its placeholder, in every text it holds."""
    if isinstance(value, str):
        for path, label in named:
            if path in value:
                value = value.replace(path, label)
        return value
    if isinstance(value, list):
        return [_scrub(item, named) for item in value]
    if isinstance(value, dict):
        return {_scrub(key, named) if isinstance(key, str) else key: _scrub(item, named) for key, item in value.items()}
    return value


def record(job_dir=None, *, state_root=None, run_id=None, job_id=None, call_records=(), label=None, detail="owner",
           previous=None):
    """The trajectory of one run, read from its saved records; nothing is written, run or changed.

    The run is named as ``locate`` names it. ``call_records``: directories that hold the Claude Code
    adapters' own records of the job's calls (their ``record_dir``; the ones the job's runner settings
    name are found without it), which add what each session cost. ``detail``: ``owner`` or ``public``
    (see the module). ``previous``: an earlier trajectory of the same run, whose events the state may no
    longer hold; they are kept."""
    if detail not in DETAILS:
        raise ValueError("detail is one of: " + ", ".join(DETAILS))
    if label is not None and (not isinstance(label, str) or len(label) > 200):
        raise ValueError("label is a text of at most 200 characters")
    state, run_id, job_dir = locate(job_dir, state_root, run_id, job_id)
    sources, parts, config, draft = {}, None, None, None
    run = _run(state, run_id, sources) if run_id else None
    if job_dir is not None:
        parts, config = _job_parts(job_dir, call_records=call_records, detail=detail, previous=previous, sources=sources,
                                   state=state)
        pair = _dict(config.get("pair"))
        if pair.get("role") == "main" and JOB_ID.fullmatch(str(pair.get("partner_job_id"))):
            other = next((path for path in (Path(str(pair.get("partner_job_dir") or "")), job_dir.parent / pair["partner_job_id"])
                          if (path / "config.json").is_file()), None)
            if other is None:
                sources["draft job"] = "missing"
            else:
                found = {}
                try:
                    other = other.resolve()
                    # (the two jobs of a pair have one plan: the function graph is the main job's)
                    draft, partner = _job_parts(other, call_records=call_records, detail=detail,
                                                previous=_dict(_dict(previous).get("draft")), sources=found, state=state,
                                                graphed=False)
                    draft = _scrub(draft, _placeholders(state, other, partner))  # its own directories, wherever they lie
                    sources["draft job"] = "read"
                    if PERFORMANCE in found:  # what a recording says of its job, said of the draft job too
                        sources["draft job's " + PERFORMANCE] = found[PERFORMANCE]
                except (OSError, ValueError, KeyError) as error:
                    sources["draft job"] = "unreadable (" + type(error).__name__ + ")"
    if previous is not None:
        _same_run(previous, run, parts)
    now, earlier = _now(), _dict(_dict(previous).get("recorder"))
    named = _placeholders(state, job_dir, config)
    if run is not None and previous is not None:
        run["events"] = _merged([event for event in _list(_dict(previous.get("run")).get("events")) if isinstance(event, dict)],
                                _scrub(run["events"], named))
    status = parts["job"]["status"] if parts else None
    document = {
        "kind": KIND, "schema_version": SCHEMA_VERSION,
        "label": label if label is not None else _dict(previous).get("label"),
        "project": (run or {}).get("project") or (Path(config["root"]).name if config and isinstance(config.get("root"), str) else None),
        "recorder": {"nanolize": __version__, "recorded_at": now, "first_recorded_at": earlier.get("first_recorded_at") or now,
                     "snapshots": (earlier.get("snapshots") or 0) + 1, "detail": detail, "complete": status in ENDED},
        "run": run,
        **(parts or {"job": None, "steps": [], "visits": [], "sessions": [], "candidates": [], "comparisons": [], "events": [],
                     "owner": {"questions": [], "flagged_checks": [], "unknowns": []}, "totals": {}, "samples": []}),
        **({"draft": draft} if draft else {}),
        "catalog": _catalog(), "sources": sources, "limitations": list(LIMITATIONS),
    }
    return _scrub(document, named)


def _same_run(previous, run, parts):
    """Refuse to continue the trajectory of another run."""
    if not isinstance(previous, dict) or previous.get("kind") != KIND:
        raise ValueError("The earlier file is no nanolize trajectory")
    before = (_dict(previous.get("job")).get("job_id"), _dict(previous.get("run")).get("run_id"))
    now = (parts["job"]["job_id"] if parts else None, run["run_id"] if run else None)
    if any(old is not None and new is not None and old != new for old, new in zip(before, now)):
        raise ValueError("The earlier file holds the trajectory of another run; name another output file")
    if before[0] is not None and now[0] is None:
        # The file already holds the run's job. A recording that finds none read the state at a bad moment (a
        # record being replaced) or after its job was removed: either way it must not take the job's place.
        raise ValueError("The run's job cannot be read now; the earlier file holds it and is left as it is")


def load(path):
    """The trajectory saved at ``path``. Raises ValueError for a file that is none, or one of a newer schema."""
    document = read_json(path, limit=512 * 1024 * 1024)
    if document.get("kind") != KIND:
        raise ValueError(Path(path).name + " is no nanolize trajectory")
    if type(document.get("schema_version")) is not int or document["schema_version"] > SCHEMA_VERSION:
        raise ValueError(Path(path).name + " has a trajectory schema this nanolize does not read: "
                         + str(document.get("schema_version")))
    return document


def save(document, path):
    """Write ``document`` at ``path``, replacing the file whole."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, document, indent=1)
    return path


def record_to(output, *, follow=False, interval=5.0, limit=None, said=None, **named):
    """Record a run into the file ``output``, keeping what an earlier recording in it held. With ``follow``
    it records again every ``interval`` seconds until the job has ended (or for ``limit`` seconds), so
    that the file holds every event of a run it watched from the start. ``said`` is called with each
    document that was written. Returns the last document."""
    output = Path(output).expanduser()
    if type(interval) not in (int, float) or interval < 1:
        raise ValueError("interval is at least 1 second")
    deadline = None if limit is None else time.monotonic() + limit
    document, failed = None, 0
    while True:
        previous = load(output) if output.is_file() else None
        try:
            document, failed = record(previous=previous, **named), 0
        except (OSError, ValueError, KeyError) as error:
            # A record may be replaced while a running job is read. What cannot be read five times over is no
            # such moment, and neither is a first recording that fails: then the error is the answer.
            failed += 1
            if document is None or failed >= 5 or isinstance(error, PermissionError):
                raise
        else:
            save(document, output)
            if said is not None:
                said(document)
        if not follow or document["recorder"]["complete"] or (deadline is not None and time.monotonic() >= deadline):
            return document
        time.sleep(interval)


def summary(document):
    """A trajectory in a few lines, for a terminal."""
    job, totals, recorder = _dict(document.get("job")), _dict(document.get("totals")), document["recorder"]
    sessions = _dict(totals.get("sessions"))
    lines = ["Trajectory of " + str(document.get("project") or "a run") + (": " + document["label"] if document.get("label") else "")]
    if job:
        lines.append("- job " + str(job.get("job_id")) + ", " + str(job.get("status")) + " (" + str(job.get("strategy")) + ")")
        lines.append("- " + str(_dict(totals.get("rounds")).get("recorded", 0)) + " controller rounds, "
                     + str(_dict(totals.get("calls")).get("recorded", 0)) + " tool calls, "
                     + str(sessions.get("recorded", 0)) + " model sessions, " + str(totals.get("candidates", 0)) + " candidates, "
                     + str(_dict(totals.get("comparisons")).get("recorded", 0)) + " comparisons")
        if totals.get("wall_seconds") is not None:
            lines.append("- " + str(round(totals["wall_seconds"] / 60, 1)) + " minutes from submission to the last record"
                         + ("; " + format(sessions.get("tokens", 0), ",") + " tokens reported" if sessions.get("tokens") else "")
                         + ("; $" + format(sessions["cost_usd"], ".2f") + " reported"
                            + ("" if sessions.get("cost_complete") else " (a lower bound)") if sessions.get("cost_usd") is not None else ""))
    else:
        lines.append("- no job yet: only what the host agent reported")
    shown = _dict(document.get("graph"))
    if shown:
        lines.append("- function graph: " + str(len(_list(shown.get("nodes")))) + " capabilities, " + str(len(_list(shown.get("checks"))))
                     + " checks, " + str(len(_list(shown.get("rounds")))) + " rounds with results; "
                     + str(len(_list(document.get("samples")))) + " samples of the job's state")
    lines.append("- " + str(len(_list(document.get("events")))) + " job events; recorded " + str(recorder["snapshots"]) + " time(s), "
                 + ("complete" if recorder["complete"] else "the job has not ended") + "; detail: " + recorder["detail"])
    missing = sorted(name for name, state in _dict(document.get("sources")).items() if state in {"missing", "unreadable"})
    if missing:
        lines.append("- not read: " + ", ".join(missing))
    return "\n".join(lines)
