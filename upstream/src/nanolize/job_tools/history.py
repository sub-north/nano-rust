# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History queries: what the job did, for a caller (the owner, a host agent) that lost track. A
controller reads the same in its round's context and workspace (history.jsonl, issues.jsonl): of
this module's tools it sees get_knowledge and cancel_operation (strategies.controller.HIDDEN_TOOLS).

Every call is an operation of the job's journal, so the journal is the history: an operation's
id is ``op-<seq>``, the sequence number of its first line (or the request id its caller gave it),
and history lists operations in journal order with no window, a page at a time. An operation
that has started and not ended is listed too, as "running" or, once its worker is gone, as
"interrupted" (see job_tools._unfinished). The tools read the state the call was given and
change nothing but their own journal line (invoke keeps a large page as a result artifact, see
ledger.journaled), so they run in every job state (also before the contract is frozen, and in
fixed jobs).

- get_run_state: a compact snapshot (the job's phase and attempts, the current candidate and its
  binding, the artifact index, open questions), without the tool catalog or any operation.
- get_operation_status: one operation. An id no operation has is "not_found" with a hint, which
  the caller can recover from; text that can be no operation's id is refused.
- get_operation_history: a page of operations, filtered by id, candidate, tool and status.
  ``through`` bounds the operations a query considers (the last one before the call, unless the
  caller passes an earlier seq). Each query appends its own line, so a caller paging on with
  ``next_offset`` and the ``through`` it got back sees the same operations, and paging ends.
- cancel_operation: end a background operation of the job (see job_tools.background): only its
  own processes and their descendants are stopped, and its line says "cancelled". A call that runs
  in the foreground ends with its job; cancel the job instead.
- get_feedback_history: a page of the issues the job's evidence recorded, each with every
  observation, filtered by status, observing candidate, capabilities and issue ids. It lists
  what the bounded handoff omits (see controller_memory); fixed jobs keep no such record.

An operation's view is its summary, parameters, journaled result (without raw evidence) and
error message. The view of a query keeps only the scalar fields of its result (the count,
offsets and boundary), so history never embeds earlier pages of history. A damaged line inside
a controller job's journal is changed evidence: reading the state raises before a query runs.
"""
from __future__ import annotations

import re
from collections import Counter

from .. import controller_memory, performance
from . import REQUEST_ID, Refused, background, ledger, operation_summary, read_state, tool
from . import operation_id as identify
from .manage import clarifications, unknowns

QUERIES = frozenset({"get_run_state", "get_operation_status", "get_operation_history", "get_feedback_history"})
ID = re.compile(r"op-[1-9][0-9]*|" + REQUEST_ID.pattern)  # the journal's own id, or a caller's request id
LIMIT = 200
# The journal's statuses (invalid, skipped and not_triggered are a strategy's receipts for calls that did
# not run, not_triggered for one whose condition was not met, interrupted also one for a call that may
# have run, see strategies.controller._settle; cancelled ends a background operation cancel_operation
# stopped), and the two of an operation that started and has no op line yet.
STATUSES = ["ok", "blocked", "error", "stopped", "cancelled", "invalid", "skipped", "not_triggered", "running",
            "interrupted"]
NAME = {"type": ["string", "null"], "maxLength": 200}
NAMES = {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200}
PAGE = {"offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": LIMIT}}


def page(items, offset, limit):
    """One page of ``items``; ``next_offset`` is where the next page starts, or None after the last."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= LIMIT:
        raise Refused("offset is 0 or more and limit 1 to " + str(LIMIT))
    end = offset + limit
    return {"outcome": "page", "items": items[offset:end], "total": len(items), "offset": offset,
            "next_offset": end if end < len(items) else None}


def job(state):
    """The job's phase, attempts and saved candidates, as snapshots and the controller's context show them."""
    progress, checkpoint = state.progress, state.checkpoint
    return {"phase": state.phase or "unfrozen", "attempt": checkpoint["attempt"] if checkpoint else 0,
            "mode": progress.get("phase"),
            **{key: progress.get(key, 0) for key in ("author_attempts", "repair_attempts", "optimization_attempts")},
            # Counted apart from behavior repairs, in a job that holds its candidates to the original's performance
            # (not one whose project declares none: it makes no such repair, and its agent reads nothing of it).
            **({"performance_repair_attempts": progress.get("performance_repair_attempts", 0)}
               if performance.measures(state.config) else {}),
            "verified_attempt": progress.get("verified_attempt"),
            "accepted_attempt": (progress.get("accepted") or {}).get("attempt"),
            "best_attempt": (progress.get("best") or {}).get("attempt"), "stop_reason": progress.get("stop_reason")}


def view(op, reader="owner", *, full=False):
    """One operation as history shows it to ``reader`` (see the module docstring). ``full`` keeps a
    query's own page (for the round that asked for it).

    A strategy's agent does not see what the owner passed to or got from a call by hand: an
    owner may name real checks or paths there, and the agent's instructions reach the author."""
    if reader != "owner" and op.get("caller") == "owner":
        return {**operation_summary(op), "params": None, "result": {"outcome": op.get("outcome")}}
    result = op.get("result") or {}
    if op["tool"] in QUERIES and not full:  # its count and boundary, never the page or view it returned
        result = {key: value for key, value in result.items()
                  if value is None or type(value) in (str, int, float, bool)}
    return {**operation_summary(op), "params": op.get("params"),
            "result": {key: value for key, value in result.items() if key != "evidence"},
            **({"message": op["message"]} if op.get("message") else {})}


@tool("get_run_state", "verify", "Read a compact snapshot of the job: phase and attempts, the current candidate and "
      "its binding, the artifact index and open questions (no tool catalog or operation details).",
      effects="read_state", neutral=True)
def get_run_state(ctx):
    state = ctx.state
    questions = clarifications(state).values()
    return {"outcome": "ok", "job": job(state),
            "candidate": ledger.candidate(state), "binding": ledger.binding(state), "operations": len(state.history),
            # Not "artifacts": invoke journals a result's "artifacts" as the references the call saved.
            "artifact_index": [{key: item[key] for key in ("id", "kind", "tool", "candidate", "time")}
                               for item in ledger.index(state.history)],
            "unknowns": dict(Counter(item.get("status") for item in unknowns(state).values())),
            "clarifications": {"total": len(questions),
                               "waiting": sum(item.get("waiting") is True and item.get("answer") is None
                                              for item in questions),
                               "answered": sum(item.get("answer") is not None for item in questions)},
            "history_tools": ["get_operation_history", "get_operation_status", "get_feedback_history"]}


@tool("get_operation_status", "verify", "Read one operation by its id (op-<seq> as history lists it, or the "
      "request id its call was given): parameters, status (running while it is in progress, interrupted when its "
      "worker stopped before it ended), outcome, result and error; not_found with a hint for an id no operation has.",
      params={"operation_id": {"type": "string", "maxLength": 100}}, required=("operation_id",),
      effects="read_state", neutral=True)
def get_operation_status(ctx, operation_id):
    if not ID.fullmatch(operation_id):
        raise Refused("An operation id is op-<number> (for example op-12) or the request id a call was given; "
                      "get_operation_history lists them")
    found = next((op for op in ctx.state.history if identify(op) == operation_id), None)
    if found is None:
        return {"outcome": "not_found", "operation_id": operation_id,
                "hint": "No operation has this id; get_operation_history lists the recorded operations and their ids"}
    return {"outcome": "found", "operation": view(found, ctx.caller)}


@tool("get_operation_history", "verify", "Read the job's operations in order, a page at a time, filtered by operation "
      "id, candidate, tool name and status. To read the next page pass next_offset and the through you got back, so "
      "every page counts the same operations.",
      params={**PAGE, "operation_id": {"type": ["string", "null"], "maxLength": 100}, "candidate_id": NAME, "name": NAME,
              "status": {"type": ["string", "null"], "enum": [*STATUSES, None]},
              "through": {"type": ["integer", "null"], "minimum": 0}},
      effects="read_state", neutral=True)
def get_operation_history(ctx, offset=0, limit=50, operation_id=None, candidate_id=None, name=None, status=None,
                          through=None):
    history = ctx.state.history
    last = max((op["seq"] for op in history), default=0)
    # Never past the last operation before this call, whatever the caller passes: paging on must end.
    through = last if through is None else min(through, last)
    matches = [op for op in history if op["seq"] <= through and operation_id in (None, identify(op))
               and candidate_id in (None, op.get("candidate")) and name in (None, op["tool"])
               and status in (None, op["status"])]
    result = page(matches, offset, limit)
    return {**result, "items": [view(op, ctx.caller) for op in result["items"]], "through": through}


@tool("get_feedback_history", "verify", "Read every issue the job's evidence recorded, each with all its "
      "observations, a page at a time: also the issues the handoff omits. Filter by status, by a candidate that "
      "observed the issue, by selected capabilities or by issue ids.",
      params={**PAGE, "candidate_id": NAME, "capabilities": NAMES, "issue_ids": NAMES,
              "status": {"type": ["string", "null"], "enum": ["unresolved", "awaiting_retest", "verified_resolved", None]}},
      effects="read_state", neutral=True)
def get_feedback_history(ctx, offset=0, limit=50, candidate_id=None, status=None, capabilities=None, issue_ids=None):
    try:
        issues = controller_memory.issue_history(ctx.config, ctx.state, capabilities, issue_ids)
    except controller_memory.Selection as error:  # only that: changed evidence is an integrity error, raised
        raise Refused(str(error)) from None
    return page([issue for issue in issues if status in (None, issue["status"])
                 and (candidate_id is None or candidate_id in issue["observed_candidates"])], offset, limit)


def knowledge_directory(job_dir):
    """Where the job keeps the author's frozen behavior knowledge (the package rewrite.integrate reads)."""
    from .. import rewrite
    return job_dir / "authoring" / rewrite.CONTROL / "knowledge"


def knowledge_index(job_dir):
    """What a controller's workspace holds of the frozen knowledge: the package's own index (its
    identity, the counts and digests of its files, the overview, each capability's requirement
    evidence) and the ids of every capability's contracts and of the global ones. The records are
    read with get_knowledge, a bounded slice at a time; the package itself is not copied into
    every round's workspace. None before the job has knowledge."""
    import json
    directory = knowledge_directory(job_dir)
    if not (directory / "index.json").is_file():
        return None
    by_capability, everywhere = {}, []
    with (directory / "contracts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if not record.get("capabilities"):
                everywhere.append(record["id"])
            for capability in record.get("capabilities") or []:
                by_capability.setdefault(capability, []).append(record["id"])
    return {"schema_version": 1, "package_index": json.loads((directory / "index.json").read_text()),
            "global_contract_ids": everywhere, "contract_ids_by_capability": by_capability,
            "records": "get_knowledge(capability_id, query, limit)"}


@tool("get_knowledge", "verify", "Read records of the frozen behavior knowledge: every global requirement, and "
      "of the contracts of one selected capability (or of all) those that contain every word of the query, at most "
      "limit, with the relations and evidence they name. Counts say what a slice left out.",
      params={"capability_id": NAME, "query": {"type": ["string", "null"], "maxLength": 1000},
              "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
      effects="read_state", neutral=True)
def get_knowledge(ctx, capability_id=None, query=None, limit=20):
    from ..knowledge import query_knowledge, read_knowledge_package
    from .contract import inputs_lock
    directory = knowledge_directory(ctx.job_dir)
    with inputs_lock(ctx.job_dir / "authoring"):  # a query runs beside a background change of contract
        if not directory.is_dir():
            raise Refused("The job has no frozen knowledge yet: it is written when the contract is sealed")
        try:
            package = read_knowledge_package(directory)
        except ValueError as error:
            raise Refused(str(error)) from None
    try:
        found = query_knowledge(package, capability_id, query, limit)
    except ValueError as error:
        raise Refused(str(error)) from None
    # The package's files are not in a controller's workspace: what a slice leaves out is read
    # by asking again, for one capability or with more words.
    found.pop("full_package_files", None)
    found["limitations"] = ["All global requirements are included regardless of the query. Records a slice leaves out "
                            "(see the omitted_* counts) remain binding: read them by naming one capability, or by a "
                            "query with more words. knowledge/index.json lists every capability's contract ids."]
    return found


@tool("cancel_operation", "verify", "Cancel a background operation of this job: stop only its own processes and "
      "end it as cancelled (what it sealed before, such as an author call's attempt and drafts, is kept). An "
      "operation that already ended is reported as it ended; one running in the foreground ends with its job.",
      params={"operation_id": {"type": "string", "maxLength": 100}}, required=("operation_id",),
      effects="stop_process", neutral=True)
def cancel_operation(ctx, operation_id):
    # The controller has no get_operation_history (strategies.controller.HIDDEN_TOOLS): its history.jsonl lists them.
    listed = ctx.hint("get_operation_history", "history.jsonl")
    if not ID.fullmatch(operation_id):
        raise Refused("An operation id is op-<number> (for example op-12) or the request id a call was given; "
                      + listed + " lists them")
    stopped = background.cancel(ctx.job_dir, operation_id)
    found = next((op for op in read_state(ctx.config).history if identify(op) == operation_id), None)
    if found is None:
        return {"outcome": "not_found", "operation_id": operation_id,
                "hint": "No operation has this id; " + listed + " lists the recorded operations and their ids"}
    if stopped is None and found["status"] == "running":
        raise Refused(operation_id + " runs in the foreground of its caller, not in the background; it ends with "
                      "its job (cancel the job to stop it)")
    status = found["status"]
    outcome = "cancelled" if status == "cancelled" else "cancelling" if status == "running" else "ended"
    return {"outcome": outcome, "operation_id": operation_id, "status": status,
            **({"processes_signalled": stopped["signalled"]} if stopped else {})}
