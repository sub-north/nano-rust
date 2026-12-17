# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run's flow: what was done, in what order, by whom, and where the run is now.

A fixed job walks its stages in one order. A controller job has none: its agent calls the job's
tools in the order it chooses, goes back to earlier stages, compares before a candidate exists and
delivers when it decides to. The run page therefore draws no pipeline of its own. It draws this
model, which is read from the run's records and holds nothing the page has to know in advance:

- ``catalog()``, served once: the registries a page needs to name things. The stages (the run
  page's, plus any stage a tool declares) and what each is for, the actors (who decides, who
  works) in their layers (who hands work to whom), every job tool with what the page calls it,
  its stage, the actor that does its work and whether it moves the run, and the names of the
  discovery steps the host agent reports by id.
- ``build(view, journal, config)``, part of every /api/run answer as ``view["flow"]``:

  ``steps``     one entry per thing that happened, oldest first: a step the host agent reported, the
                owner's submission, a worker launch, a controller round, a tool call (also one that
                still runs, and the calls of the newest batch that wait their turn). A call the
                controller chose names its condition (``when``); a step of the mainline that a
                round delegated names its place in that delegation (``follow``), and the round
                says how far it delegated and why it stopped (``follow``, see delegations). A
                step with sessions that work at the same time lists them: a parallel group's
                authors (``detail.authors``) and a test design's designers (``detail.designers``),
                each with its state.
  ``visits``    the path through the stages as it was taken: consecutive steps of one stage are one
                visit; a visit that goes back to an earlier stage starts a new ``lap``.
  ``stages``    each stage's state now and how often it was visited.
  ``focus``     the one thing the run is doing or waiting for now, and who is doing it.
  ``lanes``     each actor's state (active, waiting, needs the owner, idle, off) and what it did last;
                while a parallel group runs, how many of its author sessions work at once.
  ``path``      the hand-over in flight: the actors work passes through right now, and which way.
  ``milestones``, ``budgets``: how far the run is, independent of the order it takes (and while the
                owner's parallel mode is on, its settings and the groups that ran).

A step is ids, enums, counts and times only: tool names, statuses, outcomes, candidate ids, round
numbers, and the ids of the capabilities a session works on (which the function graph names
anyway). No command, path, check name, prompt or output, so the model can be shown where the
run page is shown. Text an agent wrote (a host step's label) passes the limits it was saved under.

To show another kind of work, register a provider (``PROVIDERS``): a function that returns steps.
A tool added to the job's registry needs nothing here: its stage, its effects and its results'
common fields (``role``, ``mode``, ``scope``, ...) are read as they are.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

SCHEMA_VERSION = 1
MAX_STEPS, MAX_VISITS = 400, 120  # the newest of each; the counts say what was left out
# The layers work passes down through, top to bottom: the owner asks the host agent, the owner's
# Submit creates the job, what decides the job's steps calls its tools, and a tool starts whoever
# does its work. ``arrives``: how work reaches a layer from the one above (the line between them).
LAYERS = (
    {"id": "people", "title": "People", "does": "Configure, authorize, decide"},
    {"id": "entry", "title": "Entry agent", "does": "Helps choose the scope",
     "arrives": "starts a run"},
    {"id": "orchestration", "title": "Orchestration", "does": "Decides the job's next step",
     "arrives": "Submit & start creates the job"},
    {"id": "tools", "title": "Job tools", "does": "Run each step, keep the records",
     "arrives": "tool calls, each with a receipt"},
    {"id": "called", "title": "Called by a tool", "does": "Each does one thing",
     "arrives": "starts a session or runs the checks"},
)
# Who takes part in a run. ``kind``: a person, a model session, or deterministic code. ``layer``:
# where it stands among LAYERS, so who hands it work and whom it hands work to.
ACTORS = (
    {"id": "owner", "title": "Owner", "kind": "human", "layer": "people",
     "does": "Chooses the scope, authorizes, answers, adds budget"},
    {"id": "host", "title": "Host agent", "kind": "agent", "layer": "entry",
     "does": "Maps the repository and prepares the review"},
    {"id": "controller", "title": "Controller", "kind": "agent", "layer": "orchestration",
     "does": "Chooses the job's tool calls, round by round"},
    {"id": "policy", "title": "Fixed order", "kind": "code", "layer": "orchestration",
     "does": "The repair policy's step when no agent chooses"},
    {"id": "worker", "title": "Job worker", "kind": "code", "layer": "tools",
     "does": "Runs each tool and keeps the job's records"},
    {"id": "author", "title": "Author", "kind": "agent", "layer": "called",
     "does": "Writes the implementation from the contract"},
    {"id": "test_agents", "title": "Test agents", "kind": "agent", "layer": "called",
     "does": "Design leaf tests"},
    {"id": "verifier", "title": "Verifier", "kind": "code", "layer": "called",
     "does": "Runs the owner's checks and compares with the original"},
)
ACTOR_IDS = tuple(actor["id"] for actor in ACTORS)
# What the page calls things, for someone who has not read the job's tools: a stage in a line, a
# tool and a discovery step in a few words. The id stays the handle (in a step's tooltip, in the
# records, in docs/job-tools.md); a tool or a step that is not named here is shown by its id.
STAGE_DOES = {
    "discover": "The host agent maps the repository and what tests it",
    "scope": "The owner chooses what the rewrite keeps",
    "freeze": "The original's behavior is recorded as the contract",
    "rewrite": "Authors write the new code from the contract",
    "verify": "The new code is compared with the original and repaired",
    "deliver": "The accepted candidate is handed over",
}
TOOL_TITLES = {
    "create_workspace": "Create the workspace", "prepare_environment": "Prepare the environment",
    "capture_baseline": "Capture the original baseline",
    "design_leaf_tests": "Design missing tests", "settle_untested": "Settle what cannot be verified",
    "seal_contract": "Seal the contract",
    "save_contract": "Save a diagnostic contract", "request_revision": "Request a revision",
    "run_agent": "Author call", "save_candidate": "Save the candidate", "restore_candidate": "Restore a candidate",
    "merge_candidate_parts": "Merge candidate parts", "select_candidate": "Select the candidate to deliver",
    "list_candidate_files": "List a candidate's files", "compare_candidates": "Compare two candidates",
    "create_implementation_workspace": "Create an implementation workspace", "run_workspace_agents": "Call authors in parallel",
    "run_parallel_agents": "Run a parallel group",
    "get_workspace_status": "Read the workspaces", "save_workspace_candidate": "Save a workspace's candidate",
    "import_draft": "Import the draft job's code", "finish_draft": "End the draft job",
    "run_checks": "Run the checks", "compare_behavior": "Compare with the original", "check_installation": "Check installation",
    "compare_performance": "Compare performance",
    "run_benchmark": "Time the checks", "audit_coverage": "Read the coverage audit",
    "measure_code": "Measure the code", "evaluate_acceptance": "Evaluate acceptance", "deliver": "Deliver",
    "record_unknown": "Record an open question", "request_clarification": "Ask the owner", "flag_check": "Flag a check",
    "get_run_state": "Read the run state",
    "get_operation_status": "Read an operation", "get_operation_history": "Read the operation history",
    "get_feedback_history": "Read the feedback history", "get_knowledge": "Read the knowledge",
    "cancel_operation": "Cancel an operation",
}
# The discovery steps the host agent reports by id (run_dashboard.DISCOVER_STEP_IDS), as the page's
# stage 01 names them (run-dashboard.js DISCOVER_STEPS; a test holds the two together).
HOST_STEPS = {"env": "Test environment", "evidence": "Static evidence", "graph": "Structure index", "manifest": "Capability map",
              "knowledge": "Behavior knowledge", "bind": "Bind to the index", "plan": "Scope plan", "audit": "Readiness audit",
              "doctor": "Prerequisites"}
# The actor that does a tool's work. A tool that is not named is placed by its effects (EFFECT_ACTORS,
# the first that matches), so a new tool needs no entry here.
TOOL_ACTORS = {"design_leaf_tests": "test_agents"}
EFFECT_ACTORS = (("invoke_runner", "author"), ("execute_checks", "verifier"))
# Where the flow places a tool when that is not the stage its registry entry names. Choosing the
# candidate to deliver is the first act of a delivery, not another rewrite.
PLACEMENT = {"select_candidate": "deliver"}
# Neutral tools (job_tools.Tool.neutral) leave the candidate's state alone and do not move the run to
# their stage; these do move it, as they do in a controller's round (strategies.controller.PROGRESS).
MOVES = frozenset({"run_workspace_agents", "create_implementation_workspace", "save_workspace_candidate"})
# How a step ended, for its color. An outcome that is not named is neutral.
GOOD = frozenset({"created", "ready", "done", "completed", "passed", "checks_passed", "selected", "saved", "succeeded",
                  "accepted", "prepared", "reused", "written", "delivered", "applied"})
BAD = frozenset({"regressed", "failed", "rejected", "error", "refused", "unusable", "delivered_with_failures"})
WARN = frozenset({"not_run", "not_configured", "disabled", "unverified", "blocked", "completed_with_gaps", "inconclusive",
                  "skipped", "invalid", "unavailable", "interrupted", "stopped", "cancelled", "budget_exhausted",
                  "usage_unknown", "partial", "requested", "not_found", "incomplete",
                  # a performance comparison that measured nothing (compare_performance)
                  "not_evaluated", "no_criteria"})
# Parameters and result fields a step may show: enums and ids, counts of lists, flags, numbers. A
# check is named by its alias (flag_check's check-N), the two candidates compare_candidates compares
# by their ids, and what a delivery requires by its word (deliver's require); what a parallel group
# does with what its requests wrote (run_parallel_agents' group: split or speculate) and the candidate
# its workspaces start from (base), and how a merge settles a path two parts name (on_conflict).
PARAM_ENUMS = ("role", "scope", "target", "profile", "candidate_id", "workspace_id",
               "require", "check", "a", "b", "group", "base", "on_conflict")
PARAM_COUNTS = ("capabilities", "issue_ids", "check_names", "requests", "parts", "leaves")
PARAM_FLAGS = ("wait", "force", "restore_drafts", "stop_at_first_failure", "discard_drafts")
RESULT_ENUMS = ("mode", "scope", "status", "reason", "candidate_id", "baseline", "role")
RESULT_NUMBERS = ("attempt", "exit_code", "failures", "failed_checks_total", "unverified_checks",
                  "executed_checks", "retained_checks", "capabilities",
                  # compare_performance: the benchmarks that are criteria, how many ran slower than allowed
                  # and how many failed in any way. No other tool's result has a field of these names.
                  "criteria", "slower", "failed_total")
# Outcomes of a call that had nothing to do because the job has that part switched off (no
# installation check configured, no performance acceptance). Such a call takes the run nowhere:
# it opens no visit of its stage, and the page counts it apart instead of drawing it as a step.
# So does a comparison of performance in a job whose project declares none (compare_performance:
# not_declared): nothing is measured, because nothing was to be held. That is no pass and no gap,
# so the outcome is in none of the sets above and reads neutral (tone).
OFF = frozenset({"disabled", "not_configured", "not_declared"})
JOB_ENDED = frozenset({"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled", "draft_ready"})
# A fixed job journals a tool only when it has ended. Until then its live phase says what runs
# (the phases of run_dashboard.PHASE_STAGE that a tool announces), and so who is working.
PHASE_TOOLS = {"preparing": "create_workspace", "baseline": "capture_baseline", "refactoring": "run_agent",
               "restoring": "restore_candidate", "candidate_checks": "run_checks", "verifying": "compare_behavior",
               "installing": "check_installation", "performance": "compare_performance", "publishing": "deliver",
               "original_replay": "deliver"}  # the left-out tests run on the delivered code: still the delivery
_ENUM = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _enum(value):
    return value if isinstance(value, str) and _ENUM.match(value) else None


def _number(value):
    return value if type(value) in {int, float} else None


def _time(value):
    """A record's time (ISO 8601) as a datetime that knows its zone, or None."""
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) and value else None
    except ValueError:
        return None
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def tone(outcome):
    """good, bad, warn or neutral: how an outcome reads, whatever tool reported it."""
    return "good" if outcome in GOOD else "bad" if outcome in BAD else "warn" if outcome in WARN else "neutral"


def _tool_actor(name, effects):
    return TOOL_ACTORS.get(name) or next((actor for effect, actor in EFFECT_ACTORS if effect in effects), "worker")


_CATALOG = None


def catalog(stages=None):
    """The registries a page names things from: stages, the actors and their layers, and job
    tools. Static for a process; a page reads it once. ``stages``: the run page's stage list
    (run_dashboard.STAGES)."""
    global _CATALOG
    if _CATALOG is None:
        from .job_tools import tools
        if stages is None:
            from .run_dashboard import STAGES as stages
        listed = [{"id": stage["id"], "title": stage["title"], "role": stage.get("role", "other"),
                   "does": STAGE_DOES.get(stage["id"], "")} for stage in stages]
        known = {stage["id"] for stage in listed}
        entries = {}
        for spec in tools():
            stage = PLACEMENT.get(spec.name, spec.stage)
            if stage not in known:  # a stage only a tool declares: shown after the listed ones
                known.add(stage)
                listed.append({"id": stage, "title": stage.replace("_", " ").capitalize(), "role": "other", "does": ""})
            entries[spec.name] = {"stage": stage, "actor": _tool_actor(spec.name, spec.effects),
                                  "title": TOOL_TITLES.get(spec.name, ""),
                                  "moves": not spec.neutral or spec.name in MOVES,
                                  "query": tuple(spec.effects) == ("read_state",),
                                  "summary": spec.summary.split(". ")[0].rstrip(".")[:200]}
        _CATALOG = {"schema_version": SCHEMA_VERSION, "stages": listed, "layers": [dict(layer) for layer in LAYERS],
                    "actors": [dict(actor) for actor in ACTORS], "tools": entries, "host_steps": dict(HOST_STEPS)}
    return _CATALOG


def _tool(name):
    return catalog()["tools"].get(name) or {"stage": None, "actor": "worker", "moves": False, "query": False}


def _detail(params, result):
    """The few fields of a call that say what it was about (see PARAM_ENUMS and the lists after it)."""
    params, result = (value if isinstance(value, dict) else {} for value in (params, result))
    out = {key: _enum(params[key]) for key in PARAM_ENUMS if _enum(params.get(key))}
    out.update({key: len(params[key]) for key in PARAM_COUNTS if isinstance(params.get(key), list)})
    out.update({key: True for key in PARAM_FLAGS if params.get(key) is True})
    out.update({key: _enum(result[key]) for key in RESULT_ENUMS if _enum(result.get(key))})
    out.update({key: result[key] for key in RESULT_NUMBERS if _number(result.get(key)) is not None})
    return out


def _counts(value, limit=10):
    """A mapping of codes to numbers (by reason, by status) with its codes as enums: the first ``limit``."""
    return {_enum(key): item for key, item in list((value if isinstance(value, dict) else {}).items())[:limit]
            if _enum(key) and _number(item) is not None}


def _facts(name, result):
    """What a controller job's call returned beyond its outcome (the results of plan S7), as a step
    shows it: numbers, flags, enums and ids, never a text. A comparison's measured size and the checks
    it left unverified, counted by why; each check's seconds of a timed run_checks; the agent sessions
    of the test design, the files it committed and that the baseline is owed a capture after it; a
    baseline capture's verdict on its usability, the designed files it took out again (the original
    changed, they broke a check, their own checks did not pass) and the files it could not measure into
    its fingerprint; the caps a seal found."""
    result = result if isinstance(result, dict) else {}
    out = {}
    if name == "compare_behavior" and isinstance(result.get("size"), dict):
        size = result["size"]
        out["size"] = {**{key: size[key] for key in ("total_tokens", "target_tokens", "baseline_tokens", "retained_percent")
                          if _number(size.get(key)) is not None},
                       "complete": size.get("complete") is True, **({"status": _enum(size["status"])} if _enum(size.get("status")) else {})}
    if name == "compare_behavior" and isinstance(result.get("unverified"), dict):
        counted = {_enum(reason): len(ids) for reason, ids in result["unverified"].items() if _enum(reason) and isinstance(ids, list)}
        if counted:
            out["unverified"] = counted
    if name == "run_checks" and isinstance(result.get("seconds"), dict):
        out["seconds"] = _counts(result["seconds"])
    if isinstance(result.get("sessions"), dict):
        sessions = result["sessions"]
        out["sessions"] = {"started": _number(sessions.get("started")) or 0, "completed": _number(sessions.get("completed")) or 0,
                           "failed": _counts(sessions.get("failed"))}
    if name == "capture_baseline" and "usable" in result:
        out["usable"] = result["usable"] if isinstance(result["usable"], bool) else None
        out.update({key: result[key] for key in ("knockouts_not_evaluated", "docstring_example_cases") if _number(result.get(key))})
    if name == "capture_baseline" and isinstance(result.get("designed_tests_dropped"), dict):
        # A capture that followed a design took designed files out again (the original changed under it, they
        # broke a check of the project, their own checks did not pass): how many went, tests and performance
        # files. Not ``kept``, which counts the designed tests that stay.
        dropped = result["designed_tests_dropped"]
        out["dropped"] = sum(_number(dropped.get(key)) or 0 for key in ("tests", "performance"))
        # Why they went, as the capture says it (job_tools.freeze.DROPPED_FOR: its ``reason``, then what ``also``
        # lists), and how many designed tests stay where some do.
        causes = [code for code in map(_enum, [dropped.get("reason"), *(dropped["also"] if isinstance(dropped.get("also"), list)
                                                                      else [])][:5]) if code]
        if causes:
            out["dropped_why"] = causes
        if _number(dropped.get("kept")):
            out["kept"] = dropped["kept"]
    if name == "capture_baseline" and result.get("fingerprint_complete") is False:
        # Its result counts the files it could not measure by reason code: how many in all.
        unmeasured = result.get("unmeasured")
        out["unmeasured"] = (sum(count for count in unmeasured.values() if type(count) is int and count > 0)
                             if isinstance(unmeasured, dict) else len(unmeasured) if isinstance(unmeasured, list) else 0)
    if name == "design_leaf_tests" and isinstance(result.get("committed"), dict):
        # A design ends at its commit: the files it committed, and that the baseline is to be captured again.
        out["committed"] = sum(value for value in result["committed"].values() if _number(value) is not None)
        out["recapture_owed"] = result.get("recapture_owed") is True
    if name == "seal_contract" and isinstance(result.get("caps"), list):
        out["caps"] = len(result["caps"])
    if _enum(result.get("readiness")):
        out["readiness"] = result["readiness"]
    if _number(result.get("missing_leaves")) is not None:
        out["missing_leaves"] = result["missing_leaves"]
    if name in ("run_parallel_agents", "merge_candidate_parts"):
        # The paths a later part lost to an earlier one, and the files a part's candidate no longer has (a merge
        # deletes none), counted: the paths themselves are the page's ledger's (run_dashboard._groups).
        out.update({key: len(result[key]) for key in ("conflicts", "deleted") if isinstance(result.get(key), list) and result[key]})
    if name == "run_parallel_agents":
        out.update(_group(result))
    return out


def _group(result):
    """What a parallel group (run_parallel_agents) returned, as its step shows it: split or speculate and
    the candidate its workspaces started from; its author sessions (``sessions``: started, completed and
    the others by status, as a freeze step's are counted); the requests that lost a path to an earlier
    one in a split's merge (``rerun``, by request number from 1); the versions a speculating group saved
    (``versions``); and a group given back (``counted`` false: no session of it counted)."""
    out = {key: _enum(result[key]) for key in ("group", "base") if _enum(result.get(key))}
    entries = [entry for entry in result.get("requests") or [] if isinstance(entry, dict)][:20]
    if entries:
        statuses = [_enum(entry.get("status")) or "unknown" for entry in entries]
        failed = {}
        for status in statuses:
            if status != "completed":
                failed[status] = failed.get(status, 0) + 1
        out["sessions"] = {"started": len(statuses), "completed": statuses.count("completed"), "failed": failed}
    rerun = sorted({number for number in result.get("rerun") or [] if type(number) is int})[:20]
    if rerun:
        out["rerun"] = rerun
    if result.get("group") == "speculate" and isinstance(result.get("candidates"), list):
        out["versions"] = [_enum(item) for item in result["candidates"] if _enum(item)][:20]
    if result.get("counted") is False:
        out["counted"] = False
    return out


def _layers(view):
    """The dependency layer of each scope, as the page's ledger reads the scopes of the job's selection
    (run_dashboard._layers: while the owner's parallel mode is on and the selection is in two scopes or
    more): ({scope id: its layer, from 1}, how many layers); nothing without."""
    layers = (((view.get("progress") or {}).get("ledger") or {}).get("layers")) or []
    numbers = {scope: layer["number"] for layer in layers if isinstance(layer, dict) and type(layer.get("number")) is int
               for scope in layer.get("scopes") or [] if _enum(scope)}
    return numbers, len(layers)


def _layer(layered, name, params):
    """A step's ``layer``: the layers of the scopes an implementation call writes (implemented, from 1) and how
    many layers there are; nothing for another call or for a scope the layers do not hold."""
    numbers, count = layered
    found = [numbers.get(scope) for scope in implemented(name, params)]
    return {"layer": {"numbers": sorted(set(found)), "of": count}} if found and None not in found else {}


def _group_role(name, params, result):
    """A parallel group's role before its result names it (one role for every request; implement by
    default), so that a group that runs or waits its turn says what its authors do."""
    if name != "run_parallel_agents" or _enum((result or {}).get("role")):
        return {}
    requests = (params or {}).get("requests") if isinstance(params, dict) else None
    first = requests[0] if isinstance(requests, list) and requests and isinstance(requests[0], dict) else {}
    return {"role": _enum(first.get("role")) or "implement"}


def implemented(name, params):
    """The scopes an implementation call writes: run_agent's scope (its role implement, the default), or
    those of a split group whose every request is an implement request for a scope; none for any other
    call, a speculating group's included (its versions are candidates of their own, none of them the
    job's until restored). The mainline writes a first implementation of several scopes so, by layer
    or, in parallel mode, in one group or two, and reads the same calls as its groups
    (strategies.advice._authored)."""
    params = params if isinstance(params, dict) else {}

    def implements(item):
        return (item.get("role") or "implement") == "implement" and _enum(item.get("scope")) is not None
    if name == "run_agent":
        return [params["scope"]] if implements(params) else []
    requests = params.get("requests") if name == "run_parallel_agents" and params.get("group") == "split" else None
    if isinstance(requests, list) and requests and all(isinstance(item, dict) and implements(item) for item in requests):
        return [item["scope"] for item in requests]
    return []


def _request(item):
    """What tells an author request apart from another (run_agent's parameters, or a request of a group's): its
    role, and the scope it names, else the capabilities it names, else its instructions."""
    item = item if isinstance(item, dict) else {}
    named = (("scope", item["scope"]) if isinstance(item.get("scope"), str) and item["scope"]
             else ("capabilities", frozenset(item["capabilities"])) if isinstance(item.get("capabilities"), list)
             and item["capabilities"] and all(isinstance(value, str) for value in item["capabilities"])
             else ("instructions", item["instructions"]) if isinstance(item.get("instructions"), str) and item["instructions"]
             else None)
    return None if named is None else (item.get("role") or "implement", named)


REPLACING = ("restore_candidate", "merge_candidate_parts", "select_candidate")  # calls that put other files in the drafts


def reruns(history):
    """The requests of a split whose files its merge partly dropped (its rerun: each lost a path to an
    earlier request that changed it with other bytes), as later calls wrote them again, oldest first:
    {"group": the split's operation id, "request": its number, "by": the id of the operation that wrote
    it again, "tool": that operation's tool, "as": the number of the request that did in a later group
    (None for an author call)}.

    A later call writes such a request again when it asks for the same request: an author call
    (run_agent) or a request of a later group of the same role that names the same scope (else the
    same capabilities, else the same instructions), as the parallel mainline writes each one again on
    the split's candidate (strategies.advice). Each is taken once, by the first such call; a request
    that names none of them is never matched. A later split, and a call that put other files in the
    drafts' place (a restore, a merge or a selection), end the wait: what is written after them is no
    longer the split's request written again. ``history``: the job's operations, oldest first."""
    from .strategies.controller import UNRUN
    found, waiting = [], []  # waiting: [(the split's id, the request's number, what tells it apart)]
    for op in history:
        tool, status = op.get("tool"), op.get("status")
        if status in UNRUN or tool not in ("run_agent", "run_parallel_agents", *REPLACING):
            continue
        identifier = op.get("id") or "op-" + str(op.get("seq"))
        params = op.get("params") if isinstance(op.get("params"), dict) else {}
        if tool in REPLACING:
            waiting = [] if status == "ok" and op.get("outcome") == "done" else waiting
            continue
        asked = [params] if tool == "run_agent" else [item if isinstance(item, dict) else {} for item in params.get("requests") or []]
        for number, item in enumerate(asked, 1):
            key = _request(item)
            taken = next((entry for entry in waiting if key is not None and entry[2] == key), None)
            if taken is not None:
                waiting.remove(taken)
                found.append({"group": taken[0], "request": taken[1], "by": identifier, "tool": tool,
                              "as": number if tool == "run_parallel_agents" else None})
        result = op.get("result") if isinstance(op.get("result"), dict) else {}
        if tool == "run_parallel_agents" and params.get("group") == "split" and status == "ok":
            lost = sorted({number for number in result.get("rerun") or [] if type(number) is int and 0 < number <= len(asked)})
            waiting = [(identifier, number, _request(asked[number - 1])) for number in lost if _request(asked[number - 1])]
    return found


def _chosen_by(caller, strategy):
    if caller == "strategy:controller":
        return "controller"
    if caller == "strategy:fixed":
        return "policy"  # the fixed pipeline, or a controller job's advised step
    return "owner" if caller == "owner" else _enum(caller) or "worker"


def _state(status, running_states=("running",)):
    """A step's state for the page: active, queued, done, blocked, failed, skipped or interrupted."""
    if status in running_states or status == "active":
        return "active"
    return {"ok": "done", "done": "done", "pending": "queued", "blocked": "blocked", "invalid": "blocked",
            "skipped": "skipped", "not_triggered": "skipped", "interrupted": "interrupted", "stopped": "interrupted",
            "cancelled": "interrupted", "error": "failed", "failed": "failed"}.get(status, "done")


def _cleared(tool, result):
    """Whether a call's result is a screen (a targeted comparison) that found nothing to repair: the
    checks it named passed, though a screen is never acceptance and its outcome stays unverified.
    The fixed pipeline's result says so (cleared); otherwise it is read from the result as
    job_tools.verify._cleared decides it: targeted, no failure and no failed check, nothing unsafe."""
    if tool != "compare_behavior" or not isinstance(result, dict) or result.get("scope") != "targeted":
        return False
    if isinstance(result.get("cleared"), bool):
        return result["cleared"]
    return result.get("unsafe") is False and result.get("failed_checks_total") == 0 and result.get("failures") == 0


def _planned(result):
    """A round's chosen calls by index (its decision record ``result``): those it runs first, then
    those it dropped (strategies.controller.parse)."""
    return [call for call in [*(result.get("calls") or []), *(result.get("dropped") or [])] if isinstance(call, dict)]


def condition(call):
    """The condition a chosen call ran on (its answer's ``when``: the earlier call of the answer it
    reads, counted from 1, and the outcome words it runs after), as a step shows it: words that are
    no enum are left out. None for a call without one."""
    when = call.get("when") if isinstance(call, dict) else None
    if not isinstance(when, dict) or type(when.get("call")) is not int:
        return None
    return {"call": when["call"], "outcome": [_enum(word) for word in when.get("outcome") or [] if _enum(word)][:10]}


def cut_short(record, history):
    """What kept the batch of a controller round (its decision record ``record``) from running to its
    end, as strategies.controller._cut_short decides it (the owner's decision 62: the delegation of
    such a batch takes no step): the first of its calls that ended the batch for the later calls
    without a condition (controller._ends: a call that changes the job was blocked, failed or got a
    receipt instead of running, or an author call or a save had its output rejected), with how it
    ended (``tool``, ``word``), else the first call its answer held invalid (parse dropped it and
    every call after it), with its receipt's status. None when the batch ran to its end: a call not
    triggered and a refused call that only reads or communicates end nothing."""
    from .strategies import controller
    listed = {key: record[key] if isinstance(record.get(key), list) else [] for key in ("calls", "dropped")}
    calls, number = len(listed["calls"]), record.get("round")
    lines = sorted((op for op in history if isinstance(op.get("ref"), dict) and op["ref"].get("round") == number
                    and type(op["ref"].get("index")) is int and op["ref"]["index"] < calls), key=lambda op: op["ref"]["index"])
    ended = next((op for op in lines if controller._ends(op)), None)
    if ended is not None:
        return {"tool": _enum(ended.get("tool")), "word": _enum(controller._word(ended))}
    dropped = [item for item in listed["dropped"] if isinstance(item, dict)]
    return {"tool": _enum(dropped[0].get("tool")), "word": _enum(dropped[0].get("status"))} if dropped else None


def delegations(journal, history, status=None, config=None):
    """Each controller round whose answer delegated to the mainline (strategies.controller: its
    follow), by round number: the stage it may go up to (``until``) and at most how many steps
    (``max_steps``), the steps it took (``steps``: the operations whose ref names the round and a
    follow number, in order) and why it stopped (``stopped``, None while it goes on).

    No record names why a delegation stopped, so it is read from the records in the order the
    controller decides it (controller._next, then _stopped): a job that ended with no round after it
    ended there (delivered, or stopped by the mainline, before any stop condition is tested); its
    batch did not run to its end (``cut``, cut_short: such a delegation takes no step, the owner's
    decision 62; one that took steps is a journal of a nanolize from before, read as the others); the
    owner acted after the answer (an authorization, or a call of theirs that is no query), or a new
    launch began (a resumed job asks again); it took max_steps steps; its last step was refused, had
    its output rejected or ended with an outcome the mainline does not go on from (advice.normal).
    Otherwise the round the controller was asked next says what the mainline's step was (its
    ``default``): a stop, a step of a stage after until, or a decision of the advice it saw (a
    repair, an optimization, a restore, a fail, a pause, or a delivery when until is not deliver).
    The controller decided the stop on the journal it made that round's context from (the next
    record's ``through``), so a call the owner made while that round's agent answered (served
    beside it, job_runner.serve) is not why. A next line the controller's admission wrote
    (budget_exhausted, disabled, usage_unknown) asked nobody and names no advice: the round's own
    advice then says the decision when nothing ran since its context (no call, no step), else the
    controller was not asked (``not_asked``, with that line's outcome). Without a next round the job
    waits for its owner, or the delegation goes on, as it does while one of its steps runs.
    ``status`` is the job's; ``config`` its configuration (the leaf test policy advice.normal
    reads).

    The journal and ``history`` are each read once, whatever the number of rounds (a job may hold a
    thousand, and its page is polled every second): every operation by the round its ref names, and
    the operations and launches in the order of their lines."""
    from bisect import bisect_left, bisect_right
    from types import SimpleNamespace
    from .job_tools import OWNER, lookup
    from .strategies import advice, controller
    decisions = [entry for entry in journal if entry.get("kind") == "decision" and isinstance(entry.get("result"), dict)]
    by_round = {}  # each round's operations (its calls' lines and receipts, and its delegation's steps)
    for op in history:
        if isinstance(op.get("ref"), dict):
            by_round.setdefault(op["ref"].get("round"), []).append(op)
    # The operations (also one that still runs, by its start line) and the launches, in the order of their lines.
    timeline = sorted([*history, *(line for line in journal if line.get("kind") == "session")],
                      key=lambda line: line.get("seq", 0))
    seqs = [line.get("seq", 0) for line in timeline]
    found = {}
    for position, entry in enumerate(decisions):
        record = entry["result"]
        follow = record.get("follow")
        if record.get("outcome") != "applied" or not isinstance(follow, dict) or follow.get("until") not in controller.STAGES:
            continue
        number, until = record.get("round"), follow["until"]
        limit = follow.get("max_steps") if type(follow.get("max_steps")) is int else controller.FOLLOW_STEPS
        own = by_round.get(number, [])
        steps = sorted((op for op in own if "follow" in op["ref"]), key=lambda op: (op["ref"].get("follow") or 0, op.get("seq", 0)))
        following = decisions[position + 1] if position + 1 < len(decisions) else None
        through = following["result"].get("through") if following is not None else None
        end = (through + 1 if type(through) is int else following["seq"]) if following is not None else float("inf")
        # What came between the answer and the next round, in order: the operations and the launches, up to the
        # last line the controller read before it asked that round (through).
        between = timeline[bisect_right(seqs, entry["seq"]):bisect_left(seqs, end)]

        def stopped():
            if steps and steps[-1].get("status") == "running":
                return None  # a step of it runs: the controller tests its stop conditions once that step has ended
            if following is None and status in JOB_ENDED:
                # The job ended with no round after it: delivered, or stopped by the mainline, which ends the job before
                # any stop condition is tested (controller._next), or cancelled.
                return {"reason": "ended", "status": _enum(status)}
            cut = cut_short(record, own)  # the round's own lines are those cut_short reads
            if cut is not None and not steps:
                return {"reason": "cut", **cut}
            for line in between:
                if line.get("kind") == "session":
                    return {"reason": "resumed"}
                spec = lookup(line.get("tool")) if isinstance(line.get("tool"), str) else None
                if line.get("kind") == OWNER or line.get("caller") == "owner" and not (
                        spec is not None and spec.effects == ("read_state",)):
                    return {"reason": "owner"}
            if len(steps) >= limit:
                return {"reason": "steps", "steps": len(steps)}
            last = steps[-1] if steps else None
            if last is not None and (last.get("status") != "ok" or controller._made_none(last)
                                     or not advice.normal(SimpleNamespace(config=config or {}), last)):
                return {"reason": "outcome", "tool": _enum(last.get("tool")), "word": _enum(controller._word(last))}
            if following is not None:
                result = following["result"]
                tool = result.get("default")
                spec = lookup(tool) if isinstance(tool, str) else None
                if spec is None:
                    return {"reason": "stop"}
                if spec.stage in controller.STAGES and controller.STAGES.index(spec.stage) > controller.STAGES.index(until):
                    return {"reason": "stage", "tool": _enum(tool), "stage": _enum(spec.stage)}
                advised = result.get("advice") if isinstance(result.get("advice"), dict) else None
                asked = result.get("outcome") in controller.CONSULTED
                if advised is None and not asked and not steps and not record.get("calls"):
                    # Nobody was asked, so that line names no advice; nothing ran since this round's own context.
                    advised = record.get("advice") if isinstance(record.get("advice"), dict) else None
                action = _enum((advised or {}).get("action"))
                if action in controller.DECISIONS or action == "deliver" and until != "deliver":
                    return {"reason": "decision", "action": action}
                if not asked:
                    return {"reason": "not_asked", "outcome": _enum(result.get("outcome")), "tool": _enum(tool)}
                return {"reason": "asked", "tool": _enum(tool)}
            return {"reason": "paused"} if status == "paused" else None
        found[number] = {"until": until, "max_steps": limit, "steps": steps, "stopped": stopped()}
    return found


def host_steps(view, journal, config):
    """What the host agent reported of discovery, the selection service, and the owner's submission."""
    steps, recorded = [], view.get("stages") or {}
    discover, scope = recorded.get("discover") or {}, recorded.get("scope") or {}
    rows = [row for row in discover.get("steps") or [] if isinstance(row, dict)]
    for row in rows:
        status = row.get("status")
        steps.append({"kind": "progress", "stage": "discover", "actor": "host", "by": "host",
                      "name": _enum(row.get("id")), "label": row.get("label") if isinstance(row.get("label"), str) else None,
                      "status": status, "state": _state(status),
                      "tone": "bad" if status == "failed" else "good" if status == "done" else "neutral"})
    if not rows and discover.get("status") in {"active", "done", "failed"}:
        status = discover["status"]
        steps.append({"kind": "progress", "stage": "discover", "actor": "host", "by": "host", "name": "discover",
                      "status": status, "state": _state(status), "tone": "bad" if status == "failed" else "neutral"})
    review, job = view.get("review"), view.get("job")
    if review:
        serving = review.get("status") == "ready" or bool(job)
        steps.append({"kind": "progress", "stage": "scope", "actor": "host", "by": "host", "name": "review",
                      "status": review.get("status"), "state": "done" if serving else "failed",
                      "tone": "good" if serving else "bad"})
        # Who submits: the owner on the page, or, in a run its owner started as unattended, the host agent with
        # the review's code. Such a run waits for nobody: its Submit is a step of the host agent's, and the page
        # must not say that the owner is needed (focus) or that the owner did it.
        alone = review.get("unattended") is True
        steps.append({"kind": "owner", "stage": "scope", "actor": "host" if alone else "owner", "by": "host" if alone else "owner",
                      "name": "submit", "status": "done" if job else "pending", "state": "done" if job else "active",
                      "tone": "good" if job else "neutral", **({"unattended": True} if alone else {})})
    elif scope.get("status") == "failed":
        steps.append({"kind": "progress", "stage": "scope", "actor": "host", "by": "host", "name": "review",
                      "status": "failed", "state": "failed", "tone": "bad"})
    return steps


def job_steps(view, journal, config):
    """The job's journal as steps: worker launches, controller rounds and every tool call, with the
    calls of the newest batch that have not run yet. A fixed job's running tool is read from its
    live phase (PHASE_TOOLS), since its journal names a tool only once it has ended."""
    job = view.get("job")
    if not job or not journal:
        return _live_phase(view, [], config) if job else []
    from .job_tools import OWNER, _operations
    from .strategies.controller import MAX_CALLS
    strategy = (config.get("strategy") or {}).get("name", "fixed")
    session = max((entry.get("session", 0) for entry in journal if entry.get("kind") == "session"), default=0)
    operations, receipts, rows = _operations(journal, session), set(), []
    # Each chosen call by (round, index), for its condition; and what each round that delegated did.
    chosen = {(entry["result"].get("round"), index): call for entry in journal
              if entry.get("kind") == "decision" and isinstance(entry.get("result"), dict)
              for index, call in enumerate(_planned(entry["result"]))}
    delegated = delegations(journal, operations, job.get("status"), config) if strategy == "controller" else {}
    # A call that wrote a split's request again whose path the merge gave an earlier request (reruns), and the
    # dependency layer of the scopes an implementation call writes (the page's ledger reads the scopes' layers).
    again = {}
    for item in reruns(operations) if strategy == "controller" else []:
        again.setdefault(item["by"], {"group": _enum(item["group"]), "request": item["request"]})
    layered, authors, designers, writes = _layers(view), _authors(view), _designers(view), _writes(view)
    for op in operations:
        ref = op.get("ref") if isinstance(op.get("ref"), dict) else {}
        receipts.add((ref.get("round"), ref.get("index")))
        identifier = op.get("id") or "op-" + str(op.get("seq"))
        started = re.fullmatch(r"op-(\d+)", identifier)
        order = int(started.group(1)) if started else op.get("seq", 0)
        if op.get("kind") == OWNER:
            rows.append((order, {"kind": "owner", "actor": "owner", "by": "owner", "name": _enum(op.get("tool")) or "authorize",
                                 "status": "done", "state": "done", "tone": "neutral", "at": op.get("time")}))
            continue
        name = _enum(op.get("tool")) or "?"
        entry, status = _tool(name), op.get("status")
        outcome = _enum(op.get("outcome")) or _enum(status)
        result = op.get("result") if isinstance(op.get("result"), dict) else {}
        # Nothing to do because the job has that part switched off: a run of the owner's delivery checks in a job
        # whose owner configured none (a controller job's run_checks: not_run, not_configured) reads like OFF.
        off = outcome in OFF or outcome == "not_run" and result.get("reason") == "not_configured"
        # A parallel group saves a candidate for each workspace before a split merges them: what it made is the
        # split's merged candidate, the current one (a speculating group's versions are its facts).
        made = (_enum(result.get("candidate_id")) if name == "run_parallel_agents" else
                next((_enum(item.get("id")) for item in op.get("artifacts") or []
                      if isinstance(item, dict) and item.get("kind") == "candidate"), None))
        when = condition(chosen.get((ref.get("round"), ref.get("index")))) if "index" in ref else None
        # A screen that cleared: the checks it named passed (its outcome stays unverified, a screen is no acceptance).
        cleared = status == "ok" and _cleared(name, result)
        detail = {**_detail(op.get("params"), result), **({"cleared": True} if cleared else {}),
                  **(_facts(name, result) if strategy == "controller" else {}),
                  **({"redoes": again[identifier]} if identifier in again else {}),
                  **_layer(layered, name, op.get("params")), **_group_role(name, op.get("params"), result),
                  **({"writes": writes[identifier]} if name == "run_agent" and writes.get(identifier) else {}),
                  **({"authors": authors[identifier]} if name == "run_parallel_agents" and authors.get(identifier) else {}),
                  **({"designers": designers[identifier]} if name == "design_leaf_tests" and designers.get(identifier) else {})}
        rows.append((order, {
            "kind": "tool", "id": _enum(identifier), "tool": name, "stage": entry["stage"], "actor": entry["actor"],
            # A call whose condition was not met never ran: it joins the visit the run is in, as a lookup does.
            "by": _chosen_by(op.get("caller"), strategy), "moves": entry["moves"] and not off and status != "not_triggered",
            **({"off": True} if off else {}),
            "status": _enum(status), "state": _state(status), "outcome": outcome,
            "tone": "neutral" if status == "running" else "warn" if status in {"blocked", "invalid", "skipped", "interrupted",
                                                                                "stopped", "cancelled"}
                    else "bad" if status == "error" else "good" if cleared else tone(outcome),
            "round": _number(ref.get("round")), "index": _number(ref.get("index")),
            # A step of the mainline that the round delegated: its place in that delegation, from 1.
            **({"follow": _number(ref.get("follow"))} if "follow" in ref else {}),
            **({"when": when} if when else {}),
            "background": op.get("background") is True, "candidate": _enum(op.get("candidate")), "made": made,
            "at": op.get("started_at"), "seconds": _number(op.get("duration_seconds")), "detail": detail}))
    latest = None
    for entry in journal:
        kind = entry.get("kind")
        if kind == "session":
            rows.append((entry.get("seq", 0), {"kind": "session", "actor": "worker", "by": "owner" if entry.get("reason") == "resume" else "worker",
                                               "name": _enum(entry.get("reason")) or "start", "status": "done", "state": "done",
                                               "tone": "neutral", "at": entry.get("time")}))
        result = entry.get("result") if kind == "decision" and isinstance(entry.get("result"), dict) else None
        if result is None:
            continue
        number, outcome = _number(result.get("round")), _enum(result.get("outcome"))
        planned = _planned(result)
        advice = result.get("advice") if isinstance(result.get("advice"), dict) else {}
        first = _enum(planned[0].get("tool")) if planned else None
        latest = (entry.get("seq", 0), number, planned) if outcome == "applied" else None
        follow = delegated.get(number)
        rows.append((entry.get("seq", 0), {
            "kind": "round", "actor": "controller", "by": "controller", "round": number, "outcome": outcome,
            "status": "ok" if outcome == "applied" else outcome, "state": "done" if outcome == "applied" else "blocked",
            "tone": "neutral" if outcome == "applied" else "warn",
            "tools": [_enum(call.get("tool")) or "?" for call in planned[:MAX_CALLS]],
            "tokens": _number(result.get("tokens")), "seconds": _number(result.get("duration_seconds")),
            "advice": _enum(advice.get("action")) or _enum(result.get("default")),
            "followed": first == result.get("default") if outcome == "applied" and planned else None,
            "corrected": isinstance(result.get("correction"), dict), "at": entry.get("time"),
            # The answer delegated to the mainline once its calls ran: how far, how many steps it took, why it stopped.
            **({"follow": {"until": follow["until"], "max_steps": follow["max_steps"], "steps": len(follow["steps"]),
                           "stopped": follow["stopped"]}} if follow else {})}))
    if latest and job.get("status") not in JOB_ENDED:
        # The calls of the newest batch that have no line yet: they run next, in this order, after
        # everything that has started.
        _, number, planned = latest
        seq = max((order for order, _ in rows), default=0) + 1
        for index, call in enumerate(planned[:MAX_CALLS]):
            if (number, index) in receipts:
                continue
            name = _enum(call.get("tool")) or "?"
            entry = _tool(name)
            when = condition(call)
            rows.append((seq + (index + 1) / 100, {
                "kind": "tool", "tool": name, "stage": entry["stage"], "actor": entry["actor"], "by": "controller",
                "moves": entry["moves"], "status": "pending", "state": "queued", "outcome": None, "tone": "neutral",
                "round": number, "index": index, **({"when": when} if when else {}), "background": call.get("background") is True,
                "detail": {**_detail(call.get("params"), None), **_layer(layered, name, call.get("params")),
                           **_group_role(name, call.get("params"), None)}}))
    steps = [step for _, step in sorted(rows, key=lambda row: row[0])]
    return steps + _live_phase(view, steps, config)


def _phase_began(job):
    """When the job entered its live phase: the time of the first of its newest events that name
    that phase. None when no event tells."""
    began = None
    for event in reversed([event for event in job.get("events") or [] if isinstance(event, dict)]):
        if event.get("phase") != job.get("phase"):
            break
        began = _time(event.get("time")) or began
    return began


def _ended_since(steps, name, began):
    """Whether a journaled call of the tool ``name`` ended at or after ``began``."""
    for step in steps:
        started = _time(step.get("at")) if step.get("kind") == "tool" and step.get("tool") == name else None
        if started is not None and started + timedelta(seconds=step.get("seconds") or 0) >= began:
            return True
    return False


def _live_phase(view, steps, config):
    """The step a running job's live phase stands for when its journal shows none running.

    A phase outlives the tool that announced it: a fixed job that has compared its candidate stays
    in ``verifying`` while it checks an installation nobody configured, records its decision and
    starts the delivery. So the phase stands for its tool only until the journal holds a call of
    that tool which ended after the phase began; from then on nothing is known to run, and the
    page says only where the job is."""
    job = view.get("job")
    if not job or job.get("status") != "running" or any(step.get("state") == "active" for step in steps):
        return []
    phase, strategy = job.get("phase"), (config.get("strategy") or {}).get("name", "fixed")
    if phase == "controller":
        rounds = [step["round"] for step in steps if step.get("kind") == "round" and step.get("round") is not None]
        if any(step.get("state") == "queued" for step in steps):
            return []  # the batch goes on: its next call starts at once
        return [{"kind": "round", "actor": "controller", "by": "controller", "round": max(rounds, default=0) + 1,
                 "outcome": None, "status": "running", "state": "active", "tone": "neutral", "tools": [], "tokens": None,
                 "seconds": None, "advice": None, "followed": None, "corrected": False}]
    # A controller job journals every call as it starts: between two calls nothing runs, whatever
    # phase the last tool left behind.
    name = PHASE_TOOLS.get(phase) if strategy != "controller" else None
    if not name:
        return []
    began = _phase_began(job)
    if began is not None and _ended_since(steps, name, began):
        return []
    entry = _tool(name)
    # What the author's call is for: the stage model reads it from the pipeline's events (its ``calls``).
    calls = (view.get("model") or {}).get("calls") or []
    detail = {"mode": _enum(calls[-1])} if name == "run_agent" and calls and _enum(calls[-1]) else {}
    return [{"kind": "tool", "tool": name, "stage": entry["stage"], "actor": entry["actor"], "by": "policy",
             "moves": entry["moves"], "status": "running", "state": "active", "outcome": None, "tone": "neutral",
             "inferred": True, "detail": detail}]


PROVIDERS = [host_steps, job_steps]  # each: (view, journal, config) -> steps, oldest first


def _visits(steps, order):
    """The path through the stages. A step that moves the run opens a visit of its stage unless the
    run is already there; every other step joins the visit the run is in. A visit of an earlier
    stage than the one before it starts a new lap. The job's own steps never join a visit of the
    host agent's stages: a launch or a round before the job's first tool opens the job's first
    stage. A visit of calls that only wait their turn is ``queued``: the path as it is planned."""
    tools = catalog()["tools"].values()
    first = min((entry["stage"] for entry in tools if entry["stage"] in order), key=order.get, default=None)
    visits, lap = [], 0
    for position, step in enumerate(steps):
        stage, kind = step.get("stage"), step.get("kind")
        moves = kind in {"progress", "owner"} and stage is not None or kind == "tool" and step.get("moves")
        current = visits[-1] if visits else None
        if not moves and kind in {"session", "round", "tool"} and first is not None and (
                current is None or order.get(current["stage"], 0) < order[first]):
            stage, moves = first, True
        if moves and stage is not None and (current is None or current["stage"] != stage):
            if current is not None and order.get(stage, len(order)) < order.get(current["stage"], len(order)):
                lap += 1
            # ``host``: a visit of what the host agent and the owner did before the job existed.
            current = {"stage": stage, "lap": lap, "steps": [], "state": "queued", "host": kind in {"progress", "owner"}}
            visits.append(current)
        if current is None:
            continue
        current["steps"].append(position)
        step["visit"] = len(visits) - 1
        state = step.get("state")
        if state == "active":
            current["state"] = "active"
        elif state == "failed" and current["state"] != "active":
            current["state"] = "failed"
        elif state != "queued" and current["state"] == "queued":
            current["state"] = "done"
    return visits


def _focus(view, steps, visits):
    """The one thing the run does or waits for now: who, in which stage, with which step."""
    job, model = view.get("job"), view.get("model") or {}
    stage_ids = [stage["id"] for stage in model.get("stages") or []]
    shown = stage_ids[model["current"]] if stage_ids and isinstance(model.get("current"), int) else None
    walked = [visit for visit in visits if visit["state"] != "queued"]
    last_stage = walked[-1]["stage"] if walked else shown
    if job and (not walked or walked[-1]["host"]):
        last_stage = shown  # the job has run no tool yet: it is where its events say it is
    if not job:
        active = next((step for step in reversed(steps) if step.get("state") == "active"), None)
        if active and active.get("actor") == "owner":
            return {"state": "attention", "actor": "owner", "stage": "scope", "what": "submit", "step": steps.index(active)}
        if active:
            return {"state": "active", "actor": active["actor"], "stage": active.get("stage"), "what": active.get("name"),
                    "step": steps.index(active)}
        return {"state": "idle", "actor": "host", "stage": shown, "what": "waiting"}
    status = job.get("status")
    if status in JOB_ENDED:
        return {"state": "ended", "actor": None, "stage": "deliver" if status != "cancelled" else last_stage, "what": _enum(status)}
    if status == "paused":
        pause = job.get("pause") if isinstance(job.get("pause"), dict) else {}
        return {"state": "attention", "actor": "owner", "stage": last_stage, "what": _enum(pause.get("reason")) or "owner_hold",
                "awaiting": [_enum(item) for item in pause.get("awaiting") or [] if _enum(item)][:20]}
    if status == "queued" or job.get("phase") == "queued":
        return {"state": "waiting", "actor": "worker", "stage": last_stage, "what": "queued"}
    if status != "running":  # a record that cannot be read just now (run_dashboard shows it as unavailable)
        return {"state": "waiting", "actor": "worker", "stage": last_stage, "what": _enum(status) or "unavailable"}
    running = [position for position, step in enumerate(steps) if step.get("state") == "active" and step.get("kind") == "tool"]
    moving = [position for position in running if steps[position].get("moves")]
    if running:
        position = (moving or running)[-1]
        step = steps[position]
        return {"state": "active", "actor": step["actor"], "stage": step.get("stage") or last_stage, "what": step["tool"],
                "step": position, "since": step.get("at"), "by": step.get("by")}
    choosing = next((position for position, step in reversed(list(enumerate(steps)))
                     if step.get("kind") == "round" and step.get("state") == "active"), None)
    if choosing is not None:
        return {"state": "active", "actor": "controller", "stage": last_stage, "what": "choosing", "step": choosing,
                "round": steps[choosing].get("round")}
    upcoming = next((position for position, step in enumerate(steps) if step.get("state") == "queued"), None)
    if upcoming is not None:  # between two calls of a batch: the next one is about to start
        step = steps[upcoming]
        return {"state": "active", "actor": step["actor"], "stage": step.get("stage") or last_stage, "what": step["tool"],
                "step": upcoming, "by": step.get("by")}
    return {"state": "active", "actor": "worker", "stage": last_stage, "what": _enum(job.get("phase")) or "working"}


def _stage_states(view, visits, focus, order):
    """Each stage's state. The stage model's states stand (of a job that ended they know a gap, a
    failure); a job that still runs or waits is then marked from its own path: where it is, and
    which later stages it has left and will meet again."""
    model, job = view.get("model") or {}, view.get("job")
    states = dict(zip((stage["id"] for stage in model.get("stages") or []), model.get("states") or []))
    counts, hosts = {}, set()
    for visit in visits:
        if visit["state"] == "queued":
            states.setdefault(visit["stage"], "pending")
            continue  # planned, not walked
        counts[visit["stage"]] = counts.get(visit["stage"], 0) + 1
        states.setdefault(visit["stage"], "done")
        if visit["host"]:
            hosts.add(visit["stage"])
    live = bool(job) and job.get("status") not in JOB_ENDED and bool(visits) and focus.get("stage") in order
    if live:
        here = order[focus["stage"]]
        for stage, state in list(states.items()):
            if stage in hosts:
                continue  # the stages before the job (the host agent's and the owner's)
            if stage == focus["stage"]:
                states[stage] = "paused" if focus["state"] == "attention" else "active"
            elif stage in counts:
                states[stage] = "looped" if order[stage] > here else "done"
            elif state in {"active", "paused", "looped"}:
                states[stage] = "pending" if order[stage] > here else "done"
    return [{"id": stage, "state": state, "visits": counts.get(stage, 0)} for stage, state in states.items()]


def _sessions(view, step):
    """The author sessions of the parallel group that the running ``step`` is, as the page's ledger reads
    them from the group's workspaces (run_dashboard._groups): how many work now (``active``), have not
    started (``waiting``: for a free slot, or for the group to have made every workspace) and have ended
    (``ended``), of how many (``total``). None for another step, or while the ledger does not know the
    group."""
    if step is None or step.get("tool") != "run_parallel_agents" or step.get("state") != "active":
        return None
    groups = (((view.get("progress") or {}).get("ledger") or {}).get("groups")) or []
    group = next((item for item in groups if isinstance(item, dict) and item.get("id") == step.get("id")), None)
    states = [request.get("state") for request in (group or {}).get("requests") or [] if isinstance(request, dict)]
    if not states:
        return None
    return {"active": states.count("running"), "waiting": states.count("waiting"),
            "ended": len(states) - states.count("running") - states.count("waiting"), "total": len(states)}


MAX_WRITES = 20  # capability ids a single author call is said to write


def _writes(view):
    """What each single author call works on, by the call's operation id, as the page's ledger reads it from
    the job's plan (run_dashboard._call_writes): {operation id: [capability ids]}, for the call's step
    (``writes``). The function graph marks them while the call runs, as it marks what the authors of a
    parallel group write (see _authors). A step takes nothing from what a call says itself."""
    held = ((view.get("progress") or {}).get("ledger") or {}).get("writes")
    return {identifier: found for identifier, values in (held.items() if isinstance(held, dict) else ())
            if _enum(identifier) and isinstance(values, list)
            and (found := [value for value in values if isinstance(value, str)][:MAX_WRITES])}


def _authors(view):
    """The author sessions of each parallel group by the group's id, as the page's ledger reads its
    requests (run_dashboard._groups), for the group's step: one entry a request, in order, with the
    ``scope`` it names (None for a request by capabilities), its session's ``state`` (waiting, running,
    ended, unknown) and how its author ended (``status``); where the ledger says them, the
    ``capabilities`` it writes (ids), which the function graph marks. The page draws them one under
    the other: they work at the same time."""
    groups = (((view.get("progress") or {}).get("ledger") or {}).get("groups")) or []
    return {group["id"]: [{"scope": _enum(item.get("scope")), "state": _enum(item.get("state")) or "unknown",
                           "status": _enum(item.get("status")),
                           **({"capabilities": [value for value in item["capabilities"] if isinstance(value, str)][:20]}
                              if isinstance(item.get("capabilities"), list) and item["capabilities"] else {})}
                          for item in (group.get("requests") or [])[:20] if isinstance(item, dict)]
            for group in groups if isinstance(group, dict) and _enum(group.get("id"))}


MAX_DESIGNERS = 60


def _designers(view):
    """The designer sessions of the job's newest test design by that call's id, as the page's progress
    reads them from the sessions' own records (run_dashboard._design_sessions), for the design's step:
    one entry a session, by round and name, with the ``leaf`` it designs tests for (a capability id),
    its ``round`` and ``batch``, its ``state`` (running, ended, unknown) and how it ended
    (``status``). The sessions of a round work at the same time: the page draws them one under the
    other, as it draws a parallel group's authors."""
    found = ((view.get("progress") or {}).get("freeze") or {}).get("design_sessions")
    if not isinstance(found, dict) or not _enum(found.get("operation")):
        return {}
    rows = [{"leaf": item["leaf"], "round": _number(item.get("round")), "batch": _number(item.get("batch")) or 1,
             "state": _enum(item.get("state")) or "unknown", "status": _enum(item.get("status"))}
            for item in (found.get("sessions") or [])[-MAX_DESIGNERS:] if isinstance(item, dict) and isinstance(item.get("leaf"), str)]
    return {found["operation"]: rows} if rows else {}


def draft_flow(view, journal, config):
    """A pair's draft job as the page draws it beside its main job (it writes the first implementation
    while the main job freezes the contract; in parallel mode it then compares what it wrote with its
    own baseline and repairs it, its controller asked as in any job, until the main job seals:
    strategies.advice.planned): its tool calls as ``steps`` (job_steps: the newest MAX_STEPS, no worker
    launch and no round, whose calls say which round chose them), the path they took through the
    stages (``visits``: one lap, and one more each time it went back, to repair or to prepare again),
    the position of the call that runs (``focus``; None when none does) and what the job used
    (``used``: its controller ``rounds``, its ``author_calls``, its authors' ``author_tokens`` and its
    controller's ``controller_tokens``, both of which the main job's token count holds too; each None
    where its records do not say). ``view`` holds the draft job (``job``) and its
    progress (``progress``), as a run's view holds those of its job."""
    steps = [step for step in job_steps(view, journal, config) if step.get("kind") == "tool"][-MAX_STEPS:]
    visits = _visits(steps, {stage["id"]: index for index, stage in enumerate(catalog()["stages"])})
    running = [position for position, step in enumerate(steps) if step.get("state") == "active"]
    used = _used(view.get("progress") or {})
    return {"steps": steps, "visits": visits, "focus": running[-1] if running else None,
            "used": {key: used[key] for key in ("rounds", "author_calls", "author_tokens", "controller_tokens")}}


def _lanes(view, steps, focus, strategy, attended):
    """Each actor's state and its last step (a tool call is a step of whoever chose it, of the
    worker that runs it and of whoever does its work). ``active``: it is working now; ``attention``: the run
    waits for it (the owner); ``waiting``: it will go on once the active one ends; ``idle``: it
    took part and has nothing to do now; ``away``: the owner of a job nobody attends; ``pending``:
    it has not taken part yet; ``off``: it has no part in this run. While a parallel group runs, the
    author's lane counts its sessions (``sessions``, see _sessions): several authors at work at once."""
    job = view.get("job")
    ended = bool(job) and job.get("status") in JOB_ENDED
    position = focus.get("step")
    running = steps[position] if focus.get("actor") == "author" and isinstance(position, int) and 0 <= position < len(steps) else None
    sessions = _sessions(view, running)
    last, count = {}, {}
    for position, step in enumerate(steps):
        if step.get("state") == "queued":
            continue
        tool = step.get("kind") == "tool"
        for actor in {step.get("actor"), step.get("by") if tool else None, "worker" if tool else None} - {None}:
            last[actor] = position
            count[actor] = count.get(actor, 0) + (actor in {step.get("actor"), "worker"} or not tool)
    lanes = []
    for actor in ACTOR_IDS:
        state = "idle" if actor in last else "off" if ended else "pending"
        if actor == focus.get("actor"):
            state = "attention" if focus["state"] == "attention" else "active" if focus["state"] == "active" else state
        elif not ended and job and focus["state"] == "active":
            decides = "controller" if strategy == "controller" else "policy"
            if actor == decides and focus.get("actor") != decides:
                state = "waiting"  # it chose the call that runs and is asked again when that ends
            if actor == "worker" and focus.get("actor") not in {"worker", None}:
                state = "waiting"
        if actor == "owner" and state == "idle" and job and not ended and not attended:
            state = "away"  # nobody attends the job: a question is recorded and the job goes on
        if actor == "controller" and strategy not in {None, "controller"}:
            state = "off"  # a fixed job asks no agent
        if actor == "policy" and strategy == "controller" and actor not in last:
            state = "off"  # the agent chose every step so far
        lanes.append({"actor": actor, "state": state, "steps": count.get(actor, 0), "last": last.get(actor),
                      **({"sessions": sessions} if actor == "author" and state == "active" and sessions else {})})
    return lanes


def _path(focus, steps):
    """The hand-over in flight: the actors work passes through right now, from the one that handed
    it over to the one that has it. ``down``: a call (who chose it, the worker that runs it, who
    does its work; before the job, the owner's request to the host agent). ``up``: the run waits
    for its owner (the host agent's review before the job exists, the job's worker after). No
    direction: one actor works by itself (a controller choosing), or nothing is in flight."""
    state, actor = focus.get("state"), focus.get("actor")
    position = focus.get("step")
    step = steps[position] if isinstance(position, int) and 0 <= position < len(steps) else None
    if state == "attention":
        return {"direction": "up", "actors": ["host" if focus.get("what") == "submit" else "worker", "owner"]}
    if actor is None or state not in {"active", "waiting"}:
        return {"direction": None, "actors": []}
    chain = [actor]
    if state == "active" and step is not None and step.get("kind") == "tool":
        chain = [step.get("by"), "worker", actor]
    elif state == "active" and actor == "host":
        chain = ["owner", "host"]
    chain = [name for index, name in enumerate(chain) if name and name not in chain[:index]]
    return {"direction": "down" if len(chain) > 1 else None, "actors": chain}


def _milestones(view):
    """How far the run is, whatever order it takes: each is reached or not."""
    job, progress = view.get("job"), view.get("progress") or {}
    recorded = view.get("stages") or {}
    freeze, counters, ledger = progress.get("freeze") or {}, progress.get("counters") or {}, progress.get("ledger") or {}
    attempts, candidates = progress.get("attempts") or [], ledger.get("candidates") or []
    status = job.get("status") if job else None
    saved = bool(candidates) or any(attempt.get("head") for attempt in attempts)
    accepted = (any(candidate.get("accepted") is True for candidate in candidates) or counters.get("accepted_attempt") is not None
                or any((attempt.get("decision") or {}).get("behavior_accepted") for attempt in attempts))
    delivered = status in {"succeeded", "completed_with_gaps", "delivered_with_failures"}
    return [
        {"id": "mapped", "title": "Repository mapped", "reached": (recorded.get("discover") or {}).get("status") == "done" or bool(job)},
        {"id": "submitted", "title": "Scope submitted", "reached": bool(job)},
        {"id": "sealed", "title": "Contract sealed", "reached": freeze.get("checkpoint") is not None},
        {"id": "candidate", "title": "First candidate", "reached": saved},
        {"id": "accepted", "title": "Behavior accepted", "reached": accepted},
        {"id": "delivered", "title": "Delivered", "reached": delivered,
         "state": {"succeeded": "done", "completed_with_gaps": "gap", "delivered_with_failures": "failed",
                   "failed": "failed", "cancelled": "stopped"}.get(status)},
    ]


def _groups(steps):
    """The parallel groups (run_parallel_agents) among ``steps`` that ran, as the controller's context counts
    them (controller._parallel): every call that started, in any session and by any caller, but none
    that was blocked, invalid, skipped or not triggered; (how many, how many of them speculated)."""
    from .strategies.controller import UNRUN
    ran = [step for step in steps if step.get("kind") == "tool" and step.get("tool") == "run_parallel_agents"
           and step.get("state") != "queued" and step.get("status") not in UNRUN]
    return len(ran), sum((step.get("detail") or {}).get("group") == "speculate" for step in ran)


# The concurrency settings parallel mode widens where its owner left them unset (execution.WIDENED), as the
# page names them: where each is in the job's configuration.
CONCURRENCY = (("max_workers", "check_validation", "max_workers"), ("check_workers", "check_executor", "workers"))


def _parallel(config, groups):
    """A controller job's parallel mode while its owner switched it on (job_tools.parallel_mode), as its
    controller's context shows it (controller._parallel): the owner's settings (max_agents, speculation,
    widen) and the groups that ran (``groups``, ``speculate_groups``); and the concurrency settings the
    job's configuration holds (``concurrency``), which with widen are the wider ones where its owner set
    none (execution.WIDENED): the knockouts at once (max_workers) and the checks at once
    (check_workers). A setting the configuration does not hold is left out: it is the default of
    its own module. None while the mode is off."""
    from .job_tools import parallel_mode
    mode = parallel_mode(config or {})
    if not mode:
        return None
    concurrency = {}
    for name, section, key in CONCURRENCY:
        value = _number((config.get(section) if isinstance(config.get(section), dict) else {}).get(key))
        if value is not None:
            concurrency[name] = value
    return {**{key: mode.get(key) for key in ("max_agents", "speculation") if _number(mode.get(key)) is not None},
            "widen": mode.get("widen") is True, "groups": groups[0], "speculate_groups": groups[1], "concurrency": concurrency}


def _layering(config, groups):
    """What a controller job with the parallel mode off wrote a first implementation of several scopes
    with, once a group of authors ran for one of its layers (job_tools.layering): how many authors a
    layer runs at once and the groups that ran. None with the mode on (its own row says it,
    _parallel), for a fixed job, and while no group ran."""
    from .job_tools import layering, parallel_mode
    settings = layering(config or {})
    if not settings or parallel_mode(config or {}) or not groups[0]:
        return None
    return {**({"max_agents": settings["max_agents"]} if _number(settings.get("max_agents")) is not None else {}),
            "groups": groups[0]}


def _used(progress):
    """What a job used, as its progress says (None where it does not say): its controller ``rounds``,
    its ``author_calls``, the tokens its authors reported (``author_tokens``) and its controller's
    (``controller_tokens``), and ``tokens``, their sum as the owner's limit counts it
    (execution._tokens_used): for the main job of a pair with what its draft job's authors and
    controller reported (``draft_author_tokens`` and ``draft_controller_tokens`` in its counters),
    imported or not."""
    counters, strategy = progress.get("counters") or {}, progress.get("strategy") or {}
    authors, controller = _number(counters.get("author_tokens")), _number(strategy.get("tokens"))
    counted = [value for value in (controller, authors, _number(counters.get("draft_author_tokens")),
                                   _number(counters.get("draft_controller_tokens"))) if value is not None]
    return {"rounds": _number(strategy.get("rounds")), "author_calls": _number(counters.get("author_attempts")),
            "author_tokens": authors, "controller_tokens": controller, "tokens": sum(counted) or None}


def _budgets(view, steps, config=None, groups=(0, 0)):
    """What the run has used of what its owner allows (None: no limit, or not known).

    A controller job's also say what its controller's context says of them (controller._spare):
    the author calls and the optimization rounds the owner's limits still allow (``left``, where
    the limit is known; no optimization round while one could only be for size,
    advice.size_only); and while its owner's parallel mode is on, its settings, the groups that ran (``groups``: see _groups) and the job's
    concurrency settings (``parallel``, see _parallel)."""
    progress, config = view.get("progress") or {}, config or {}
    limits, counters, strategy = progress.get("limits") or {}, progress.get("counters") or {}, progress.get("strategy") or {}
    used = _used(progress)
    budgets = {"rounds": {"used": used["rounds"], "limit": _number(strategy.get("max_rounds"))},
               "author_calls": {"used": used["author_calls"], "limit": _number(limits.get("max_attempts"))},
               "tokens": {"used": used["tokens"], "limit": _number(limits.get("max_total_tokens"))},
               "seconds": {"limit": _number(limits.get("job_timeout")), "deadline_epoch": _number(limits.get("deadline_epoch"))},
               "tool_calls": sum(1 for step in steps if step.get("kind") == "tool" and step.get("state") != "queued")}
    if strategy.get("name") != "controller":
        return budgets
    calls = budgets["author_calls"]
    if calls["limit"] is not None:
        calls["left"] = max(0, calls["limit"] - (calls["used"] or 0))
    allowed = _number(limits.get("max_optimization_attempts"))
    if allowed is not None:
        used = _number(counters.get("optimization_attempts")) or 0
        # None is left while an optimization could only be for size, as the context says then (controller._spare):
        # the rule, on what the page's own view says of the job (the limit, the repairs).
        from .strategies import advice
        rule = {"max_optimization_attempts": allowed}
        spent = {"performance_repair_attempts": _number(counters.get("performance_repair_attempts")) or 0}
        held = bool(advice.size_only(rule, spent))
        left = 0 if held else max(0, allowed - used)
        # Where the rule leaves none though the limit is not used up, the page says why ("0 of 2 · 0 left" read as
        # a contradiction on a real run's page): none is made for size alone.
        budgets["optimizations"] = {"used": used, "limit": allowed, "left": left,
                                    **({"withheld": "size_only"} if held and allowed > used else {})}
    parallel = _parallel(config, groups)
    if parallel:
        budgets["parallel"] = parallel
    layers = _layering(config, groups)
    if layers:
        budgets["layers"] = layers
    return budgets


def build(view, journal=None, config=None):
    """The flow of the run ``view`` describes (run_dashboard.run_view, with its stage model), from
    the job's journal entries and configuration when it has a job."""
    journal, config = journal or [], config or {}
    strategy = (config.get("strategy") or {}).get("name", "fixed") if view.get("job") else None
    steps = [step for provider in PROVIDERS for step in provider(view, journal, config)]
    stage_ids = [stage["id"] for stage in catalog((view.get("model") or {}).get("stages"))["stages"]]
    order = {stage: index for index, stage in enumerate(stage_ids)}
    visits = _visits(steps, order)
    focus = _focus(view, steps, visits)
    groups = _groups(steps)  # of every step, also those left out below
    omitted = max(0, len(steps) - MAX_STEPS)
    if omitted:
        # The page gets the newest steps; positions in visits, focus and lanes move with them.
        steps = steps[omitted:]
        shift = lambda value: None if value is None or value < omitted else value - omitted
        for visit in visits:
            visit["steps"] = [position - omitted for position in visit["steps"] if position >= omitted]
        if "step" in focus:
            focus["step"] = shift(focus["step"])
    # Whether a question asked with wait pauses the job for its owner (job_tools.manage.attended).
    attended = (config.get("strategy") or {}).get("owner_attends") is not False
    lanes = _lanes(view, steps, focus, strategy, attended)
    hidden = max(0, len(visits) - MAX_VISITS)
    for position, step in enumerate(steps):
        step["n"] = position + omitted
        if step.get("visit") is not None:
            step["visit"] -= hidden
            if step["visit"] < 0:
                step["visit"] = None
    return {"schema_version": SCHEMA_VERSION, "strategy": strategy, "steps": steps, "omitted_steps": omitted,
            "visits": visits[hidden:], "omitted_visits": hidden, "laps": (visits[-1]["lap"] + 1) if visits else 0,
            "stages": _stage_states(view, visits, focus, order), "focus": focus, "lanes": lanes,
            "path": _path(focus, steps), "milestones": _milestones(view), "budgets": _budgets(view, steps, config, groups)}
