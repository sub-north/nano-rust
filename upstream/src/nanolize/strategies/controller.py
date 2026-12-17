# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller strategy (the default): a source-free agent drives the job with batches of tool calls.

Each round the agent reads this job's context (every tool with what blocks it now, the
results of its previous calls, the repair policy's advice, the state head, the contract, the
cross-round issue handoff and its budget) and answers with a batch of job tool calls. The calls
run one at a time through the registry like any caller's, so every tool keeps its stage's
behavior and its requirements: a blocked call that changes the job ends the batch and its reason
reaches the next round (a refused call that only reads or communicates does not end it). The
agent decides every step, delivery included: no repair policy gates a tool. While its owner's
parallel mode is on, the round's prompt also holds the guide's paragraphs on that mode (_prompt).

An answer that validation refuses before any call of it ran (its first call is invalid, or it has
not the answer's form) is corrected once in the same round: the agent reads what was wrong and
answers again, and the round's record keeps both answers' usage (consult).

When the agent is unavailable, answers invalid calls or is out of budget, the job takes the
step of the repair policy's advice instead (strategies.advice.step: plugin's policy on the
job's ledger, which selects before it delivers, read again once the round has ended), so a job
always progresses; only a delivered
job or a stop the policy declares ends the loop without asking, and a stop the agent may override
(an unusable original baseline, a comparison that saw frozen inputs change, no author call left
while something may still be delivered) ends it only when the agent does not answer, after the
calls its batch still has. Where a resume would ask the agent again, the first two pause the job
for its owner instead of failing it (_unanswered). After ``max_failures``
unusable rounds in a row (see _unusable), and under a ``total_tokens`` budget after one round
whose usage is unknown, the session follows the advice; a resumed job asks again rather than
finishing an old batch.

A call may carry a request id (job_tools.recorded: a request the journal holds runs no second
time) and run in the background (job_tools.background): the batch goes on beside such a call,
and once the agent has had a round while it runs, the job waits for it instead of asking again.

A call may run only after an earlier call of its answer ended with one of the outcome words it
names (when), and its parameters may name a field of an earlier call's result ("$N.field"), which
is put in before it runs (see _walk). A call whose condition is not met gets the receipt
not_triggered and the batch goes on; after a call that changes the job failed, the calls without
a condition are skipped and those with one are still judged.

An answer may delegate to the mainline (follow: a stage it may go up to, and at most so many
steps): once its calls all have their line, the job takes advice.step without asking the agent
until a stop condition holds (see _stopped), and only then asks again. A repair is such a stop: it
is the agent's decision, unless its answer chose that the delegation takes the job's first behavior
repair (follow.repair, see _first_repair). A batch that did not run to
its end (a call that changes the job failed, or a call was invalid: _cut_short) takes no step, as a
later call without a condition would not run. Those steps are the controller's calls of that round
(ref {"round": n, "follow": k}); they are no rounds of their own. An answer may hold no call when it
delegates.

The agent sees every job tool but those whose answers its round already holds (HIDDEN_TOOLS: the
state and history queries, whose answers are its context and its workspace's files, and tools
whose results others now return).
A call of a hidden tool, or one that names what the tools table leaves out of a tool (HIDDEN,
HIDDEN_ROLES), is invalid, with where to look or what to do instead (parse). Its owner still
calls every tool, through the same registry.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from .. import execution as ex
from .. import pair, rewrite
from ..job_tools import (INTERRUPTED, OWNER, REQUEST_ID, REQUEST_ID_SCHEMA, _append, _now, context_providers, lookup,
                         offered, operation_id, parallel_mode, read_journal, read_state, recorded, starts, tools)
from ..job_tools import background as operations, freeze, history, ledger
from ..job_tools.manage import attended
from ..repair_policy import behavior_repair_limit, behavior_repairs_left
from . import Step, Stop, advice

CALLER = "strategy:controller"
# Parallel mode (controller-tools-design 16.3), off unless its owner switches it on. max_agents: the author calls
# of one parallel group that run at once, which while it is on replaces max_parallel_agents as the limit of
# run_workspace_agents too (job_tools.workspaces.authors_at_once); speculation: the most versions one speculate
# group may try; widen: the concurrency settings the owner left unset take wider defaults (execution.WIDENED);
# layers: the mainline writes a first implementation by dependency layer, as without the mode, and not in the one
# group or two that end sooner (advice._waves). max_agents was 4 while a group was a layer, seldom of four scopes.
PARALLEL = {"enabled": False, "max_agents": 8, "speculation": 2, "widen": True, "layers": False}
PARALLEL_RANGES = {"max_agents": (2, 8), "speculation": (1, 4)}
DEFAULTS = {"max_rounds": 100, "max_failures": 3, "run_timeout": 900.0, "total_seconds": None, "total_tokens": None,
            "max_parallel_agents": 2, "owner_attends": False, "evidence_reuse": True,
            "parallel": PARALLEL}
MAX_CALLS = 24  # calls in one answer
MAX_PROMPT = 1024 * 1024  # bytes; a larger context is not sent (the round takes the advised step)
SKIPPED = "The batch ended before this call ran"
NO_CANDIDATE = ("The batch ended before this call ran: the output of an earlier call of it (an author call, or the "
                "save of a candidate) was rejected, so what this call was chosen for does not exist")
SAVES = ("save_candidate", "restore_candidate", "merge_candidate_parts", "select_candidate")  # each makes a candidate
NOT_TRIGGERED = "Its condition was not met: call {call} ended {word}, and it runs only after {outcomes}"
UNRESOLVED = "A reference could not be resolved, so nothing ran: {problem}"
# "$N.field" in a call's parameters: the field of the result of call N of the same answer (_resolve).
REFERENCE = re.compile(r"\$([0-9]+)\.([A-Za-z_][A-Za-z0-9_]*)")
# The result fields a later call of the same answer may name, by the tool that returns them: ids a later call takes
# (a candidate, a workspace, an artifact as evidence, a request, a question). parse
# checks a reference as the string it is, so only a field a string parameter takes can be named (not a list or a flag;
# not run_agent's attempt either, a number no parameter takes: the owner's decision 63). Only tools the controller may
# call are here.
# run_parallel_agents' candidate_id is a split's merged candidate: a speculate group returns its versions as
# candidates instead, so parse refuses a reference to one's candidate_id (SPECULATED).
REFERABLE = {**dict.fromkeys((*SAVES, "save_workspace_candidate", "run_parallel_agents"), ("candidate_id",)),
             "create_implementation_workspace": ("workspace_id",),
             **dict.fromkeys(("compare_behavior", "run_checks", "check_installation", "capture_baseline"),
                             ("artifact",)),
             **dict.fromkeys(("request_revision", "request_clarification"), ("request_id",)),
             "record_unknown": ("unknown_id",)}
# Why parse refuses "$N.candidate_id" when call N is a speculate group (decision 64): it never returns one, so the call
# would only be skipped after the group ran; its versions are named in a later round, from its result.
SPECULATED = ("call {number} (run_parallel_agents) is a speculate group, which returns no candidate_id: its versions "
              "are its result's candidates, so restore the one to try (restore_candidate) in a later round")
# The stages of the mainline, in its order: the stage tags of the tools (job_tools.Tool.stage).
STAGES = ("freeze", "rewrite", "verify", "deliver")
FOLLOW_STEPS, MAX_FOLLOW = 10, 20  # a delegation's steps when its answer names none, and at most
# The advice's actions a delegation stops before, so that the controller decides them: a repair (also
# one for performance, in a job that judges it), an optimization, a restore, a fail and a pause; and
# a delivery unless the delegation goes up to it. One of them a delegation takes when its answer chose so
# (follow.repair): the job's first behavior repair (_first_repair).
DECISIONS = frozenset({"behavior_repair", "delivery_repair", "performance_repair", "task_optimization", "restore",
                       "restore_best", "fail", "pause"})
FOLLOWING = object()  # consult: the answer delegates to the mainline and holds no call
# repair may be left out: the schema a runner is handed requires it and takes null there (effort_runner.given),
# which reads as left out (effort_runner.answered), so an answer from before the property still stands.
FOLLOW = {"type": ["object", "null"], "additionalProperties": False, "required": ["until", "max_steps"],
          "properties": {"until": {"type": "string", "enum": list(STAGES)},
                         "max_steps": {"type": ["integer", "null"], "minimum": 1, "maximum": MAX_FOLLOW},
                         "repair": {"type": "boolean"}}}
CONDITION = {"type": ["object", "null"], "additionalProperties": False, "required": ["call", "outcome"],
             "properties": {"call": {"type": "integer", "minimum": 1},
                            "outcome": {"type": "array", "minItems": 1, "maxItems": 10,
                                        "items": {"type": "string", "maxLength": 60}}}}
UNASKED = {"usage": {"total_tokens": 0, "cached_input_tokens": 0}}  # the receipt of a round that ran no agent
# Neutral tools that still move the job: parallel authors spend attempts, a workspace has to exist
# before a later round can name its id, and a workspace's saved drafts are a candidate to restore.
# Every other neutral tool only reads or communicates (_changes).
PROGRESS = {"run_workspace_agents", "create_implementation_workspace", "save_workspace_candidate"}
# What the tools table leaves out of a tool for the controller: the fixed strategy's options, which a
# controller job refuses (an author call counted after it ends, the repair policy's decision adopted
# as is). A call that names one is invalid (parse; decision 29), with the reason CONCEALED gives.
# HIDDEN_ROLES are the roles of an author call left out the same way: none now. The reviewer role
# was one while no tool returned its report; the call's result now carries it (review, see
# reviewer_report), so the controller sees the role and may call it.
HIDDEN = {"run_agent": ("charge",), "evaluate_acceptance": ("adopt",), "deliver": ("adopt",)}
HIDDEN_ROLES = ()
ROLE_PARAMS = {"run_agent": "role", "run_workspace_agents": "requests"}  # the parameter that holds an author call's role
CONCEALED = {"charge": "the fixed pipeline's (an author call counted when it ends): a controller job's author call is "
                       "counted before it starts, so leave charge out",
             "adopt": "the fixed pipeline's (the repair policy's decision taken as it is): a controller job decides "
                      "itself, so leave adopt out"}
# The registry's tools a controller does not see (plan S8), each with where the same is now: in the
# round's context and its workspace's files, or in another tool's result. A call of one is invalid, with these words
# (parse). The registry, the CLI and MCP, the fixed strategy, the advice and the owner keep every tool.
HIDDEN_TOOLS = {
    "get_run_state": "the round's context holds what it returns (job, head, artifact_index, operations, unknowns and "
                     "clarifications)",
    "get_operation_status": "history.jsonl has every operation with its parameters, status and result (a running or "
                            "interrupted one too), and the context's operations and last_results index them",
    "get_operation_history": "history.jsonl lists every operation in order with its parameters and result, and the "
                             "context's operations index them",
    "get_feedback_history": "issues.jsonl lists every issue with all its observations, and the context's handoff and "
                            "repair_history summarize them",
    "get_workspace_status": "the context's workspaces shows each workspace with its latest calls, and history.jsonl "
                            "every call made in one",
    "measure_code": "compare_behavior's result says the size it measured (size: total and target tokens, status)",
    "audit_coverage": "capture_baseline's result says whether the original baseline is a usable oracle and why not "
                      "(usable, problems, leaves_without_valid_test, knockouts_not_evaluated), and seal_contract's "
                      "the caps certain then (caps, also in the context)",
    "evaluate_acceptance": "the context's acceptance lists each gap (failed, closable), why (not_criteria, "
                           "known_unstable, baseline problems) and whether best_reachable would deliver; "
                           "deliver(reason, require) returns the gaps, changing nothing, while it falls short",
    "run_benchmark": "run_checks(check_names, timing=true) runs the checks it names and gives each one's seconds",
    # The two steps of a pair (nanolize.pair) are the mainline's own, taken before any round is held.
    "import_draft": "the main job of a pair imports its draft job's first implementation by itself, once, before any "
                    "round; history.jsonl has the import and the context's candidates the candidate it made",
    "finish_draft": "only the draft job of a pair ends this way, and its mainline does that by itself (a draft job "
                    "holds rounds only in parallel mode, where the tool is in its table)",
}
NOT_IN_A_DRAFT = ("this is the draft job of a pair, which delivers nothing: its main job imports the current candidate, "
                  "verifies it and delivers; finish_draft ends this job and hands the candidate over")
# And compare_performance, which a job with performance acceptance has: only a main job's test design freezes benchmarks.
NOT_MEASURED_IN_A_DRAFT = ("this is the draft job of a pair, which froze no performance benchmarks, so nothing can be "
                           "measured here: its main job measures the candidate it imports against its own contract")
# The questions to an owner, which a job its owner does not attend only records (job_tools.manage.attended).
ASKING = ("request_clarification", "request_revision")
UNATTENDED = ("Nobody attends this job (job.owner_attends is false): the question or request is only recorded, the "
              "job does not wait, and no answer will come.")
# What the tools table says of run_checks in a job whose owner configured no delivery check: called without
# check_names it has nothing to run. A controller that could not tell planned it before every delivery.
NO_DELIVERY_CHECKS = ("The owner configured no delivery check (job.delivery_checks is 0): without check_names this "
                      "tool has nothing to run and returns not_run (not_configured), and no delivery waits for it. "
                      "With check_names it still runs the contract's checks it names.")
MIN_SECONDS = 30.0  # a round needs at least this long, within its budget and the job's time
RESULTS, PREVIOUS = 40, 5  # previous results and rounds in the context
INSTRUCTION = 200  # the characters of an author call's instruction text that a round's context keeps (_brief)
INDEXED, INDEX_STEP = 300, 100  # the context's indexes hold at most INDEXED of the newest entries, dropped INDEX_STEP at a time
# The context's parts in the order they are written: what never changes in a job first, then what only
# grows, then what changes every round. A model service caches a prompt by its unchanged beginning, so
# the guide, the tool table and the indexes are then read from the cache instead of being paid again.
STABLE_FIRST = ("schema_version", "files", "tools", "scopes", "contract", "artifact_index", "operations")
CONSULTED = {"applied", "invalid", "unavailable"}  # outcomes of rounds that ran the agent
# Why a round left the step to the advice where a resume asks the agent again: no usable answer, or this
# session asks no more (max_failures, unknown usage under total_tokens; admission). Not budget_exhausted.
UNANSWERED = {"invalid", "unavailable", "disabled", "usage_unknown"}
# Why no round is held at all, by rule (admission): no full comparison has returned yet, or the job is a
# pair's draft job. A stop the agent could override then waits for the job's owner (_unanswered).
MAINLINE = {"before_first_comparison", "draft_job"}
# The mainline's steps a round is held before, ahead of the first comparison, while the owner's parallel
# mode is on (admission): the author calls of the first implementation, whose cut is the agent's decision.
PLANNED = ("run_agent", "run_parallel_agents")
RAN = {"ok", "running"}  # a chosen call that ran, or runs in the background
UNRUN = {"blocked", "invalid", "skipped", "not_triggered"}  # the statuses of a call that never started


ROUNDS_PER_HOUR, MAX_ROUNDS = 20, 1000  # an unnamed max_rounds follows the job's time limit, within these
CORRECTION = "correction"  # a round's second run directory, beside "run": the answer that corrects a refused one
REASON_KEPT = 1000  # characters of an answer's reason that a round's record keeps (answer_schema)


def default_rounds(job_timeout):
    """The rounds a job of ``job_timeout`` seconds gets when its owner names none: ROUNDS_PER_HOUR for
    each hour of its limit, never fewer than DEFAULTS' and at most MAX_ROUNDS. A job given a day
    is not out of rounds after a hundred."""
    return max(DEFAULTS["max_rounds"], min(MAX_ROUNDS, math.ceil(ROUNDS_PER_HOUR * job_timeout / 3600)))


def normalize_policy(value, job_runner=("codex",), job_timeout=None):
    """The owner's controller budget and runner; unknown keys are refused. ``job_timeout`` (the
    job's time limit in seconds) sizes max_rounds when the owner names none (default_rounds).
    ``owner_attends`` false (the default: most jobs are launched by an agent and watched by nobody)
    says nobody will answer a question while the job runs: the job never pauses to wait for an
    answer (job_tools.manage.request_clarification). An owner who will answer says true. The
    returned settings always hold the value, so a job stores what it was started with.
    ``evidence_reuse`` (true by default) lets evidence of the same code count across candidates
    (job_tools.ledger.current); false keeps each observation to exactly the binding it was made
    under. ``freeze_reserve``, which earlier builds had, is accepted and dropped: no test design is
    refused for the time a job has left any more, so a policy file that still names it starts a job.
    ``parallel`` (PARALLEL: enabled false, max_agents 2 to 8, speculation 1 to 4, widen, layers) is parallel
    mode; its settings are validated like the others, and only a mode switched on is kept, complete:
    a job whose owner left it off keeps the configuration and the context it always had
    (job_tools.parallel_mode reads it)."""
    value = dict(value or {})
    value.pop("freeze_reserve", None)
    unknown = set(value) - set(DEFAULTS) - {"runner_argv"}
    if unknown:
        raise ValueError("Unknown controller_policy settings: " + ", ".join(sorted(unknown)))
    settings = {**DEFAULTS, **value}
    mode = settings.pop("parallel")
    if not isinstance(mode, dict):
        raise ValueError("controller_policy parallel must be an object with " + ", ".join(PARALLEL))
    unknown = set(mode) - set(PARALLEL)
    if unknown:
        raise ValueError("Unknown controller_policy parallel settings: " + ", ".join(sorted(unknown)))
    mode = {**PARALLEL, **mode}
    for key in ("enabled", "widen", "layers"):
        if type(mode[key]) is not bool:
            raise ValueError("controller_policy parallel." + key + " must be true or false")
    for key, (low, high) in PARALLEL_RANGES.items():
        if type(mode[key]) is not int or not low <= mode[key] <= high:
            raise ValueError("controller_policy parallel." + key + " must be an integer from " + str(low) + " to "
                             + str(high))
    if mode["enabled"]:
        settings["parallel"] = mode
    if "max_rounds" not in value and job_timeout is not None:
        settings["max_rounds"] = default_rounds(job_timeout)
    for key, low, high in (("max_rounds", 1, MAX_ROUNDS), ("max_failures", 1, 50), ("max_parallel_agents", 1, 8)):
        if type(settings[key]) is not int or not low <= settings[key] <= high:
            raise ValueError("controller_policy " + key + " must be an integer from " + str(low) + " to " + str(high))
    for key in ("run_timeout", "total_seconds"):
        number = settings[key]
        if number is None and key == "total_seconds":
            continue
        if type(number) not in {int, float} or not math.isfinite(number) or not MIN_SECONDS <= number <= 604800:
            raise ValueError("controller_policy " + key + " must be a number of seconds from "
                             + str(int(MIN_SECONDS)) + " up to one week")
        settings[key] = float(number)
    for key in ("owner_attends", "evidence_reuse"):
        if type(settings[key]) is not bool:
            raise ValueError("controller_policy " + key + " must be true or false")
    tokens = settings["total_tokens"]
    if tokens is not None and (type(tokens) is not int or not 1 <= tokens <= 10 ** 10):
        raise ValueError("controller_policy total_tokens must be null or an integer from 1 to 10000000000")
    argv = settings.get("runner_argv")
    if argv is None and Path(job_runner[0]).name != "codex":
        raise ValueError("The controller strategy needs controller_policy.runner_argv when the job's runner is not "
                         "codex; choose strategy fixed to run the fixed pipeline")
    if argv is not None:
        from ..effort_runner import normalize_runner_config
        settings["runner_argv"] = normalize_runner_config({"runner_argv": argv})["runner_argv"]
    return settings


def _choice(step):
    """Whether the agent may choose instead of the advice's ``step``: never instead of a terminal
    result (the job was delivered, or a stop), except a stop the agent may override (see
    advice.step: an original baseline that is no usable oracle, a comparison that saw frozen inputs change,
    no author call left while something may still be delivered), which is only what happens when
    the agent does not answer."""
    return isinstance(step, Step) or isinstance(step, Stop) and step.overridable


def _named(step):
    """The default step as the agent's context and the round's record name it; a stop by its kind
    only (its message may name checks, which the agent sees by alias only)."""
    if isinstance(step, Step):
        return {"tool": step.tool, "params": step.params}
    return {"stop": type(step.error).__name__}


def peek(state):
    """The next step without asking the agent and without writing anything: a terminal result (the
    job was delivered, or a stop the policy declares that the agent may not override, see _choice),
    else the call of this session's batch that runs next (_pending: the calls before it whose
    condition is not met, or that are skipped, get their receipts only when the job takes a step),
    else the step of a delegation that goes on (as advised: the worker may capture the baseline
    first, see advice.taken), else the advice's step; before any of them that observes the
    candidate or delivers it, its preparation that waited for that (advice.ready)."""
    default, action = advice.mainline(state)
    if not _open(state, default) or advice.owed(state, default):
        return advice.ready(state, default)
    return advice.ready(state, _pending(state) or _followed(state, default, action, take=False) or default)


def _open(state, step):
    """Whether the mainline's ``step`` is open to the agent's choice now (_choice), and to the calls
    its batch still holds: not a step the mainline takes whatever was chosen (advice.forced: the end
    of a draft job, which its main job's seal brings about while a batch of repairs may be under way,
    and after that seal the restore the advice decides before the end)."""
    return _choice(step) and not advice.forced(state, step)


def next_step(state):
    """The job's next step. Whichever step was chosen (a call of the agent's batch, a step of its
    delegation, the mainline's own), where it observes the candidate or delivers it while the
    candidate's preparation waited for that (advice.ready), the preparation is the step: the program's own, as
    the one made right after a save (advice.owed), and what was chosen is chosen again after it."""
    chosen = _next(state)
    if isinstance(chosen, Step) and chosen.tool in advice.AWAITED:
        return advice.ready(read_state(state.config), chosen)  # read anew: a round may have passed since
    return chosen


def _next(state, settled=False):
    """next_step. ``settled``: a call of the batch that the journal shows running counts as ended
    without a result (_walk), once no background operation of this process runs it any more."""
    default, action = advice.mainline(state)
    if advice.owed(state, default):
        # The candidate's preparation a save left owed: the program's step, before the next call of a batch
        # or a delegation. Neither ends for it: it has no place in them, and they go on with the step after.
        return default
    batch = _batch(state) if _open(state, default) else None
    if batch is not None:
        receipts, chosen, waits = _walk(state, batch, settled)
        if receipts:  # the calls before the next one that do not run: journaled first, in order (_pending writes none)
            for index, call, status, reason in receipts:
                _receipt(state, batch["round"], index, call, status, reason)
            return _next(read_state(state.config))
        if waits:
            # Its condition or a reference reads a call still running in the background: wait for it to
            # end (serving the owner meanwhile, as the worker does before a call that changes the job).
            busy = operations.busy(state.job_dir)
            if busy:
                _await(state.config)
            return _next(read_state(state.config), settled=not busy)
        if chosen is not None:
            # A call named by a request id the journal already holds gets a receipt instead (_runnable).
            return chosen if _runnable(state, chosen) else _next(read_state(state.config))
    chosen = default
    if _settle(state):  # the batch is over: every call of it now has a receipt
        state = read_state(state.config)
    if not _open(state, chosen) or _waiting(state):
        return chosen
    followed = _followed(state, chosen, action)
    if followed is not None:  # the batch's answer delegated to the mainline, and no stop condition holds
        return followed
    prepared = advice.ready(state, chosen)
    if prepared is not chosen:
        # The mainline's own step observes a candidate whose preparation waited for that: the preparation
        # comes before the round, as the one made right after a save does, so the agent decides with its
        # result in view and no second round is held for the same step.
        return prepared
    first = consult(state, chosen)
    if first is None:
        # The step the advice gives the job as the round left it: the round's own tokens (or those of
        # one a stop interrupted, now metered) may have spent the owner's limit, or the author time run
        # out while it ran (up to run_timeout), and an author call advised before would then be refused.
        # The agent had its round: a stop it may override is what happens now. Without a new decision
        # line nothing ran, and the advice stands.
        after = read_state(state.config)
        if len(after.decisions) != len(state.decisions):
            chosen = advice.step(after)
        return _unanswered(after, advice.taken(after, chosen))
    if first is FOLLOWING:  # an answer without calls: its delegation starts
        return _next(read_state(state.config))
    return first if _runnable(state, first) else _next(read_state(state.config))


def _followed(state, default, action, take=True):
    """The step of this session's delegation, when its latest answer delegated to the mainline
    (follow) and no stop condition holds (_stopped): ``default``, the mainline's step (advice.step,
    which follows the advice's ``action``), as the worker takes it (advice.taken; as advised when
    ``take`` is false, for peek, which fingerprints nothing), with caller CALLER and ref
    {"round": the answer's round, "follow": k} for its k-th step. A delivery requires best_reachable:
    one that would leave a gap a tool can still close is blocked, and the controller is asked.
    None otherwise."""
    latest = _delegation(state)
    if latest is None or _stopped(state, latest, default, action):
        return None
    step = advice.taken(state, default) if take else default
    params = {**step.params, "require": "best_reachable"} if step.tool == "deliver" else step.params
    number = latest["result"]["round"]
    return Step(step.tool, params, caller=CALLER, ref={"round": number, "follow": len(_delegated(state, number)) + 1})


def _delegation(state):
    """This session's latest decision line when it is an answer that delegated to the mainline
    (applied, with follow), else None. A resumed job asks again rather than finishing a delegation."""
    latest = next((entry for entry in reversed(state.decisions) if entry.get("session") == state.session), None)
    if latest is None or latest.get("outcome") != "applied" or not (latest.get("result") or {}).get("follow"):
        return None
    return latest


def _delegated(state, number):
    """The steps the delegation of round ``number`` took, in order (their ref names the round and follow)."""
    return [op for op in state.history if (op.get("ref") or {}).get("round") == number and "follow" in op["ref"]]


def _stopped(state, latest, default, action):
    """Why the delegation of the decision line ``latest`` takes no further step now, or None while it
    goes on (controller-tools-design 4.5): its batch did not run to its end (_cut_short: it takes
    none, the owner's decision 62); the owner acted since the answer (an authorization, or a call of
    theirs that is no query); it took max_steps steps; its last step was refused or had its output
    rejected, or ended with an outcome the mainline does not go on from (advice.normal); the mainline
    stops or the job is delivered (``default`` is no Step); the mainline's next step is of a stage
    after until; or it is a decision of the advice (``action`` in DECISIONS, or a delivery when until
    is not deliver), but the job's first behavior repair when the answer chose that its delegation
    takes it (follow.repair, _first_repair). A hold ends the session, and a resumed job asks again
    (_delegation)."""
    record = latest["result"]
    follow, number = record["follow"], record["round"]
    cut = _cut_short(state, record)
    if cut:
        return "its batch did not run to its end: " + cut
    for op in state.history:
        spec = lookup(op.get("tool"))
        if op.get("seq", 0) > latest["seq"] and (op.get("kind") == OWNER or op.get("caller") == "owner" and not (
                spec is not None and spec.effects == ("read_state",))):
            return "the owner acted"
    steps = _delegated(state, number)
    if len(steps) >= (follow.get("max_steps") or FOLLOW_STEPS):
        return "it took " + str(len(steps)) + " steps"
    if steps and (steps[-1]["status"] != "ok" or _made_none(steps[-1]) or not advice.normal(state, steps[-1])):
        return steps[-1]["tool"] + " ended " + _word(steps[-1])
    if not isinstance(default, Step):
        return "the mainline takes no further step"
    stage = lookup(default.tool).stage
    if STAGES.index(stage) > STAGES.index(follow["until"]):
        return default.tool + " is of stage " + stage + ", after " + follow["until"]
    decision = action in DECISIONS and not (follow.get("repair") and _first_repair(state, action))
    if decision or action == "deliver" and follow["until"] != "deliver":
        return "the advice decides " + action
    return None


def _first_repair(state, action):
    """Whether the advice's ``action`` is the job's first behavior repair, the one decision of the
    advice a delegation takes when its answer chose so (follow.repair): a behavior repair in a job
    that has spent no repair call yet (job.repair_attempts in the context; a call given back to the
    owner's limits, as one stopped at the time limit with drafts, is not spent). The mainline's step for
    it is a repair call without instructions (in parallel mode one split for the scopes that fail),
    whose author reads the failed checks and the handoff in its standard feedback: an agent with
    nothing to add to those spent a round only to start it. Any later repair follows one that did
    not hold, where what the agent reads in the results is what the next call needs; a repair of
    the owner's delivery checks, a repair for performance, an optimization and a restore stay its
    decisions in every delegation."""
    return action == "behavior_repair" and not state.progress.get("repair_attempts")


def _cut_short(state, record):
    """What kept the batch of the decision record ``record`` from running to its end, or None when it
    ran to it (the owner's decision 62): a call of it that ended the batch for the later calls without
    a condition (_ends: a call that changes the job failed, was refused or got a receipt instead of
    running, or an author call or a save had its output rejected), else an invalid call of the answer
    (parse dropped it and every call after it). Its follow is then not taken, as a later call without
    a condition would not run: the round ends, and the controller reads the results in the next one.
    A call whose condition was not met and a refused call that only reads or communicates end
    nothing, so a batch with them runs to its end and delegates."""
    calls = len(record.get("calls") or [])
    lines = sorted((op for op in state.history if (op.get("ref") or {}).get("round") == record["round"]
                    and op["ref"].get("index") is not None and op["ref"]["index"] < calls),
                   key=lambda op: op["ref"]["index"])
    ended = next((op for op in lines if _ends(op)), None)
    if ended is not None:
        return ended["tool"] + " ended " + str(_word(ended))
    dropped = record.get("dropped") or []
    return dropped[0]["tool"] + " was " + dropped[0]["status"] if dropped else None


def _await(config):
    """Wait until the job's background operations have ended, serving the owner's requests and a
    hold meanwhile (job_runner._wait, what the worker does before a call that changes the job)."""
    from .. import job_runner
    job_runner._wait(config)


def _unanswered(state, step):
    """``step`` as the job takes it when its agent did not choose. A stop the agent may override that
    would end the job for good (a CheckpointInvalid: an original baseline that is no usable oracle, a
    comparison that saw frozen inputs change) pauses it instead (execution.ControllerUnanswered) when a
    resume asks the agent again: this session's latest round had no usable answer, or this session asks
    it no more (UNANSWERED). Out of rounds, seconds or tokens no resume asks it again, and the stop is
    what happens, as in the fixed pipeline."""
    if not (isinstance(step, Stop) and step.overridable and isinstance(step.error, ex.CheckpointInvalid)):
        return step
    if admission(state)[0] in MAINLINE:
        # No agent is asked here by rule, so nobody but the owner can lift the stop: the job waits for
        # its owner as well, and says that no round was held rather than that its agent did not answer.
        return Stop(ex.ControllerUnanswered(step.error, asked=False))
    latest = next((entry for entry in reversed(state.decisions) if entry.get("session") == state.session), None)
    if latest is None or latest.get("outcome") not in UNANSWERED:
        return step
    return Stop(ex.ControllerUnanswered(step.error))


def _waiting(state):
    """Whether the agent had a round while the job's background operation runs: another before it
    ends could only look at it, so the default step is returned instead, which the worker takes
    (a stop too) only once that operation has ended, choosing again then (job_runner._advance)."""
    running = [op["seq"] for op in state.history if op["status"] == "running"]
    return bool(running) and any(
        entry["seq"] > min(running) and entry.get("outcome") in CONSULTED for entry in state.decisions)


def _runnable(state, step):
    """Whether a chosen call may run under its request id (see job_tools.recorded). An id that
    already names another call, or a call that ended without a result, gets an invalid receipt;
    a request the journal already holds gets a skipped one naming its operation, since nothing
    runs again. Either receipt of a call that changes the job ends the batch, as its refusal would
    (_ends), so the next round reads it (a round whose first such call is refused is unusable,
    which bounds the rounds that only repeat recorded requests)."""
    if step.request_id is None:
        return True
    call = {"tool": step.tool, "params": step.params}
    try:
        if recorded(state, step.tool, step.params, step.request_id, shown="history.jsonl") is None:
            return True
    except ex.IdempotencyConflict as error:
        _receipt(state, step.ref["round"], step.ref["index"], call, "invalid", str(error))
        return False
    op = next(op for op in state.history if operation_id(op) == step.request_id)
    _receipt(state, step.ref["round"], step.ref["index"], call, "skipped",
             "Request id " + step.request_id + " already names a recorded " + op["tool"] + " (status " + op["status"]
             + "); nothing ran again. Its result is the operation's: its line in history.jsonl shows it",
             operation_id=step.request_id)
    return False


def _latest(state, *, any_session=False):
    """The latest decision record (of this session, or of the whole job) when it chose a batch, else None."""
    latest = next((entry for entry in reversed(state.decisions)
                   if any_session or entry.get("session") == state.session), None)
    return latest["result"] if latest is not None and latest.get("outcome") == "applied" else None


def _receipt(state, number, index, call, status, reason, **result):
    """Journal that a chosen call did not run, and why."""
    _append(state.job_dir, {"kind": "op", "session": state.session, "tool": call["tool"], "caller": CALLER,
                            "params": call.get("params") or {}, "started_at": _now(), "status": status,
                            "outcome": status, "result": {"reason": reason, **result},
                            "ref": {"round": number, "index": index}})


def _settle(state):
    """Journal a receipt for every call of the job's latest batch that has no line once the batch is
    over: each call that a hold, an owner wait, an owner's authorization, a crash or delivery kept
    from running (skipped: it was chosen assuming the batch runs to its end), and the first invalid
    call with what was wrong. (A call the batch skipped after a failure, or whose condition was not
    met, got its receipt as the batch went on, see _walk; so it has a line.) The batch may be an
    earlier session's: a resumed job asks again and never finishes it. A call whose worker died
    while it ran is in the history by its start line (interrupted, see job_tools._unfinished) and
    needs no receipt; a call that journals a start line and has none never started. A query journals
    none, so when a session that neither a hold nor one of the batch's own calls ended (its worker was
    killed, or stopped between two lines) left a query as the call the batch would have run next
    without a line, that query may have run: its receipt says interrupted, never that it did not run.
    Returns whether it wrote any."""
    batch = _latest(state, any_session=True)
    if batch is None:
        return False
    lines = [op for op in state.history if (op.get("ref") or {}).get("round") == batch["round"]]
    ran, session = {op["ref"].get("index") for op in lines}, state.decisions[-1].get("session")
    reason = NO_CANDIDATE if any(_made_none(op) for op in lines) else SKIPPED
    missing = [(index, call, "skipped", reason) for index, call in enumerate(batch["calls"]) if index not in ran]
    if (missing and session != state.session and _goes_on(state, batch, missing[0][0])
            and not _traced(state, missing[0][1]) and not _left_on_hold(state, session)):
        missing[0] = (*missing[0][:2], "interrupted", INTERRUPTED)
    missing += [(len(batch["calls"]) + offset, call, call["status"], call["reason"]) for offset, call in
                enumerate(batch.get("dropped") or []) if len(batch["calls"]) + offset not in ran]
    for index, call, status, reason in missing:
        _receipt(state, batch["round"], index, call, status, reason)
    return bool(missing)


def _traced(state, call):
    """Whether ``call`` journals a start line before it runs (see job_tools.starts)."""
    spec = lookup(call["tool"])
    return spec is not None and starts(state.config, spec)


def _left_on_hold(state, session):
    """Whether the launch of ``session`` ended on the owner's hold, which stops a job between two
    calls: the worker's failure record says so and was written during that launch (an older one
    is another launch's, and a worker that was killed leaves none)."""
    record = state.job_dir / "failure.json"
    try:
        began, ended = (datetime.fromisoformat(entry["time"]).timestamp() for entry in read_journal(state.job_dir)
                        if entry.get("kind") == "session" and entry.get("session") in (session, session + 1))
        return ex._read(record).get("type") == "JobHeld" and began <= record.stat().st_mtime < ended
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _made_none(op):
    """Whether an author call or a call that saves a candidate had its output rejected: it ran, and
    left no new drafts (they are back as they were) or made no candidate. A parallel group too, when
    its split's candidate was rejected or the group saved none (no_candidate)."""
    if op.get("status") != "ok":
        return False
    if op.get("tool") == "run_parallel_agents":
        return op.get("outcome") in ("rejected", "no_candidate")
    return op.get("tool") in ("run_agent", *SAVES) and op.get("outcome") == "rejected"


def _changes(name):
    """Whether a call of the tool ``name`` changes the job: every tool but a neutral one, which only
    reads or communicates (a query, evaluate_acceptance, a note, a question, a cancel), and the
    neutral ones of PROGRESS, which change workspaces. A name no tool has counts as one."""
    spec = lookup(name)
    return spec is None or not spec.neutral or spec.name in PROGRESS


def _ends(op):
    """Whether the call ``op`` failed so that the calls after it without a condition do not run:
    one that changes the job and did not succeed (it was blocked or refused, got a receipt instead
    of running, or ended without a result), or an author call or a save whose output was rejected.
    Not a call that only reads or communicates (the calls after it were not chosen for what it would
    have made), nor one whose condition was not met (not_triggered)."""
    return (_changes(op["tool"]) and op["status"] not in {*RAN, "not_triggered"}) or _made_none(op)


def _batch(state):
    """This session's latest batch while it may go on: None without one, and once the owner
    authorized new requirements since it was chosen (what it chose was for the contract they
    replaced: its calls without a line are skipped, see _settle)."""
    batch = _latest(state)
    if batch is None or any(op.get("kind") == OWNER and op["seq"] > state.decisions[-1]["seq"]
                            for op in state.history):
        return None
    return batch


def _pending(state):
    """The call of this session's latest batch that runs next (see _walk), with its references
    resolved; while it waits for a call running in the background, as it was chosen. None once the
    batch is over. Nothing is written: the receipts of the calls before it come with the next step."""
    batch = _batch(state)
    return None if batch is None else _walk(state, batch)[1]


def _goes_on(state, batch, index):
    """Whether the batch was going on to its call ``index`` when its session ended: no call of it
    stopped the worker (one that was interrupted, stopped or raised), and the next call it runs is
    that one, with no receipt before it."""
    if any(op["status"] in {"interrupted", "stopped", "error"} for op in state.history
           if (op.get("ref") or {}).get("round") == batch["round"]):
        return False
    receipts, chosen, waits = _walk(state, batch, settled=True)
    return not receipts and not waits and chosen is not None and chosen.ref["index"] == index


def _walk(state, batch, settled=False):
    """Where ``batch`` stands (controller-tools-design 4.4), without writing anything: the receipts
    that its calls without a line get before the next call that runs, as (index, call, status,
    reason), that call as a Step with its references resolved, and whether it waits ((receipts,
    step, True): its condition or a reference reads a call still running in the background, and the
    step is as it was chosen). (receipts, None, False) once every call has its line or receipt.

    A call runs unless an earlier call ended the batch (_ends: a call that changes the job failed,
    or an author call or a save had its output rejected), in which case a call without a condition
    is skipped; a call with a condition (``when``) runs only when the outcome word of the call it
    names (_word) is one it lists, else it is not_triggered, and a refused call that only reads or
    communicates, or a call that was not triggered, ends nothing. A reference ("$N.field") reads
    that field of the result of the call it names; one that call did not return (it did not run, or
    returned no such value) leaves the call skipped. ``settled``: a call still running counts as
    ended without a result (no thread of this process runs it any more)."""
    lines = {op["ref"]["index"]: op for op in state.history
             if (op.get("ref") or {}).get("round") == batch["round"] and "index" in op["ref"]}
    seen, receipts = {}, []
    for index, call in enumerate(batch["calls"]):
        op = lines.get(index)
        if op is None:
            fate, value = _fate(call, seen, settled)
            if fate in ("run", "wait"):
                step = Step(call["tool"], value, caller=CALLER, ref={"round": batch["round"], "index": index},
                            request_id=call.get("request_id"), background=call.get("background", False))
                return receipts, step, fate == "wait"
            receipts.append((index, call, fate, value))
            op = {"tool": call["tool"], "status": fate, "outcome": fate, "result": {"reason": value}}
        seen[index] = op
    return receipts, None, False


def _fate(call, seen, settled):
    """What becomes of ``call``, which has no line yet, after the calls ``seen`` (index -> journal
    line, or the receipt _walk gives it): ("run", its parameters with references resolved), ("wait",
    its parameters as chosen), or (a receipt's status, its reason)."""
    when = call.get("when")
    if when is None and any(_ends(op) for op in seen.values()):
        return "skipped", NO_CANDIDATE if any(_made_none(op) for op in seen.values()) else SKIPPED
    if when is not None:
        source = seen[when["call"] - 1]
        if source["status"] == "running" and not settled:
            return "wait", call["params"]
        word = _word(source)
        if word not in when["outcome"]:
            return "not_triggered", NOT_TRIGGERED.format(call=when["call"], word=word,
                                                         outcomes=" or ".join(when["outcome"]))
    params, problem = _resolve(call["params"], seen, settled)
    if problem == "wait":
        return "wait", call["params"]
    if problem:
        return "skipped", UNRESOLVED.format(problem=problem)
    if params != call["params"]:
        try:  # a value a reference stood for is checked as the call's own parameters were (parse)
            _check(params, lookup(call["tool"]).params)
        except ValueError as error:
            return "skipped", UNRESOLVED.format(problem="a value it stands for is not one the call takes ("
                                                + str(error)[:300] + ")")
    return "run", params


def _word(op):
    """The outcome word a condition reads from a call's line: the outcome of a call that returned
    (ok when its result names none), else its status (blocked for a refused call, the status of
    its receipt for one that did not run: skipped, not_triggered, invalid, interrupted; running,
    cancelled, stopped or error)."""
    return (op.get("outcome") or "ok") if op.get("status") == "ok" else op.get("status")


def _resolve(value, seen, settled=False):
    """``value`` (a call's parameters, or a part of them) with every reference ("$N.field", a whole
    string) replaced by that field of the result of call N, and the problem: None, "wait" while call
    N still runs in the background (unless ``settled``), else what could not be resolved."""
    if isinstance(value, str):
        match = REFERENCE.fullmatch(value)
        if match is None:
            return value, None
        number, field = int(match.group(1)), match.group(2)
        source = seen.get(number - 1)
        if source is not None and source.get("status") == "running" and not settled:
            return value, "wait"
        found = (source.get("result") or {}).get(field) if source is not None and source.get("status") == "ok" else None
        if found is None:
            return value, (value + " (call " + str(number) + " ended " + str(_word(source) if source else None)
                           + " without " + field + ")")
        return found, None
    if isinstance(value, (list, dict)):
        items, resolved = (value.items() if isinstance(value, dict) else enumerate(value)), {}
        for key, item in items:
            resolved[key], problem = _resolve(item, seen, settled)
            if problem:
                return value, problem
        return (resolved if isinstance(value, dict) else [resolved[key] for key in range(len(value))]), None
    return value, None


def _seconds_left(config):
    job_dir = Path(config["job_dir"])
    deadline = ex._work_deadline(config) if (job_dir / "baseline-result.json").is_file() else ex._deadline(config)
    return deadline - time.time()


# The calls that change the job and may yet leave it exactly as it was, each with the field of its
# result that says so (_moved): a round whose only changes are such calls moved nothing.
SAME = {"save_candidate": "unchanged", "compare_performance": "repeated"}


def _unusable(state, item):
    """A consulted round (its decision record ``item``) that moved nothing: no usable answer, a
    refused first call that changes the job, or a round whose only change was a save of the code the
    job already held (save_candidate's ``unchanged``) or a performance comparison that returned the
    measurement that stands for the code (compare_performance's ``repeated``), unless its delegation
    then changed the job (_effect). A round whose calls only read or communicate (questions, notes,
    queries) is usable, but not after a round of this launch that moved nothing either (an unusable
    one, or another such round): rounds of looks could otherwise use up every round without a step."""
    effect = _effect(state, item)
    if effect == "looked":
        before = _before(state, item)
        return before is not None and _effect(state, before) not in ("moved", "pending")
    return effect in ("nothing", "refused", "unchanged")


def _effect(state, item):
    """What the consulted round ``item`` did to the job: "pending" (its calls have not run yet),
    "moved" (a call that changes the job ran), "unchanged" (its only change was a save of the code
    the job already held, or a performance comparison that only returned the measurement that
    stands, see _moved), "refused" (the first of its calls that change the job did not run),
    "looked" (it ran only calls that read or communicate) or "nothing" (no usable answer, or an
    answer that only delegated to the mainline whose delegation took no step). An answer that holds
    calls is judged by them, unless its delegation then took a step that changed the job: then it
    moved the job, whatever its calls did (decision 30). A delegated save of the code the job already
    held is no such step: it counts as the same save made by a call would (decision 8), so a round
    whose only change it is moved nothing, wherever the save was made."""
    if item.get("outcome") != "applied":
        return "nothing"
    lines = [op for op in state.history if (op.get("ref") or {}).get("round") == item.get("round")]
    delegated = [op for op in lines if "follow" in op["ref"] and op["status"] in RAN]  # its delegation's steps that ran
    if item.get("follow") and not item.get("calls"):  # an answer that only delegated: what its steps did
        return _moved(delegated) if delegated else "nothing"
    calls = sorted((op for op in lines if "index" in op["ref"]), key=lambda op: op["ref"]["index"])
    if not calls:
        return "pending"
    if delegated and _moved(delegated) == "moved":
        return "moved"
    changing = [op for op in calls if _changes(op["tool"]) and op["status"] != "not_triggered"]
    if changing and changing[0]["status"] not in RAN:
        return "refused"
    # What the round changed: its calls' changes and its delegation's steps, by now only saves of the code the job held.
    moved = [op for op in calls if _changes(op["tool"]) and op["status"] in RAN] + delegated
    return _moved(moved) if moved else "looked"


def _moved(moved):
    """What the calls ``moved`` that changed the job did: "unchanged" when each left the job as it
    was, else "moved". Two calls that change the job say so of themselves: a save of the code the job
    already held (save_candidate's ``unchanged``), and a performance comparison of code whose
    measurement stands (compare_performance's ``repeated``: it returned that record and measured
    nothing). Rounds of either could otherwise use up every round without a step."""
    same = all((op.get("result") or {}).get(SAME.get(op["tool"])) is True for op in moved)
    return "unchanged" if same else "moved"


def _before(state, item):
    """The decision record of the consulted round before ``item`` in this session, or None."""
    rounds = [entry.get("result") or {} for entry in state.decisions
              if entry.get("session") == state.session and entry.get("outcome") in CONSULTED]
    numbers = [record.get("round") for record in rounds]
    at = numbers.index(item.get("round")) if item.get("round") in numbers else None
    return rounds[at - 1] if at else None


def admission(state, default=None):
    """Why the agent is not asked this round (None when it is), and the seconds it may take.

    No round is held before a full comparison of a candidate has returned its result
    (advice.compared), and none ever in a pair's draft job, which ends before one (MAINLINE). Until
    then nothing is left to decide: the freeze runs in its order with every design target in one
    call, the first implementation is written by scope and layer, and no save is refused for
    repeating the original. And an agent that is never asked before the seal cannot shape the tests
    by what it chooses.

    While the owner's parallel mode is on, two things are the agent's to decide earlier, both after
    the seal (advice.planned). How the first implementation is cut: a round is held where the
    mainline's step (``default``) is an author call before the first comparison, so the agent says
    which scopes are written at once and in how many calls; when it gives no usable answer the
    mainline's groups are what happens (advice._waves). And what a draft job does while its main job still freezes
    the contract: it holds rounds as any job, before its author calls and from its own first
    comparison on, until its main job's seal ends it."""
    settings = state.config["strategy"]
    rounds = [entry.get("result") or {} for entry in state.decisions]
    consulted = [item for item in rounds if item.get("outcome") in CONSULTED]
    failures = 0  # unusable rounds in a row, in this session (a resume asks again)
    for entry in reversed(state.decisions):
        item = entry.get("result") or {}
        if entry.get("session") != state.session:
            break
        if item.get("outcome") not in CONSULTED:
            continue
        if not _unusable(state, item):
            break
        failures += 1
    limits = [settings["run_timeout"], _seconds_left(state.config)]
    if settings["total_seconds"] is not None:
        limits.append(settings["total_seconds"] - sum(item.get("duration_seconds") or 0 for item in consulted))
    left = min(limits)
    planned = advice.planned(state)
    if pair.role(state.config) == "draft" and not planned:
        return "draft_job", left
    if not advice.compared(state) and not (planned and isinstance(default, Step) and default.tool in PLANNED):
        return "before_first_comparison", left
    if failures >= settings["max_failures"]:
        return "disabled", left
    if len(consulted) >= settings["max_rounds"] or left < MIN_SECONDS:
        return "budget_exhausted", left
    if not ex._tokens_left(state.config):  # the owner's limit on the whole job, authors and rounds together
        return "budget_exhausted", left
    if settings["total_tokens"] is not None:
        reported, unknown = _token_budget(state)
        if unknown:
            return "usage_unknown", left  # a token budget cannot be enforced without usage
        if reported >= settings["total_tokens"]:
            return "budget_exhausted", left
    return None, left


def _token_budget(state):
    """What the controller's own token budget (total_tokens) counts of the consulted rounds: the tokens
    they reported, in every session, and whether a round of this session left its usage unknown (or
    known in part, see _spent). Such a round ends the asking for this session only (usage_unknown), as
    max_failures does: a resume asks again, and what was reported keeps counting."""
    reported, unknown = 0, False
    for entry in state.decisions:
        item = entry.get("result") or {}
        if entry.get("outcome") not in CONSULTED:
            continue
        reported += item["tokens"] if type(item.get("tokens")) is int else 0
        unknown = unknown or (entry.get("session") == state.session and _spent(item) is None)
    return reported, unknown


def answer_schema(config=None):
    """The answer's structured-output schema: each call's tool (one the controller of a job with
    ``config``, its configuration, sees: visible_tools),
    parameters, request id, whether it
    runs in the background and its condition (when: an earlier call of the answer and the outcome
    words it runs after, see _walk), the last three null for none (every property is required:
    strict structured output), and whether the answer delegates to the mainline once its calls ran
    (follow: the stage it may go up to, at most so many steps and, when repair is true, the job's
    first behavior repair with them; null for none; an answer without calls needs one, see _judged).
    A request id has the form every call requires
    (job_tools.REQUEST_ID_SCHEMA): the schema allowed any text of 100 characters, and an id with a
    space cost a round its batch. A call's parameters are JSON text, so their own limits are not
    this schema's to state: parse checks them against the tool's schema, which the round's context
    shows under tools, and checks that a condition or reference names an earlier call."""
    call = {"type": "object", "additionalProperties": False,
            "required": ["tool", "arguments_json", "request_id", "background", "when"],
            "properties": {"tool": {"type": "string",
                                    "enum": sorted(spec.name for spec in visible_tools(config))},
                           "arguments_json": {"type": "string", "maxLength": 200000},
                           "request_id": dict(REQUEST_ID_SCHEMA),
                           "background": {"type": ["boolean", "null"]},
                           "when": CONDITION}}
    # The reason is a note for the record, which keeps REASON_KEPT characters of it. The answer may hold
    # more: one that ran 296 characters over was refused whole, eight calls with it, and the round was lost.
    return {"type": "object", "additionalProperties": False, "required": ["calls", "reason", "follow"],
            "properties": {"calls": {"type": "array", "minItems": 0, "maxItems": MAX_CALLS, "items": call},
                           "reason": {"type": "string", "maxLength": 8 * REASON_KEPT},
                           "follow": FOLLOW}}


def consult(state, default):
    """Ask the agent for this round's batch; returns its first call, or None to take ``default``."""
    config, job_dir = state.config, state.job_dir
    from ..effort_runner import recover_receipt, run_agent
    number = len(state.decisions) + 1
    record = {"round": number, "default": _named(default).get("tool", "stop"), "calls": []}
    directory = job_dir / "controller" / "{:04d}".format(number)
    if directory.exists():
        # A round a stop interrupted: what it used is metered first, so admission counts it (its round,
        # seconds and tokens: unknown when its run left no receipt), and a round follows, if one may, under
        # the next number.
        old = recover_receipt(directory / "run") if (directory / "run").is_dir() else UNASKED
        used = _usage(old or {})
        if (directory / CORRECTION).is_dir():  # it had asked for a correction: both answers were paid for
            used = {**used, **_both(used, _usage(recover_receipt(directory / CORRECTION) or {}))}
        _record(job_dir, state, {**record, "outcome": "unavailable", "errors": ["the round was interrupted"], **used})
        state = read_state(config)
        number += 1
        record["round"] = number
        directory = job_dir / "controller" / "{:04d}".format(number)
        shutil.rmtree(directory, ignore_errors=True)
    reason, seconds_left = admission(state, default)
    if reason in MAINLINE:
        # A round the rule never holds leaves no decision line and takes no number: the first round the
        # agent answers is the job's round 1. The run page is told once why nobody is asked.
        if not _announced(job_dir, reason):
            ex._event(job_dir, "controller", _message({**record, "outcome": reason}), event_codes=[reason])
        return None
    if reason:
        if not state.decisions or state.decisions[-1].get("outcome") != reason:  # one line per change
            _record(job_dir, state, {**record, "outcome": reason})
            ex._event(job_dir, "controller", _message({**record, "outcome": reason}), event_codes=[reason])
        return None
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700, parents=True)
    try:
        context = _workspace(state, workspace, default, number, seconds_left)
    except UnicodeEncodeError:  # text no writer can save (half a character) is already on record
        context = None
    if context is not None:
        record["advice"] = context["advice"]["next"]  # what the agent was advised (the run page shows it)
    # The journal line the context was made through: what lands while the agent answers (a background
    # operation that ends, an owner's query) comes before this round's decision line (see _results).
    record["through"] = max((item.get("seq", 0) for item in (*state.history, *state.decisions)), default=0)
    before = _snapshot(job_dir, workspace)  # its knowledge records may be links of the job's cache (_records)
    ex._event(job_dir, "controller", "Controller round " + str(number) + ": choosing the next tool calls.")
    started = time.monotonic()
    prompt = _prompt(context)

    def ask(text, run, seconds):
        """One answer to ``text``, within ``seconds``: its receipt and what it makes of the round (_judged)."""
        try:
            if context is None or len(text.encode()) > MAX_PROMPT:  # never a failed job: the advised step follows
                receipt = {"status": "context_too_large" if context else "context_not_unicode", **UNASKED}
            else:
                receipt = run_agent("controller", workspace, text, answer_schema(config), run,
                                    config={**_runner(config["strategy"], config), "run_timeout": seconds},
                                    guard=lambda: _guard(config))
        except TimeoutError:  # its supervisor overran cleanup; the receipt is saved
            receipt = recover_receipt(run) or {"status": "timeout"}
        try:
            changed = _snapshot(job_dir, workspace) != before
        except (OSError, ValueError):  # a link or unreadable file the agent left
            changed = True
        if changed:  # a write through a link of the job's cache of knowledge records changed the cache: written anew
            shutil.rmtree(job_dir / "controller" / KNOWLEDGE, ignore_errors=True)
        return receipt, _judged(receipt, changed, config)

    receipt, verdict = ask(prompt, directory / "run", seconds_left)
    used = _usage(receipt)
    # An answer that was refused before any call of it ran is corrected once, in this round: the agent
    # reads what was wrong and answers again. A round that was lost for one over-long text or one
    # malformed id cost its whole context a second time, in the next round, and its batch for good.
    refused = _refused(receipt, verdict)
    left = seconds_left - (time.monotonic() - started)
    if refused and _correctable(state, used, left):
        from .. import prompts
        ex._event(job_dir, "controller", "Controller round " + str(number) + ": the answer was refused before any "
                  "call ran; asking once for a corrected one.", event_codes=["answer_correction"])
        again, second = ask(prompt + "\n" + prompts.render("controller.correction", errors=_line(refused)),
                            directory / CORRECTION, left)
        # What the refused answer was and cost; the round's own numbers below are those of both answers.
        record["correction"] = {"errors": refused, "tokens": used["tokens"],
                                "cached_input_tokens": used["cached_input_tokens"], "answer": second["outcome"]}
        used = {**used, **_both(used, _usage(again))}
        if second["outcome"] != "unavailable":  # without a second answer the round is what the first made it
            verdict = second
    record.update(used, duration_seconds=round(time.monotonic() - started, 3))
    record.update(verdict)
    _record(job_dir, state, record)
    if record["outcome"] == "invalid":  # no batch will run: its calls get their receipts now
        for index, call in enumerate(record.get("dropped") or []):
            _receipt(state, number, index, call, call["status"], call["reason"])
    ex._event(job_dir, "controller", _message(record), event_codes=[record["outcome"]])
    if record["outcome"] != "applied":
        return None
    if not record["calls"]:
        return FOLLOWING
    first = record["calls"][0]
    return Step(first["tool"], first["params"], caller=CALLER, ref={"round": number, "index": 0},
                request_id=first.get("request_id"), background=first.get("background", False))


def _judged(receipt, changed, config=None):
    """What an answer makes of its round: the outcome with its errors and, for an answer that was
    read, its runnable calls, the dropped ones and its reason. ``changed``: the agent wrote into its
    read-only workspace. ``config``: the job's configuration, for the tools its controller sees (parse)."""
    answer = receipt.get("result")
    if changed:
        return {"outcome": "invalid", "errors": ["the agent changed its read-only workspace"]}
    if receipt.get("status") != "completed" or not isinstance(answer, dict):
        return {"outcome": "unavailable", "errors": [str(receipt.get("status"))]}
    calls, dropped, errors = parse(answer["calls"], config)
    follow, wrong = _follow(answer.get("follow"))  # an answer from before follow existed reads as null
    if wrong:  # refused whole, so it is corrected once: its calls were chosen for the delegation
        calls, errors = [], [wrong, *errors]  # with its calls' own faults: the one correction mends them all
        dropped = [{"tool": str(call.get("tool"))[:80], "status": "skipped", "reason": "The answer's follow was invalid"}
                   for call in answer["calls"]]
    elif not answer["calls"] and follow is None:
        errors = ["an answer without calls delegates to the mainline: it needs follow"]
    applied = bool(calls) or follow is not None and not answer["calls"]
    return {"outcome": "applied" if applied else "invalid", "errors": errors, "calls": calls, "dropped": dropped,
            "reason": _text(" ".join(answer["reason"].split()))[:REASON_KEPT],
            **({"follow": follow} if applied and follow is not None else {})}


def _follow(value):
    """An answer's follow as its round keeps it ({"until", "max_steps"}, and "repair": True when the
    answer has its delegation take the job's first behavior repair: a follow without it is kept as
    it always was) or None, and what is wrong with it (None when nothing is)."""
    if value is None:
        return None, None
    if not isinstance(value, dict) or not {"until", "max_steps"} <= set(value) <= {"until", "max_steps", "repair"}:
        return None, "follow is null or an object with until and max_steps, and repair when it is true"
    if value["until"] not in STAGES:
        return None, "follow.until is one of " + ", ".join(STAGES)
    steps = value["max_steps"]
    if steps is not None and (type(steps) is not int or not 1 <= steps <= MAX_FOLLOW):
        return None, "follow.max_steps is null or an integer from 1 to " + str(MAX_FOLLOW)
    repair = value.get("repair")
    if repair is not None and type(repair) is not bool:
        return None, "follow.repair is true, false or null"
    return {"until": value["until"], "max_steps": steps, **({"repair": True} if repair else {})}, None


def _refused(receipt, verdict):
    """The errors of an answer that validation refused before any of its calls ran, for the agent to
    correct, or None: an answer whose first call is invalid (parse: no call of it is runnable), and
    one that does not have the answer's form (the run's ``invalid_result``, with what the schema
    check found, or that no answer was written). Not an answer whose first calls can run (they run, and the rest get receipts), a
    run without an answer, or an agent that wrote into its workspace, whatever it answered: the
    workspace stays changed, so its next answer would be refused for that again."""
    if verdict["outcome"] == "invalid":
        # Read and without a runnable call; else the agent changed its workspace (no "dropped": _judged).
        return [_text(error) for error in verdict["errors"]] if "dropped" in verdict else None
    if receipt.get("status") == "invalid_result":
        from ..effort_runner import NO_ANSWER
        found = _text(str(receipt.get("error")))[:300]
        if found.startswith(NO_ANSWER):  # the run ended without one (said without the path of its result file)
            return ["no answer was written: an answer is " + ANSWER_FORM]
        return ["the answer does not have the form of an answer (" + found + "): " + ANSWER_FORM]
    return None


# What the answer schema requires, for an agent whose answer it refused (the schema check names no field).
ANSWER_FORM = ("one JSON object with calls (0 to %d, each with tool, arguments_json, request_id, background and when), "
               "reason (at most %d characters) and follow; request_id is null, or 1 to 100 letters, digits, - or _ and "
               "does not start with op-; background is true, false or null; when is null, or {\"call\": the number "
               "of an earlier call of the answer, \"outcome\": 1 to 10 outcome words}; follow is null, or "
               "{\"until\": %s, \"max_steps\": 1 to %d or null, \"repair\": true, false or null}, and an "
               "answer without calls needs it"
               % (MAX_CALLS, 8 * REASON_KEPT, ", ".join(STAGES), MAX_FOLLOW))


def _correctable(state, used, left):
    """Whether this round may ask once more after a refused answer: within the time the round was
    given (``left`` of it) and within the token budgets, counting what the refused answer used
    (``used``); with a token budget and no reported usage (of that answer, or of a round of this
    session: _token_budget) nothing more is asked."""
    settings, config = state.config["strategy"], state.config
    if left < MIN_SECONDS:
        return False
    tokens = used.get("tokens")
    if settings["total_tokens"] is not None:
        reported, unknown = _token_budget(state)
        if type(tokens) is not int or unknown or reported + tokens >= settings["total_tokens"]:
            return False
    limit = config.get("max_total_tokens")  # the owner's limit on the whole job, authors and rounds together
    return limit is None or ex._tokens_used(config) + (tokens if type(tokens) is int else 0) < limit


def _both(first, second):
    """The usage of a round that asked twice (two _usage results): the tokens of both answers and the
    seconds of both (admission counts them against total_seconds), as far as they are known, and the
    cached input tokens when both answers reported them. Tokens one answer reported and the other
    did not are kept, with ``usage_complete`` false: the owner's limit counts what was reported
    (execution._tokens_used), and so does the controller's own token budget, which asks no more in
    that session (_token_budget)."""
    seconds = [item.get("duration_seconds") for item in (first, second) if item.get("duration_seconds") is not None]
    tokens = [item["tokens"] for item in (first, second) if type(item["tokens"]) is int]
    cached = [item["cached_input_tokens"] for item in (first, second) if type(item["cached_input_tokens"]) is int]
    return {"tokens": sum(tokens) if tokens else None, "cached_input_tokens": sum(cached) if len(cached) == 2 else None,
            "duration_seconds": round(sum(seconds), 3) if seconds else None,
            **({"usage_complete": False} if len(tokens) == 1 else {})}


def _spent(item):
    """The tokens of a consulted round (its decision record) when its whole usage is known: None when
    they are unknown, or known only in part (usage_complete false, see _both)."""
    return item.get("tokens") if item.get("usage_complete", True) else None


def _guard(config):
    """What a round checks while its agent runs: the job's stops and deadline, and the owner's
    calls that answer beside it (a query, cancel_operation; job_runner.serve), so a cancel of a
    background operation never waits for the round. A call that changes the job is served between
    two steps, as before: the agent decides from the job as it was."""
    from .. import job_runner
    ex._guard(config)
    job_runner.serve(config, beside=True)


def _text(value):
    """``value`` without lone surrogates (half of a character cut off by a length limit), which
    cannot be written as UTF-8."""
    return "".join(character for character in value if not 0xD800 <= ord(character) <= 0xDFFF)


def _prompt(context):
    """A round's prompt: the whole context is in it, on one line after the guide, so a round needs no
    file read to decide. While the owner's parallel mode is on (the context has parallel only then),
    the guide's paragraphs on that mode follow the guide, before the context: a job without it reads
    the prompt it always did."""
    from .. import prompts
    guide = prompts.text("controller.guide")
    # A job that holds its candidates to the original's performance says so in its context
    # (job.performance), and its agent reads one more paragraph; no other job's prompt has it.
    if isinstance(context, dict) and "performance" in (context.get("job") or {}):
        guide += "\n" + prompts.text("controller.guide.performance")
    # A job none of whose installation steps starts Python says so in its context (job.installation_starts): the
    # guide speaks of a fresh Python environment, which such a job never gets. No other job's prompt has this.
    if isinstance(context, dict) and "installation_starts" in (context.get("job") or {}):
        guide += "\n" + prompts.text("controller.guide.installation_without_python")
    if isinstance(context, dict) and "parallel" in context:
        guide += "\n\n" + prompts.text("controller.parallel")
    return guide + "\n" + _line(context)


def _line(value):
    """``value`` as one line of JSON for every line splitter (the payload convention of prompts).
    A context is written with its stable parts first (STABLE_FIRST); inside each part, and for
    any other value, keys are sorted as before."""
    if isinstance(value, dict) and "round" in value and "tools" in value:
        value = json.loads(json.dumps(value, sort_keys=True, default=str))  # every inner object sorted
        value = {**{key: value[key] for key in STABLE_FIRST if key in value},
                 **{key: item for key, item in value.items() if key not in STABLE_FIRST}}
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _usage(receipt):
    """A round's duration and usage: ``tokens`` (input and output, what a token budget counts) and,
    apart, the part of its input the model read from its cache (an agent that reads workspace files
    over several turns sends its context again each turn, mostly cached)."""
    duration, usage = receipt.get("duration_seconds"), receipt.get("usage") or {}
    return {"duration_seconds": round(duration, 3) if type(duration) in {int, float} else None,
            "tokens": usage.get("total_tokens"), "cached_input_tokens": usage.get("cached_input_tokens")}


def _check(params, schema, shown=None):
    """Validate one call's parameters, naming the parameter at fault. ``shown``: the parameters a
    refusal names (a controller's tools table leaves out HIDDEN, which parse refuses), all by default."""
    from ..effort_runner import _validate
    names = sorted(schema.get("properties", {}))
    unknown = sorted(set(params) - set(names))
    if unknown:
        listed = names if shown is None else sorted(shown)
        raise ValueError("unknown parameter " + ", ".join(unknown) + " (parameters: " + (", ".join(listed) or "none")
                         + ")")
    missing = [name for name in schema.get("required", []) if name not in params]
    if missing:
        raise ValueError("missing parameter " + ", ".join(missing))
    for name, value in params.items():
        try:
            _validate(value, schema["properties"][name])
        except ValueError as error:
            raise ValueError("parameter " + name + ": " + str(error)) from None


def parse(calls, config=None):
    """An answer's calls as (runnable, dropped, errors). A call names a tool the controller of a
    job with ``config`` (its configuration) sees: a tool the
    job does not have (job_tools.offered; without a configuration, the tools of every job) is an
    unknown tool, as it is no tool of that job's context, and one of hidden_tools is invalid, with
    where to look instead. Each call's arguments are decoded and checked against its tool's parameter
    schema, without what the tools table leaves out (_concealed), and its request id (when it names
    one) against the form of a request id; two calls of one answer never share one. A call keeps
    whether it runs in the background (job_tools.background) and its condition (when). A condition
    and a reference ("$N.field" in its arguments) name an earlier call of the answer, a reference a
    field REFERABLE has for that call's tool, never the candidate_id of a speculate group (which
    returns candidates instead). The calls before the first invalid one run; that one
    and every call after it are dropped ("invalid" with what was wrong, or "skipped"), and each gets
    a receipt when the batch ends (see _settle)."""
    runnable, dropped, errors, named = [], [], [], set()
    left_out = hidden_tools(config)
    for index, call in enumerate(calls, 1):
        name = str(call.get("tool"))[:80]
        spec, params, request_id = lookup(call.get("tool")), {}, call.get("request_id")
        try:
            if spec is None or not offered(spec, config):
                raise ValueError("unknown tool")
            if spec.name in left_out:
                raise ValueError(spec.name + " is not in your tools table: " + left_out[spec.name])
            if request_id is not None and not (isinstance(request_id, str) and REQUEST_ID.fullmatch(request_id)):
                raise ValueError("request_id is 1 to 100 letters, digits, - or _ and does not start with op-")
            if request_id is not None and request_id in named:
                raise ValueError("request_id " + request_id + " names an earlier call of this answer")
            if call.get("background") not in (None, True, False):
                raise ValueError("background is true, false or null")
            text = call.get("arguments_json") or ""
            params = json.loads(text) if text.strip() else {}
            if not isinstance(params, dict):
                params = {}
                raise ValueError("arguments_json must encode a JSON object")
            # Text that cannot be saved is refused here, before any message quotes a part of it.
            json.dumps(params, ensure_ascii=False).encode()
            _check(params, spec.params, [name for name in spec.params.get("properties", {})
                                         if name not in HIDDEN.get(spec.name, ())])
            _concealed(spec.name, params)
            when = _condition(call.get("when"), index)
            _references(params, index, calls)
        except UnicodeEncodeError:
            params = {}
            message = "call " + str(index) + " (" + name + "): arguments contain text that is not valid Unicode"
            errors.append(message)
            dropped.append({"tool": name, "status": "invalid", "reason": message})
        except (ValueError, TypeError, RecursionError, OverflowError) as error:
            message = "call " + str(index) + " (" + name + "): " + str(error)[:300]
            errors.append(message)
            dropped.append({"tool": name, "status": "invalid", "reason": message})
        else:
            if dropped:
                dropped.append({"tool": name, "params": params, "status": "skipped",
                                "reason": "An earlier call of this batch was invalid"})
            else:
                runnable.append({"tool": spec.name, "params": params,
                                 **({"request_id": request_id} if request_id is not None else {}),
                                 **({"background": True} if call.get("background") is True else {}),
                                 **({"when": when} if when is not None else {})})
                named.add(request_id)
    return runnable, dropped, errors


def _concealed(name, params):
    """Refuse what the tools table leaves out of the tool ``name`` (decision 29): a parameter HIDDEN
    names, and a role of HIDDEN_ROLES in run_agent's role or in a request of run_workspace_agents,
    each for the reason CONCEALED gives. ``params`` passed the tool's own schema. Raises ValueError."""
    for key in HIDDEN.get(name, ()):
        if key in params:
            raise ValueError("parameter " + key + " is " + CONCEALED[key])
    where = ROLE_PARAMS.get(name)
    if where is None:
        return
    roles = ([(where, params.get(where))] if name == "run_agent" else
             [(where + "[" + str(number) + "].role", request.get("role"))
              for number, request in enumerate(params.get(where) or [])])
    for label, role in roles:
        if role in HIDDEN_ROLES:
            raise ValueError(label + " " + role + " " + CONCEALED[role])


def _condition(when, index):
    """The condition of an answer's ``index``-th call (from 1), as parse keeps it: None, or the
    number of an earlier call and the outcome words it runs after. Raises ValueError."""
    if when is None:
        return None
    if not isinstance(when, dict) or set(when) != {"call", "outcome"}:
        raise ValueError("when is null or an object with call and outcome")
    number, words = when["call"], when["outcome"]
    if type(number) is not int or not 1 <= number < index:
        raise ValueError("when.call is " + str(number)[:20] + ", but a condition names an earlier call of this answer"
                         + (" (1 to " + str(index - 1) + ")" if index > 1 else ", and the first call has none"))
    if (not isinstance(words, list) or not 1 <= len(words) <= 10
            or not all(isinstance(word, str) and 0 < len(word) <= 60 for word in words)):
        raise ValueError("when.outcome is a list of 1 to 10 outcome words of at most 60 characters")
    return {"call": number, "outcome": list(words)}


def _references(value, index, calls):
    """Check the references ("$N.field", a whole string) among the parameters ``value`` of the
    ``index``-th of an answer's ``calls``: N names an earlier call and the field is one REFERABLE
    has for that call's tool; for run_parallel_agents, a split's (a speculate group, as its
    arguments name it, returns no candidate_id: SPECULATED). Raises ValueError."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            _references(item, index, calls)
        return
    match = REFERENCE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return
    number, field = int(match.group(1)), match.group(2)
    if not 1 <= number < index:
        raise ValueError("reference " + value + " names call " + str(number) + ", but a reference names an earlier "
                         "call of this answer" + (" (1 to " + str(index - 1) + ")" if index > 1 else ", and the first "
                                                  "call has none"))
    tool = str(calls[number - 1].get("tool"))[:80]
    if field not in REFERABLE.get(tool, ()):
        offered = REFERABLE.get(tool)
        raise ValueError("reference " + value + ": call " + str(number) + " (" + tool + ") returns no " + field
                         + " a later call can use" + (" (it returns " + ", ".join(offered) + ")" if offered else ""))
    if tool == "run_parallel_agents" and field == "candidate_id" and _group(calls[number - 1]) == "speculate":
        raise ValueError("reference " + value + ": " + SPECULATED.format(number=number))


def _group(call):
    """The group a run_parallel_agents ``call`` of an answer names in its arguments, or None when they
    cannot be read (that call is then invalid itself)."""
    try:
        params = json.loads(call.get("arguments_json") or "{}")
    except (ValueError, TypeError, RecursionError):
        return None
    return params.get("group") if isinstance(params, dict) else None


def _announced(job_dir, code):
    """Whether the job's public record still holds an event with the code ``code`` (it keeps its
    newest hundred events, so a long freeze may say the same once more)."""
    path = Path(job_dir) / "public.json"
    events = (ex._read(path).get("events") or []) if path.is_file() else []
    return any(code in (event.get("codes") or []) for event in events)


def _record(job_dir, state, record):
    _append(job_dir, {"kind": "decision", "session": state.session, "tool": "controller", "caller": CALLER,
                      "status": "ok", "outcome": record["outcome"], "result": record, "time": _now()})


def _runner(settings, config):
    """The runner settings of a round's call. Without a controller command of the owner's it is the
    built-in Codex command, and the model and the reasoning level that command names go with it,
    so that the call's record states them (effort_runner._settings); an owner's own command is
    given nothing that was read elsewhere."""
    from ..effort_runner import default_runner, normalize_runner_config, with_owner_defaults
    argv, named = settings.get("runner_argv"), {}
    if argv is None:  # the job's codex model (else the owner's configured one), in a read-only sandbox
        named = with_owner_defaults({"model": ex._runner_model(config["runner_argv"])})
        argv = ["read-only" if part == "workspace-write" else part for part in default_runner(named)]
    # An empty model or level (a job runner's `--model=`) names none: the command was built without it.
    return normalize_runner_config({"runner_argv": argv, "run_timeout": settings["run_timeout"],
                                    "model": named.get("model") or None,
                                    "reasoning_effort": named.get("reasoning_effort") or None})


KNOWLEDGE = "knowledge"  # under the job's controller/ directory: the knowledge records split per capability (_records)
GLOBAL_RECORDS = "_global.json"  # the global requirements' records: no capability id starts with "_"
RECORD_FILES = "files.json"  # in a cache: which file holds which records (never linked into a workspace)


def _records(job_dir):
    """The job's frozen knowledge records split per capability for its rounds' workspaces, as (the
    cache's directory, its manifest: {"global": GLOBAL_RECORDS, "capabilities": {capability id: file
    name}}), or None before the job has knowledge or when its package cannot be read whole (one an
    earlier nanolize wrote: get_knowledge refuses it too, and the index is all a round gets).

    The package is megabytes for a large repository, so it is split once for each package the job
    installs (each contract revision installs its own), into controller/knowledge/<the package
    index's digest>/ under the job directory, and each round's workspace gets hard links of those
    files (_place): a round costs no copy of them. A cache is written to a staging directory and
    renamed into place whole, read-only; the caches of earlier packages go then (the links earlier
    rounds keep stay theirs). A cache is used only while it holds every file its manifest names:
    one removed in part (a worker killed while it removed the cache after a round that wrote into
    its workspace) is written anew, where linking it would fail every later round. The caller holds
    contract.inputs_lock, so the package is read whole."""
    from ..knowledge import read_knowledge_package
    package_dir = history.knowledge_directory(Path(job_dir))
    try:
        key = hashlib.sha256((package_dir / "index.json").read_bytes()).hexdigest()[:24]
    except OSError:
        return None
    root = Path(job_dir) / "controller" / KNOWLEDGE
    cache = root / key
    try:
        manifest = ex._read(cache / RECORD_FILES)
        if all((cache / name).is_file() for name in _record_names(manifest)):
            return cache, manifest
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        package = read_knowledge_package(package_dir)
    except ValueError:
        return None
    files, manifest = _split(package)
    staging = root / (key + ".staging-" + uuid.uuid4().hex)
    try:
        staging.mkdir(mode=0o700, parents=True)
        for name, record in files.items():
            (staging / name).write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n",
                                        encoding="utf-8")
            os.chmod(staging / name, 0o444)
        ex._save(staging / RECORD_FILES, manifest)
        for earlier in root.iterdir():
            if earlier != staging:
                shutil.rmtree(earlier, ignore_errors=True)
        os.rename(staging, cache)
    except OSError:  # a cache that cannot be written (a full disk): the round gets the index, as before
        shutil.rmtree(staging, ignore_errors=True)
        return None
    return cache, manifest


def _record_names(manifest):
    """The names of the record files a cache's manifest (_records) lists: the global one, then each capability's."""
    return [manifest["global"], *manifest["capabilities"].values()]


def _split(package):
    """A knowledge package (knowledge.read_knowledge_package) as one record file per selected
    capability and one for the global requirements, with the manifest that names them (_records).
    A capability's file holds the capability, every contract that names it, the relations it is a
    side of, the evidence those cite and its requirement evidence: what get_knowledge returns of it,
    without a limit. The global file holds every global contract, the evidence they cite, the
    blocking issues, the rewrite policy and the source budget. A file is named by its capability's id,
    unless another one's name or index.json would be the same name where letters' case does not
    count: then by the id and a digest of it, behind "_" (as no id begins)."""
    contracts, relations, cited = {}, {}, {item["id"]: index for index, item in enumerate(package["evidence"])}
    for contract in package["contracts"]:
        for capability in contract["capabilities"]:
            contracts.setdefault(capability, []).append(contract)
    for relation in package["relations"]:
        for capability in {relation["source"], relation["target"]}:
            relations.setdefault(capability, []).append(relation)

    def evidence(*groups):
        ids = {identity for group in groups for item in group for identity in item.get("evidence_ids") or ()}
        return [package["evidence"][cited[identity]] for identity in sorted(ids & cited.keys(), key=cited.get)]
    common = {"schema_version": 1, "package_sha256": package["package_sha256"]}
    everywhere = [contract for contract in package["contracts"] if not contract["capabilities"]]
    files = {GLOBAL_RECORDS: {**common, "global_contracts": everywhere, "evidence": evidence(everywhere),
                              "blocking_issues": package["blocking_issues"], "rewrite_policy": package["rewrite_policy"],
                              "source_budget": package["source_budget"]}}
    names, taken = {}, {GLOBAL_RECORDS.casefold(), "index.json", RECORD_FILES}
    for node in package["capabilities"]:
        identity = node["id"]
        name = identity + ".json"
        if name.casefold() in taken:
            name = "_" + identity + "-" + hashlib.sha256(identity.encode()).hexdigest()[:8] + ".json"
        taken.add(name.casefold())
        names[identity] = name
        own, sides = contracts.get(identity, []), relations.get(identity, [])
        files[name] = {**common, "capability": node, "contracts": own, "relations": sides,
                       "evidence": evidence(own, sides),
                       "requirement_evidence": (package.get("requirement_evidence") or {}).get(identity)}
    return files, {"global": GLOBAL_RECORDS, "capabilities": names}


def _place(source, target):
    """``source`` (a file of the job's knowledge cache) at ``target`` in a round's workspace: a hard
    link, an ordinary entry of the workspace that a sandboxed runner reads as any of its files (a
    symbolic link would point outside it); a copy where the file system links none."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _snapshot(job_dir, workspace):
    """rewrite.authoring_snapshot of a round's workspace, whose knowledge records are hard links of the
    job's cache (_records): those files may have more than one link, and their bytes are bound as any
    other file's. Any other link is refused as before."""
    linked = set()
    for path in (Path(job_dir) / "controller" / KNOWLEDGE).glob("*/*.json"):
        try:
            status = path.stat()
        except OSError:
            continue
        linked.add((status.st_dev, status.st_ino))
    return rewrite.authoring_snapshot(workspace, linked=frozenset(linked))


def _workspace(state, workspace, default, number, seconds_left):
    """Write the round's source-free workspace; returns the context, which is also the prompt's data.

    The files are for looking things up: the author's contract, the index of its knowledge with each
    selected capability's records in a file of its own and the global requirements' in another
    (_records: links of the job's cache, written once for each knowledge package; get_knowledge reads
    a bounded slice of them as before), every operation of the job (history.jsonl, which keeps whole
    each instruction text the context holds as one line, see _lean) and every issue with all its
    observations (issues.jsonl)."""
    from .. import controller_memory
    from ..job_tools.contract import inputs_lock
    control = state.job_dir / "authoring" / rewrite.CONTROL
    with inputs_lock(control.parent):  # never while a background call installs another contract's (install_controls)
        if (control / "contract.json").is_file():
            shutil.copy2(control / "contract.json", workspace / "contract.json")
        index = history.knowledge_index(state.job_dir)
        records = _records(state.job_dir) if index is not None else None
    if index is not None:
        (workspace / "knowledge").mkdir()
        if records is not None:
            cache, manifest = records
            for name in _record_names(manifest):
                _place(cache / name, workspace / "knowledge" / name)
            index = {**index, "record_files": manifest}
        ex._save(workspace / "knowledge" / "index.json", index)
    memory = controller_memory.feedback(state.config, state, controller=True)  # naming issues.jsonl, its history
    context = _context(state, default, number, seconds_left, memory, records=records is not None)
    ex._save(workspace / "context.json", context)
    for item in context["last_results"]:  # a large result (a page of history) is a file, never part of the prompt
        if item["result"].get("stored"):
            ex._save(workspace / item["result"]["file"], ledger.get(state.job_dir, state.history, item["result"]["stored"]))
    for name, rows in (("history.jsonl", [history.view(op, CALLER) for op in state.history]),
                       ("issues.jsonl", memory["issues"] if memory else [])):
        with (workspace / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    return context


def _context(state, default, number, seconds_left, memory, *, records=False):
    """A round's context (see the guide), with each instruction text its results and its workspaces
    report as one line (_lean). ``records``: the workspace holds the knowledge records per capability
    (_records), which ``files`` then names."""
    config = state.config
    settings = config["strategy"]
    consulted = [entry for entry in state.decisions if entry.get("outcome") in CONSULTED]
    results, omitted = _results(state)
    return _lean({
        "schema_version": 1, "round": number,
        "job": {**history.job(state), "max_attempts": config.get("max_attempts"),
                "max_optimization_attempts": config.get("max_optimization_attempts", 0),
                # The owner's limit on behavior and delivery repairs (null: none); budget.behavior_repairs_left counts down.
                "max_behavior_repairs": behavior_repair_limit(config),
                # Always said: only when it is true does a wait for the owner pause the job (job_tools.manage.attended).
                "owner_attends": attended(config),
                # How many delivery checks and installation checks the owner configured: with none of a kind its
                # tool has nothing to run (run_checks without check_names, check_installation), and no delivery
                # waits for one.
                "delivery_checks": len(config.get("candidate_checks") or []),
                "installation_checks": len(config.get("installation_checks") or []),
                # Only where none of those steps starts Python: the programs they start (ex.installation_without_python).
                # The guide then has one paragraph more (_prompt); any other job's context has no such key.
                **({"installation_starts": ex.installation_without_python(config.get("installation_checks"))}
                   if ex.installation_without_python(config.get("installation_checks")) else {}),
                # Whether what was observed on another candidate with the same files counts for this one (ledger.reuses).
                "evidence_reuse": ledger.reuses(config),
                "seconds_left": round(max(0, _seconds_left(config))),
                **_performance(state)},
        **_decide(state, default),
        "tools": _tools(state),
        "last_results": results, "omitted_results": omitted,
        "previous_rounds": _previous(state),
        "handoff": memory and memory["handoff"],
        "repair_history": memory and memory["repair_history"],
        "stage": _stage(state, default),
        **({"follow": following} if (following := _following(state)) else {}),
        "budget": {"rounds_used": len(consulted), "max_rounds": settings["max_rounds"],
                   "seconds_for_this_round": round(seconds_left), **_spare(state)},
        # Where the job stands against delivery, every round (the delivery acceptance report, short), and after the
        # seal the caps certain then (_caps).
        "acceptance": _acceptance(state),
        # Until the seal, where there is any: what design_leaf_tests would design for and no call has given a
        # designer (freeze.left_to_design). The baseline's result names the leaves without a valid test alone,
        # and the original tests to migrate were in no field a controller reads before it seals.
        **({"design_left": left} if (left := freeze.left_to_design(state)) else {}),
        **({"caps": _caps(state)} if state.checkpoint is not None else {}),
        # Only in a job whose manifest was bound to a structure index, once the contract is sealed, and only where
        # the original's files of two scopes of one layer refer to each other: any other job has the context it had.
        **({"scope_references": found} if (found := _scope_references(state)) else {}),
        # Only while its owner switched parallel mode on: a job without it has the context it always had.
        **({"parallel": _parallel(state), **_plan(state)} if parallel_mode(config) else {}),
        **{name: provider(state) for name, provider in context_providers().items()},
        "files": {"context": "context.json", "contract": "contract.json", "knowledge": "knowledge/index.json",
                  **({"knowledge_records": "knowledge/<capability_id>.json"} if records else {}),
                  "history": "history.jsonl", "issues": "issues.jsonl", "results": "results/"},
    })


def _lean(context):
    """``context`` with every instruction text of an author call that its results (last_results) and
    its workspaces report kept to one line (_brief).

    The agent writes such a text, up to 4,000 characters, for each author call and for each request
    of a group, and the next round's context held it whole up to three times: in the parameters of
    the call, in the result of each request, and among the latest calls of the request's workspace,
    where it stayed for every later round. A round with eight requests grew the context by tens of
    thousands of characters that way. The text is what the agent wrote itself: a line says what the
    call was for, and history.jsonl in the round's workspace keeps every text of the agent's whole,
    in the parameters of its call. (A call its owner made by hand shows the agent no parameters,
    there or here; of such a call only a workspace's record has the text, and its line names no
    operation.)

    advice.step keeps its parameters as they are, also the text of a split's request that the
    mainline writes again: it is the call the job would make, and an agent may answer with it."""
    results = [{**item, "params": _briefed(item.get("params"), item["id"]),
                "result": _briefed(item["result"], item["id"])} if item["tool"] in advice.AUTHORS else item
               for item in context["last_results"]]
    return {**context, "last_results": results,
            **({"workspaces": _briefed(context["workspaces"])} if "workspaces" in context else {})}


def _briefed(value, operation=None):
    """``value`` (the parameters or the result of an author call, or the context's workspaces) with
    each instruction text in it as its line (_brief): a call's or a request's ``instructions``, and
    the ``instruction`` a workspace's call is recorded with. ``operation``: the id of the operation
    whose parameters hold the text, where the caller knows it."""
    if isinstance(value, dict):
        return {key: _brief(item, operation) if key in ("instructions", "instruction") and isinstance(item, str)
                else _briefed(item, operation) for key, item in value.items()}
    if isinstance(value, list):
        return [_briefed(item, operation) for item in value]
    return value


def _brief(text, operation=None):
    """An instruction text as a round's context shows it: one line with its beginning (INSTRUCTION
    characters, its line breaks and runs of spaces as one space each), how long the text is and
    where the whole of it is: history.jsonl, by the operation's id when ``operation`` names it,
    else in the parameters of the agent's call that gave it. A text that this line would not make
    shorter is shown as it is: one of at most INSTRUCTION characters, and one little longer."""
    where = ("history.jsonl, operation " + operation if operation
             else "history.jsonl, in the parameters of the controller's call that gave it")
    line = (" ".join(text.split())[:INSTRUCTION].rstrip() + " [...] (" + str(len(text))
            + " characters; the whole text is in " + where + ")")
    return line if len(line) < len(text) else text


def _performance(state):
    """job.performance of a job that holds its candidates to the original's performance: the owner's
    tolerance, the performance repairs allowed and spent and how many criteria the frozen contract
    has. Nothing for any other job, whose context has no such key, and nothing for the draft job of
    a pair: it keeps its owner's setting (its authors' policy reads it) but freezes no benchmark and
    no count check, since only a main job designs tests. Its agent, which is asked in parallel mode,
    is then told of no performance contract and reads no paragraph on one (_prompt); the main job
    holds the imported candidate to the original's performance. Nothing either for a job whose
    project declares no performance (performance.held): nothing is measured there, the tool that
    measures is not offered, and the job's result alone says that none was declared."""
    from .. import performance, performance_evidence
    if not performance.measures(state.config):
        return {}
    try:
        contract = performance.contract(state.job_dir)
    except (OSError, ValueError):  # a contract that cannot be read is the tools' to refuse, not the context's
        contract = None
    return {"performance": performance_evidence.controller_context(state.config, state.progress, contract)}


def _acceptance(state):
    """The delivery acceptance report of the job's current state as every round's context carries it
    (acceptance.summary: each gap with failed, closable and a few ids, counts and reasons, the status a
    delivery would give now and whether best_reachable would deliver, judged as the delivery would: it
    selects the current candidate when none is selected). The report is evaluate_acceptance's, from the
    evidence of the current code (acceptance.bound_evidence): computing it writes nothing. None before
    the job has planned its contract (create_workspace)."""
    if not (state.job_dir / "plan.json").is_file() or not (state.job_dir / "execution-readiness.json").is_file():
        return None
    from ..job_tools import Context, acceptance
    plan, evidence = acceptance.bound_evidence(Context(state.config, state, CALLER))
    report = acceptance.evaluate_acceptance(state.config, plan, "delivery", **evidence)
    candidate = evidence["binding"].get("candidate")
    # The delivery itself selects the current candidate when none is selected (job_tools.deliver), so what it
    # would reach now is judged as if it had.
    delivering = (acceptance.evaluate_acceptance(state.config, plan, "delivery", **{**evidence, "selected": candidate})
                  if candidate and evidence["selected"] is None else report)
    return acceptance.summary(state.config, report, delivering=delivering)


def _caps(state):
    """The delivery-status caps the context shows once the contract is sealed: what seal_contract
    returned (its caps; [] for a job sealed before it returned any; controller-tools-design 4.8)."""
    sealed = next((op for op in state.history if op["tool"] == "seal_contract" and op["status"] == "ok"), None)
    return list(((sealed or {}).get("result") or {}).get("caps") or [])


def _parallel(state):
    """Parallel mode as every round's context shows it while it is on: the owner's settings (enabled,
    max_agents, speculation, widen), how many run_parallel_agents groups ran in the job (``groups``: a
    call that started, in any session and by any caller; not one that was blocked, invalid, skipped or
    not triggered) and how many of those were speculate groups (``speculate_groups``)."""
    groups = [op for op in state.history if op.get("tool") == "run_parallel_agents" and op.get("status") not in UNRUN]
    return {**parallel_mode(state.config), "groups": len(groups),
            "speculate_groups": sum((op.get("params") or {}).get("group") == "speculate" for op in groups)}


SESSIONS_SHOWN = 20  # the latest author sessions a round's context lists with how long each took (_plan)


def _plan(state):
    """The sections a round's context adds for the two decisions the parallel mode gives the agent
    early (advice.planned); none in any other job, whose context is what it always was.

    ``first_implementation``, until the job's first full comparison: the scopes a candidate holds
    written (``written``), those still to write in the mainline's groups (``left``: a list of
    groups, each the ids of its scopes; a group is written once the one before it is saved:
    advice._waves), whether the mainline still writes them so when the agent does not choose
    (``layered``, see advice._authored), for several scopes what each way of writing them all
    would take (``ways``: scopes.ways) and ``sessions``: the job's author sessions that ended, the latest
    SESSIONS_SHOWN of them, each with its role, the scope it named and the seconds it ran, so that
    the agent plans with what a session of this job really takes, not with a guess.
    ``draft_job``, in the draft job of a pair, in every round: whether its main job has sealed its
    contract (``main_sealed``; the job ends when it has) and the same ``sessions``."""
    if not advice.planned(state):
        return {}
    found, draft = {}, pair.role(state.config) == "draft"
    if not advice.compared(state):
        walked, partition = advice._authored(state), advice._partition(state)
        from .. import scopes
        layers = advice._waves(state, partition) or [[scope["id"] for scope in partition]]
        found["first_implementation"] = {
            "written": sorted(walked["written"]), "layered": walked["layered"],
            "left": [left for layer in layers if (left := [name for name in layer if name not in walked["written"]])],
            **({"ways": scopes.ways(ex._read(state.job_dir / "plan.json"), _parallel(state)["max_agents"],
                                    advice._by_layer(state))}
               if len(partition) > 1 else {})}
    elif not draft:
        return {}
    sessions = []
    for op in state.history:
        params, result = op.get("params") or {}, op.get("result") or {}
        if op.get("status") != "ok":
            continue
        if op.get("tool") == "run_agent":
            sessions.append({"role": params.get("role") or "implement", "scope": params.get("scope"),
                             "outcome": op.get("outcome"), "seconds": op.get("duration_seconds")})
        elif op.get("tool") == "run_parallel_agents":
            sessions.extend({"role": result.get("role"), "scope": entry.get("scope"), "outcome": entry.get("status"),
                             "seconds": entry.get("seconds")} for entry in result.get("requests") or []
                            if isinstance(entry, dict))
    if "first_implementation" in found:
        found["first_implementation"]["sessions"] = sessions[-SESSIONS_SHOWN:]
    if draft:
        found["draft_job"] = {"main_sealed": pair.main_sealed(state.config), "sessions": sessions[-SESSIONS_SHOWN:]}
    return found


def _scope_references(state):
    """What a round's context says of scopes of one dependency layer whose original files refer to
    each other (job_structure.scope_references: scope ids, the layer and counts, no path, and how
    many pairs a long list leaves out), with the words on what that means (``note``); None before
    the seal, in a job whose manifest was not bound to a structure index, and where there is no
    such pair.

    The layers are what the manifest declares and, between the parts of a group that a plan
    which says how it is cut divides by its files, what those files import; the scopes of one
    layer are written as if they were independent. Two parts of one group may be such a pair,
    and each of their calls is lent the whole group's files. This is a report: no scope is cut
    or ordered differently for it. Whether
    the manifest was bound is read from the job's configuration, so a job without a block reads
    no file for this."""
    from .. import job_structure, prompts
    manifest = state.config.get("manifest")
    block = manifest.get("understanding") if isinstance(manifest, dict) else None
    if state.checkpoint is None or job_structure.bound({"understanding": block}) is None:
        return None
    try:
        plan = ex._read(state.job_dir / "plan.json")
    except (OSError, ValueError):
        return None
    found = job_structure.scope_references(state.config, plan)
    return {"note": prompts.text("controller.scope_references"), **found} if found else None


def _roles(schema):
    """An author call's parameter schema ``schema`` (run_agent's role, run_workspace_agents' requests)
    without HIDDEN_ROLES among its role's values; a copy, the registry's schema stays."""
    if schema.get("type") == "array":
        return {**schema, "items": {**schema["items"], "properties": {
            name: _roles(value) if name == "role" else value for name, value in schema["items"]["properties"].items()}}}
    return {**schema, "enum": [value for value in schema["enum"] if value not in HIDDEN_ROLES]}


def _stage(state, step):
    """The stage of the job's mainline that ``step`` (the advice's step) is in: the stage tag of its
    tool (job_tools.Tool.stage: freeze, rewrite, verify or deliver), freeze before
    the contract is sealed, and None for a stop or a delivered job."""
    if state.checkpoint is None:
        return "freeze"
    spec = lookup(step.tool) if isinstance(step, Step) else None
    return spec.stage if spec is not None else None


def _spare(state):
    """What the job's budget has left beside the rounds: the tokens its authors and rounds reported
    and the owner's limit on them (null: none), and the author calls, the behavior repairs (those of
    the owner's delivery checks with them) and the optimization calls the owner's
    limits still allow (null: unbounded). No optimization call is left while one would be
    refused as one for size alone (advice.size_only): the agent then reads 0 where it would
    otherwise plan a call that is refused, which costs it the round."""
    config, progress = state.config, state.progress
    limit = config.get("max_attempts", 1)
    optimizations = (0 if advice.size_only(config, progress) else
                     max(0, config.get("max_optimization_attempts", 0) - progress.get("optimization_attempts", 0)))
    return {"tokens_used": ex._tokens_used(config), "max_total_tokens": config.get("max_total_tokens"),
            "author_attempts_left": None if limit is None else max(0, limit - progress.get("author_attempts", 0)),
            "behavior_repairs_left": behavior_repairs_left(config, progress),
            "optimization_attempts_left": optimizations}


def hidden_tools(config=None):
    """The tools the controller of a job with ``config`` (its configuration; None: any job's) does
    not see, each with where to look instead: HIDDEN_TOOLS, but finish_draft in a draft job whose
    owner switched the parallel mode on: that job holds rounds (admission), and ending it is one
    of its agent's decisions. What it cannot use there is left out instead: the two tools of a
    delivery, and compare_performance, which has no contract to measure against (the tool is a
    job's only where its owner turned performance acceptance on, job_tools.offered)."""
    if config is not None and pair.role(config) == "draft" and parallel_mode(config) is not None:
        # What a draft job refuses whoever calls (job_tools.pair.DRAFT_REFUSES) is left out of its agent's table.
        return {**{name: instead for name, instead in HIDDEN_TOOLS.items() if name != "finish_draft"},
                **dict.fromkeys(("select_candidate", "deliver"), NOT_IN_A_DRAFT),
                "compare_performance": NOT_MEASURED_IN_A_DRAFT}
    return dict(HIDDEN_TOOLS)


def visible_tools(config=None):
    """The job tools the controller of a job with ``config`` (its configuration) sees, in
    registration order: every tool the job has (job_tools.offered;
    without a configuration, the tools of every job) but hidden_tools (a tool registered later is
    seen)."""
    left_out = hidden_tools(config)
    return [spec for spec in tools() if offered(spec, config) and spec.name not in left_out]


def _tools(state):
    """Each tool the job's controller sees (visible_tools): its name, its parameters (each one's
    JSON schema, the required ones under required) and why it cannot run now (blocked; None when
    it can). The guide says what each tool does, so no summary is sent again every round."""
    attends, checked = attended(state.config), bool(state.config.get("candidate_checks"))
    return [{**_definition(spec, attends, checked), "blocked": _blocked(state, spec)}
            for spec in visible_tools(state.config)]


def _blocked(state, spec):
    """Why the tool ``spec`` cannot run now as a call of the agent's, or None. A tool's own word
    (its ``requires``), but for one case: a tool that observes the candidate, refused only because
    the candidate's preparation is due (verify._unprepared), while that preparation waits for
    such a call and the job makes it in front of it (advice.waits, advice.ready). The call then
    runs, so the table does not call it blocked: rounds are held in that state, and a table that
    said "run prepare_environment first" had the agent make the call its guide tells it to leave
    to the job, or leave the comparison out of its batch. (Where the preparation is the job's
    next step no round is held before it, and the table says what it always said.)"""
    reason = spec.requires(state) if spec.requires else None
    if reason and spec.name in advice.OBSERVING and advice.waits(state):
        from ..job_tools import verify
        if reason == verify._unprepared(state):
            return None
    return reason


def _definition(spec, attends=True, checked=True):
    """A tool as every round's context names it: its name and its parameters, without what the
    controller cannot use (HIDDEN, HIDDEN_ROLES), and for a question to an owner who does not attend
    the job (``attends`` false) a note that it is only recorded, for run_checks in a job whose owner
    configured no delivery check (``checked`` false) a note that it has nothing to run by itself."""
    hidden = HIDDEN.get(spec.name, ())
    params = {name: _roles(value) if ROLE_PARAMS.get(spec.name) == name else value
              for name, value in spec.params["properties"].items() if name not in hidden}
    required = [name for name in spec.params.get("required", []) if name in params]
    note = (UNATTENDED if not attends and spec.name in ASKING
            else NO_DELIVERY_CHECKS if not checked and spec.name == "run_checks" else None)
    return {"name": spec.name, "params": params, **({"required": required} if required else {}),
            **({"note": note} if note else {})}


def _decide(state, default):
    """What the agent decides from (plan 4.6): the repair policy's advice with the step the job
    takes when it does not answer, the state head (current and selected candidate, delivery), the
    contract, and compact indexes of every artifact and operation (history.jsonl has the details)."""
    run = ledger.head(state.progress)
    # The policy advises on candidates, so only once the contract is frozen; the freeze is the step before.
    advised = advice.advise(state) if state.checkpoint else {"next": None}
    return {"advice": {**advised, "step": _named(default)},
            "head": {key: value for key, value in run.items() if key != "records"},
            "contract": _contract(state),
            **_indexes(state)}


def _window(items):
    """``items`` without its oldest entries once there are more than INDEXED: how many are dropped,
    and the rest. Entries leave INDEX_STEP at a time, not one a round: the index is written early
    in the context (STABLE_FIRST), and a beginning that changed every round would be cached never."""
    dropped = -(-(len(items) - INDEXED) // INDEX_STEP) * INDEX_STEP if len(items) > INDEXED else 0
    return dropped, items[dropped:]


def _indexes(state):
    """The compact indexes of the job's artifacts and operations, the newest of each (_window;
    history.jsonl has every one). They grow with the job: without a window a long job's context
    passes MAX_PROMPT, and every round after that takes the advised step unasked."""
    artifacts = [{key: item[key] for key in ("id", "kind", "tool", "candidate")} for item in ledger.index(state.history)]
    operations = [{"id": operation_id(op), **{key: op.get(key) for key in ("tool", "status", "outcome", "candidate")}}
                  for op in state.history]
    (no_artifacts, artifacts), (no_operations, operations) = _window(artifacts), _window(operations)
    return {"artifact_index": artifacts, "operations": operations,
            **({"omitted_artifacts": no_artifacts} if no_artifacts else {}),
            **({"omitted_operations": no_operations} if no_operations else {})}


def _contract(state):
    """The contract the job is held to: its id and the one that carries the requirements, the
    owner revision and what the job awaits from the owner, the obligations (the check-N ids
    save_contract selects by, with each one's id under the contract in force), the revision
    requests made since the latest authorization and the freeze steps the contract in force still
    needs (contract.pending: the baseline of its requirements; none under the owner's reviewed
    contract). None before the contract is frozen."""
    if state.checkpoint is None:
        return None
    run = ledger.head(state.progress)
    from ..job_tools import contract
    job_dir, index = state.job_dir, ledger.index(state.history)
    plan = ex._read(job_dir / "plan.json")  # always the plan of the contract in force
    record = None if run["contract"] == contract.INITIAL else ledger.get(job_dir, state.history, run["contract"])
    # The reviewed contract's plan is stored once a contract changes; until then plan.json is that plan.
    requirements = (contract.requirements_plan(job_dir, run["requirements_contract"], record)
                    if contract.plan_path(job_dir, run["requirements_contract"]).is_file() else plan)
    granted = max((item["seq"] for item in index if item["kind"] == "authorization"), default=0)
    return {"id": run["contract"], "requirements": run["requirements_contract"],
            "owner_revision": run["owner_revision"], "awaiting": run["awaiting"],
            "obligations": contract.obligations(requirements, plan, contract.baseline_durations(job_dir)),
            "revision_requests": [item["id"] for item in index if item["kind"] == "revision_request"
                                  and item["seq"] > granted],
            "refreeze": contract.pending(state)}


def _results(state):
    """What happened since the agent's last usable answer: each call with its outcome and result,
    also when rounds in between had no usable answer, and how many earlier ones the latest
    RESULTS leave out (history.jsonl lists every one). A result the journal stored as an artifact
    (a page of history) is named with the workspace file that holds it (see _workspace).

    Since means after the journal line that answer's context was made through (``through``; the
    decision line itself for a round recorded without it): an operation that ended while the agent
    answered, which that context showed running, is a result of the next round too."""
    applied = next((entry for entry in reversed(state.decisions) if entry.get("outcome") == "applied"), None)
    since = 0 if applied is None else (applied.get("result") or {}).get("through", applied["seq"])
    ops = [op for op in state.history if op.get("seq", 0) > since]
    results = [history.view(op, CALLER, full=True) for op in ops[-RESULTS:]]
    for item in results:
        if item["result"].get("stored"):
            item["result"]["file"] = "results/" + item["result"]["stored"] + ".json"
    return results, len(ops) - len(results)


def _previous(state):
    """The latest controller rounds: what each answer chose (and how far it delegated), or why it was
    not used (its errors)."""
    return [{key: (entry.get("result") or {}).get(key) for key in ("round", "outcome", "errors", "reason")}
            | {"tools": [call.get("tool") for call in (entry.get("result") or {}).get("calls") or []],
               "dropped": [[call["tool"], call["status"]] for call in (entry.get("result") or {}).get("dropped") or []]}
            | ({"follow": entry["result"]["follow"]} if (entry.get("result") or {}).get("follow") else {})
            for entry in state.decisions[-PREVIOUS:]]


def _following(state):
    """The job's latest delegation (the newest applied answer's follow, in any session) as the
    context shows it, also once a resume asks again: its round, until, max_steps and the steps it
    took, and repair when the answer had it take the job's first behavior repair; None when that
    answer did not delegate."""
    latest = next((entry for entry in reversed(state.decisions) if entry.get("outcome") == "applied"), None)
    follow = ((latest or {}).get("result") or {}).get("follow")
    if not follow:
        return None
    number = latest["result"]["round"]
    return {"round": number, "until": follow["until"], "max_steps": follow.get("max_steps") or FOLLOW_STEPS,
            "steps": len(_delegated(state, number)), **({"repair": True} if follow.get("repair") else {})}


def _message(record):
    head = "Controller round " + str(record["round"]) + ": "
    if record["outcome"] == "applied":
        tools = [call["tool"] for call in record["calls"]]
        until = (" then the mainline up to " + record["follow"]["until"]) if record.get("follow") else ""
        if not tools:
            return head + "the mainline (advice.step) up to " + record["follow"]["until"] + "."
        return head + ", ".join(tools[:6]) + (" and " + str(len(tools) - 6) + " more" if len(tools) > 6 else "") + until + "."
    if record["outcome"] in {"invalid", "unavailable"}:
        return head + "no usable answer (" + record["outcome"] + "); the advised step (" + record["default"] + ") follows."
    return ("The controller is not asked (" + record["outcome"].replace("_", " ") + "); the job follows the advice"
            " from " + record["default"] + ".")

