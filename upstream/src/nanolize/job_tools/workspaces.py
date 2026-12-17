# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implementation workspaces: independent authoring directories for parallel work.

Ported from feedback-memory's controller_workspaces. A workspace holds its own copy of the
contract in force, its knowledge and the author's self-check, and records every author call made
in it. Nothing in a workspace is a candidate. create_implementation_workspace starts a workspace
empty or from a saved candidate's files. run_workspace_agents runs wherever an author call may
start: each request has its own role and may name a scope (as run_agent's; its author is told that
other scopes are written at the same time), each workspace gets the contract in force again (a
change of contract since its last call included), and the batch is charged to the owner's limits
and sealed before any author starts. A workspace's frozen inputs are sealed whenever they are
installed (INPUTS) and compared before each call and save: changed between calls or during one,
the workspace takes no more calls. save_workspace_candidate archives a workspace's drafts as a
candidate without touching the job's current candidate or its worktree; restore_candidate,
select_candidate or merge_candidate_parts integrates such a candidate later (see authoring).
Drafts with links or unreadable files and a workspace whose frozen inputs changed are never saved.
get_workspace_status reads the workspaces' records.

run_parallel_agents (the owner's parallel mode, strategy.parallel) is one operation made of these
pieces: a workspace for each request from one base candidate, their authors at most max_agents at a
time, the drafts each changed saved as workspace candidates, and for a split their changed files
merged into one new candidate (authoring.parts_plan with on_conflict first), which becomes the
current one. The group is one author call (and for a repair group one repair round).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import re
import shutil
import time
import uuid

from .. import execution as ex
from .. import original_overlap, records, reviewer_report, rewrite
from .. import rewrite_stages as stages
from . import Refused, context, layering, ledger, operation_id, parallel_mode, read_state, tool
from .authoring import (CANDIDATE_ID, DISCARD, REASON, REQUEST, SCOPE, _drafts, _reason, authorable, clashes,
                        copy_parts, keep_drafts, left, listed, merge_mappings, merged_files, number, parts_plan, refund,
                        request, request_feedback, reseal, reviewed, role_mode, save, saved, scope_capabilities,
                        seal_frozen, spend, uncounted, unchanged_worktree)

ROOT = "implementation-workspaces"
ID = re.compile(r"workspace-[0-9a-f]{12}\Z")
MAX_REQUESTS = 20
WORKSPACE_ID = {"type": "string", "maxLength": 40}
# In the rewrite progress, so every checkpoint seals it: each workspace's frozen inputs as they were
# last installed (_inputs), by workspace id. A workspace made before nanolize sealed them has none
# until its next call installs them.
INPUTS = "workspace_inputs"
FEEDBACK = rewrite.CONTROL + "/feedback.json"  # a control input each call replaces, sealed with no workspace
GROUPS = ("split", "speculate")  # what run_parallel_agents does with what its requests wrote
# A parallel group's request: run_workspace_agents' without the workspace (each gets a new one) and
# without the reviewer role (a reviewer writes nothing a group could save), with run_agent's scope.
GROUP_REQUEST = {"role": {**REQUEST["role"], "enum": [role for role in REQUEST["role"]["enum"] if role != "reviewer"]},
                 **{key: value for key, value in REQUEST.items() if key != "role"}, "scope": SCOPE}


def _frozen(state):
    return None if state.checkpoint else "Implementation workspaces need the frozen contract (seal_contract first)"


def authors_at_once(config):
    """How many author calls of one batch may run at once: parallel mode's max_agents while its owner
    switched it on (job_tools.parallel_mode), else the owner's max_parallel_agents (1 for a job saved
    without one)."""
    mode = parallel_mode(config)
    return mode["max_agents"] if mode else config.get("strategy", {}).get("max_parallel_agents", 1)


def _directory(job_dir, workspace_id):
    directory = job_dir / ROOT / str(workspace_id)
    return directory if ID.fullmatch(str(workspace_id)) and (directory / "record.json").is_file() else None


def _digest(files):
    return records.digest({name: digest for name, digest in files.items() if name != FEEDBACK})


def _inputs(directory):
    """The digest of a workspace's frozen inputs (rewrite.control_snapshot: its contract, knowledge
    and the notice of the verifier's paths) without the feedback each call replaces. A link, a hard
    link or a directory among them is a change (execution.CheckpointInvalid)."""
    return _digest(rewrite.control_snapshot(directory / "authoring"))


def _installed(state):
    """The digest a workspace's frozen inputs have while they are the contract in force's: the job's
    own, as its committed checkpoint sealed them (contract.install_controls writes the same files)."""
    files = (state.checkpoint or {}).get("authoring_files") or {}
    return _digest({name: digest for name, digest in files.items() if rewrite.is_control_input(name)})


def _usable(directory, state=None):
    """Why a workspace cannot take another author call or be adopted, or None. Its frozen inputs
    must be as they were installed: an author call that changed them is on its record, and one
    that differs from what the job's ``state`` sealed for them (INPUTS) changed between calls.
    Inputs that are the contract in force's are unchanged too: a stop between their installation
    and its seal leaves them so (run_workspace_agents)."""
    authoring = directory / "authoring"
    control = authoring / rewrite.CONTROL
    if any(path.is_symlink() or not path.is_dir() for path in (directory, authoring, control)):
        return "has a redirected or missing authoring directory"
    calls = ex._read(directory / "record.json")["calls"]
    if any(call.get("tampered") for call in calls):
        return "had its frozen inputs changed"
    from .contract import inputs_lock
    try:
        # Not while a call installs them again (_install): a round's context and get_workspace_status run
        # beside a background batch, and read them whole or not at all.
        with inputs_lock(authoring):
            found = _inputs(directory)
    except ex.CheckpointInvalid:
        return "had its frozen inputs changed"
    sealed = (state.progress.get(INPUTS) or {}).get(directory.name) if state is not None else None
    if sealed is not None and found not in (sealed, _installed(state)):
        return "had its frozen inputs changed"
    return None


def _install(ctx, directory, plan):
    """Give a workspace the contract in force (``plan``, plan.json) as the job's own gets it at each
    change of contract: its contract, knowledge and the author's self-check (contract.install_controls).
    Returns the digest of its frozen inputs as installed, which the caller seals (INPUTS)."""
    from . import contract
    contract.install_controls(ctx.job_dir, plan, directory / "authoring")
    return _inputs(directory)


def _copy(source, target, names):
    for name in names:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target / name, follow_symlinks=False)


def _create(ctx, reason, start, source, names, group=None):
    """A new workspace holding the generated files ``names`` of ``source``, with the contract in
    force, its knowledge and the self-check of its requirements (_install); its frozen inputs are
    sealed with the job's progress (INPUTS). ``group``: the parallel group it is made for, which its
    record names (run_parallel_agents)."""
    workspace_id = "workspace-" + uuid.uuid4().hex[:12]
    directory = ctx.job_dir / ROOT / workspace_id
    directory.mkdir(mode=0o700, parents=True)
    plan = ctx.read("plan.json")
    # Its contract and knowledge are installed once, below (_install). rewrite.make_workspace wrote them here
    # first, from compilations of its own, and the installation then replaced them with the same bytes.
    rewrite.empty_workspace(directory / "authoring")
    # The verifier's paths by name, written from what the job froze: never copied from the job's own
    # workspace, which its author can write to (a rewritten notice, a link to a file of the verifier).
    sealed = ctx.read("rewrite-state.json")
    rewrite.install_verifier_files(directory / "authoring", sealed["protected_files"], ctx.read("baseline-result.json"),
                                   sealed.get("frozen_test_modules", ()), sealed.get("verifier_tokens"),
                                   sealed.get("designed_test_directories", ()))
    _copy(source, directory / "authoring", names)
    progress = ex._progress(ctx.config)
    progress.setdefault(INPUTS, {})[workspace_id] = _install(ctx, directory, plan)
    ex._save(directory / "record.json", {"id": workspace_id, "reason": " ".join(reason.split()), "start": start,
                                         "created_at": ex._now(), "calls": [], **({"group": group} if group else {})})
    try:
        reseal(ctx, progress)
    except ex.CheckpointInvalid:
        # The job's own frozen inputs changed (its author rewrote them, or left a link there): no checkpoint
        # may seal the job as it is now, and the job stops at its own next author call. The workspace is
        # made all the same, from what the job froze; its inputs are sealed at its first call, which
        # installs the contract in force first, as for a workspace made before inputs were sealed.
        pass
    return {"outcome": "created", "workspace_id": workspace_id, "start": start, "files": len(names)}


@tool("create_implementation_workspace", "rewrite", "Create an independent implementation workspace with "
      "the frozen contract and knowledge, empty or starting from a saved candidate's generated files (candidate_id). "
      "The job's own drafts, candidate and worktree stay as they are.",
      params={"reason": REASON, "candidate_id": {**CANDIDATE_ID, "type": ["string", "null"]}},
      required=("reason",), requires=_frozen, effects="write_state", neutral=True)
def create_implementation_workspace(ctx, reason, candidate_id=None):
    reason = _reason(reason)
    if candidate_id is None:
        return _create(ctx, reason, "empty", ctx.job_dir, [])
    candidate, archive = saved(ctx, candidate_id)
    return _create(ctx, reason, candidate_id, archive, sorted(candidate["archive"]["files"]))


def _known(ctx, requests):
    """The ids and directories of the workspaces a batch names: each once, each usable (its frozen
    inputs as the job sealed them, see _usable)."""
    ids = [request["workspace_id"] for request in requests]
    if len(set(ids)) != len(ids):
        raise Refused("A batch names each workspace once")
    directories = []
    for value in ids:
        directory = _directory(ctx.job_dir, value)
        if directory is None:
            raise Refused("Unknown workspace: " + value)
        problem = _usable(directory, ctx.state)
        if problem:
            raise Refused(value + " " + problem)
        directories.append(directory)
    return ids, directories


def _asked(ctx, item):
    """The author request of one of a batch's requests (``item``), made as run_agent makes its own
    (request). A request that names a scope is for that scope's capabilities, refused as run_agent's
    is (authoring.scope_capabilities) with the workspace named, and its author's feedback names the
    scope."""
    capabilities, scope = item.get("capabilities"), item.get("scope")
    if scope:
        try:
            capabilities = scope_capabilities(ctx, scope, capabilities)
        except Refused as refused:
            raise Refused(item["workspace_id"] + ": " + str(refused)) from None
    asked = request(ctx, item.get("role", "implement"), item.get("instructions"), capabilities, item.get("issue_ids"))
    if scope:
        asked["scope"] = scope
    return asked


def _across(ctx, asked):
    """Whether the author requests ``asked``, which run at the same time, name scopes of more than
    one dependency layer of the job's plan (scopes.across_layers): each scope's author is then told
    one sentence more (scopes.brief). Requests that name no scope, one scope or scopes of one layer
    read what they always did."""
    from ..scopes import across_layers
    names = [item.get("scope") for item in asked]
    return len({name for name in names if name}) > 1 and across_layers(ctx.read("plan.json"), names)


def _beside(ctx, asked):
    """For each of the author requests ``asked``, which run at the same time: the other scopes that
    requests for a first draft name (ids, in the requests' order), or None. Only in a job whose owner
    switched the parallel mode on, and only for a request that names a scope while another names another:
    the brief of its first draft then names them (scopes.brief: ``written_beside``), and the index
    of its lent files says which files of theirs and its own are written without a sight of each
    other (source_reference.unseen). The gate is the group of the call, not its layers: scopes of
    one layer written at once do not see each other's work either. A job without the mode, whose
    mainline writes by layer and whose controller may still make such a batch, reads what it
    always did."""
    if parallel_mode(ctx.config) is None:
        return [None] * len(asked)
    # Only the scopes whose request writes a first draft: a repair, an optimization or a review of a scope
    # starts from that scope's written files and changes little of them, so a first draft beside it reads
    # what is there. Before, every request's scope counted: a first draft beside a repair of a written scope
    # was told to write against the original of a file its workspace holds rewritten, and the repair's
    # author, who is told nothing of this, was not told the opposite.
    names = [item.get("scope") if item.get("role", "implement") == "implement" else None for item in asked]
    return [[other for other in dict.fromkeys(names) if other and other != name] or None if name else None
            for name in names]


def _batch(ctx, calls, parallel, message=None):
    """Run the prepared author calls (workspace id, directory, mode, instruction, role), ``parallel`` at a
    time; the rest wait for one to end. ``message``: what the job's event says (a parallel group's)."""
    config, job_dir = ctx.config, ctx.job_dir
    ex._event(job_dir, "workspace_agents", message or str(len(calls)) + " author call" + ("s" if len(calls) > 1 else "")
              + " in implementation workspaces, " + str(parallel) + " at a time.")
    deadline, submitted = ex._work_deadline(config), []
    try:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            try:
                for call in calls:
                    submitted.append(pool.submit(_author, config, deadline, ctx.save, *call))
                results = [call.result() for call in submitted]
            except BaseException:
                _ended(submitted)
                raise
    finally:
        if Path(config["runner_argv"][0]).name == "codex":  # entries Codex wrote while another call cleaned up
            from ..codex_trust import forget_job_trust
            forget_job_trust([job_dir / ROOT])
    return {"outcome": "done" if all(item["status"] == "completed" for item in results) else "partial",
            "calls": results}


@tool("run_workspace_agents", "rewrite", "Call the owner's author once in each of up to 20 implementation workspaces, "
      "at most max_parallel at a time (never more than the owner's max_parallel_agents, or parallel mode's "
      "max_agents while it is on). Each request names its workspace and may give a role (implement, repair, "
      "optimize, reviewer), instructions, a scope (as run_agent's: the call is for that scope's capabilities, and its "
      "author is told that other scopes are written at the same time) and the capabilities or issue ids it targets. "
      "A reviewer's report comes back as review in its call's result. "
      "Each call is one author attempt, counted before any author starts; a failed or rejected call keeps every "
      "workspace's drafts. Each call's result carries run_agent's fields (outcome, role, mode, exit_code, changes, "
      "counted, a rejection's reason and codes) beside the workspace's. Nothing becomes a candidate: "
      "save_workspace_candidate saves a workspace's drafts.",
      params={"requests": {"type": "array", "minItems": 1, "maxItems": MAX_REQUESTS, "items": {
                  "type": "object", "additionalProperties": False, "required": ["workspace_id"],
                  "properties": {"workspace_id": WORKSPACE_ID, **REQUEST, "scope": SCOPE}}},
              "max_parallel": {"type": ["integer", "null"], "minimum": 1, "maximum": 8}},
      required=("requests",), requires=authorable, effects="invoke_runner write_state", neutral=True)
def run_workspace_agents(ctx, requests, max_parallel=None):
    config = ctx.config
    ids, directories = _known(ctx, requests)
    allowed = authors_at_once(config)
    if max_parallel is not None and max_parallel > allowed:
        raise Refused("The owner allows " + str(allowed) + " author call" + ("" if allowed == 1 else "s") + " at a time")
    asked = [_asked(ctx, item) for item in requests]
    for value, directory, item in zip(ids, directories, asked):
        if item["role"] == "reviewer" and stages.unreadable_drafts(directory / "authoring"):
            # A reviewer's drafts are copied before it starts, so that what it changes can be discarded (_author).
            raise Refused(value + " holds drafts that cannot be read, so no reviewer can start from them: an author "
                          "call of another role there can remove or rewrite them, or create_implementation_workspace "
                          "starts a new workspace from a saved candidate")
    progress = ex._progress(config)
    # A request for a scope: its author is told that other scopes are written at the same time (scopes.brief),
    # and where the batch's scopes lie in more than one layer, the author of a first draft whose it is to copy
    # the text a lent file holds.
    across = _across(ctx, asked)
    feedback = [request_feedback(ctx, item, authoring=directory / "authoring",
                                 previous=_previous(ex._read(directory / "record.json")["calls"]), concurrent=True,
                                 across=across, beside=others)
                for directory, item, others in zip(directories, asked, _beside(ctx, asked))]
    # Charged like any author call and sealed before any author starts, so neither a resume nor a
    # stop refunds a call. The job's own drafts and candidate stay bound as they were. Each workspace
    # gets the contract in force (a change of contract since its last call included), and what was
    # installed is sealed with the charge.
    modes = [role_mode(ctx, item["role"]) for item in asked]
    spend(config, progress, [item["role"] for item in asked], modes)
    plan = ctx.read("plan.json")
    for value, directory in zip(ids, directories):
        progress.setdefault(INPUTS, {})[value] = _install(ctx, directory, plan)
    reseal(ctx, progress)
    for directory, item in zip(directories, feedback):
        ex._save(directory / "authoring" / rewrite.CONTROL / "feedback.json", item)
    result = _batch(ctx, [(value, directory, mode, item["instructions"], item["role"])
                          for value, directory, mode, item in zip(ids, directories, modes, asked)],
                    min(max_parallel or allowed, len(requests)))
    given_back = [(item["role"], mode) for item, mode, call in zip(asked, modes, result["calls"])
                  if call.get("time_limited") or call.get("unavailable")]
    if given_back:
        progress = ex._progress(config)
        refund(progress, [role for role, _ in given_back], [mode for _, mode in given_back])
        reseal(ctx, progress)
        ctx.settled = result  # a batch that stops its job below keeps on its line which calls were given back
    refused = next((call["problem"] for call in result["calls"] if call.get("unavailable")), None)
    if refused:
        # As for a call of the job's own (run_agent): asking again would only spend time, so the job
        # pauses until its owner resumes it. Every call of the batch is on record by now.
        raise ex.RunnerOutputRejected("The rewrite runner " + refused + "; resume the job once the runner can run again.",
                                      "runner_unavailable")
    return result


def _ended(calls):
    """After a stop, start no more author calls and wait until every started one has ended (each
    runner stops at a cancellation or the deadline), also when another stop interrupts the wait:
    the tool's journal line is written once it raises, and a call that ended after it would save
    its receipt behind the line's back. (A pool's own join cannot be repeated: Python 3.11 counts
    an interrupted thread join as ended.)"""
    for call in calls:
        call.cancel()  # only one that has not started
    while True:
        try:
            wait(calls)
            return
        except BaseException:  # another stop: the one already raised is what the tool reports
            continue


def _previous(calls):
    """A workspace's last author call, for its author's handoff."""
    if not calls:
        return None
    call = calls[-1]
    return {"workspace_call": len(calls), "mode": call.get("mode"), "exit_code": call.get("exit_code"),
            "status": call.get("status"), "author_called": True}


def _author(config, deadline, save, workspace_id, directory, mode, instruction, role=None):
    """One author call in one workspace; any problem with its output is this call's result, never
    the job's. Its receipt is saved as soon as it returns, so a stop during a later call of the
    batch still leaves every finished call on record. A reviewer (``role``) changes no generated
    file: what it changed is discarded and the call is rejected. What it reports (reviewer_report)
    is part of its call, whatever the call's status."""
    authoring, kept, log = directory / "authoring", directory / "drafts-before", directory / "runner.log"
    started, exit_code, problem, tampered = time.time(), None, None, False
    code = None  # the problem's reason code, as a rejected run_agent call names it
    log_start, unavailable = log.stat().st_size if log.is_file() else 0, None
    try:
        before = stages.generated_files(authoring)
    except (OSError, ValueError):
        before = {}
    if role == "reviewer":
        shutil.rmtree(kept, ignore_errors=True)  # an earlier review's
        stages.save_drafts(authoring, kept)
        reviewer_report.clear(authoring)  # a report is this call's: what stands in its place goes first
    try:
        exit_code = ex._run_runner(config, deadline, authoring=authoring, log_path=log, mode=mode)
        problem = ex._authoring_repository_problem(authoring)
        if problem is not None:
            ex._reset_authoring_repository(authoring)
            problem, code = "changed its authoring repository (" + problem + ")", "authoring_repository_changed"
    except ex.RunnerArgvRefused:
        raise  # the owner's frozen runner configuration, not this workspace
    except ex.CheckpointInvalid:  # the author changed this workspace's frozen contract, knowledge or feedback
        problem, tampered, code = "changed the workspace's frozen inputs", True, "workspace_inputs_changed"
    except (OSError, ValueError) as error:
        problem, code = "left an unusable authoring repository: " + str(error)[:200], "authoring_repository_unusable"
    review, report = (reviewer_report.take(config, authoring, ex._read(Path(config["job_dir"]) / "plan.json")["selection"]["kept"],
                                           before) if role == "reviewer" else (None, None))
    try:
        after = stages.generated_files(authoring)
    except (OSError, ValueError):
        after, problem, code = None, problem or "left links or unreadable generated files", code or "unreadable_drafts"
    if role == "reviewer" and after != before:
        stages.discard_drafts(authoring, kept, directory / "rejected-output")
        after = stages.generated_files(authoring)
        if not tampered:
            problem, code = "changed generated files as a reviewer; the changes were discarded", "reviewer_changed_files"
    if problem is None and exit_code not in (0, None) and after == before:
        # The runner could not run (its account's limit, a session the model service refused): no call
        # of the owner's limit, and the job stops once the batch has ended (run_workspace_agents).
        unavailable = ex._runner_unavailable(config, log_start, log)
        problem = unavailable and "could not run: " + unavailable
        code = "runner_unavailable" if unavailable else None
    status = "rejected" if problem else "completed" if exit_code == 0 else "failed"
    from ..controller_memory import changes
    changed = changes(before, after or {})
    # Stopped at nanolize's time limit with drafts: they stay in the workspace, and the call is not
    # counted (authoring.uncounted; run_workspace_agents gives it back).
    limited = uncounted(exit_code, after is not None and after != before, problem is not None) and role != "reviewer"
    # The fields of run_agent's result beside the workspace's own: the outcome, a call given back to the
    # owner's limits (counted false) and a rejection's reason code (and codes, as run_agent names them).
    call = {"workspace_id": workspace_id, "status": status, "outcome": status, "exit_code": exit_code, "mode": mode,
            **({"role": role} if role else {}), **({"time_limited": True} if limited else {}),
            **({"unavailable": True} if unavailable else {}),
            **({"counted": False} if limited or unavailable else {}),
            **({"reason": code or "rejected", "codes": [code or "rejected"]} if status == "rejected" else {}),
            "problem": problem, "instruction": instruction, "changes": changed["counts"],
            "generated_sha256": None if after is None else records.digest(after),
            "seconds": round(time.time() - started, 3), **reviewed(save, review, report, workspace_id=workspace_id)}
    if after and role != "reviewer" and not problem and original_overlap.setting(config) is not None:
        # How much of this workspace's drafts is the original line for line: told once the job tells
        # its authors, or when these drafts by themselves would turn that on (a workspace is judged
        # by itself; it does not change what the job tells).
        found = original_overlap.measure(config, authoring, after)
        told = original_overlap.of_call(
            config, None, found, before, after,
            told=original_overlap.active(config, ex._progress(config)) or original_overlap.triggers(config, found))
        if told:
            call["original_overlap"] = told
    record = ex._read(directory / "record.json")
    record.pop("overlap_refused_sha256", None)  # an author call ended: a refused save has had the call it waited for
    record["calls"].append({**call, "files": changed["files"], "time": ex._now(), "tampered": tampered})
    ex._save(directory / "record.json", record)
    save("agent", {**call, "changes": changed, "source": "workspace_author"})  # the shape of every author receipt
    return call


def _status(directory, running, state, groups=()):
    """One workspace's record as get_workspace_status shows it; ``running`` names the workspaces whose
    author call a running batch has not returned yet (a call is recorded when its author returns), and
    ``groups`` the running parallel groups (their operation ids), whose workspaces the group made."""
    saved_record, problem = ex._read(directory / "record.json"), _usable(directory, state)
    group = (saved_record.get("group") or {}).get("operation")
    return {**{key: saved_record.get(key) for key in ("id", "reason", "start", "created_at")},
            "usable": problem is None, "problem": problem,
            "running": directory.name in running or (group is not None and group in groups and not saved_record["calls"]),
            "calls": saved_record["calls"]}


@tool("get_workspace_status", "rewrite", "Read the implementation workspaces: why each was created, what it started "
      "from, whether it can take another author call or be saved, and every author call made in it. Give "
      "workspace_id for one workspace.",
      params={"workspace_id": {**WORKSPACE_ID, "type": ["string", "null"]}}, effects="read_state", neutral=True)
def get_workspace_status(ctx, workspace_id=None):
    root = ctx.job_dir / ROOT
    if workspace_id is None:
        found = [path for path in (root.iterdir() if root.is_dir() else []) if (path / "record.json").is_file()]
    elif _directory(ctx.job_dir, workspace_id) is None:
        raise Refused("Unknown workspace: " + workspace_id)
    else:
        found = [root / workspace_id]
    running = {request["workspace_id"] for op in ctx.state.history
               if op["tool"] == "run_workspace_agents" and op["status"] == "running"
               for request in op["params"]["requests"]}
    groups = {operation_id(op) for op in ctx.state.history if op["tool"] == "run_parallel_agents"
              and op["status"] == "running"}
    return {"outcome": "ok", "workspaces": sorted((_status(path, running, ctx.state, groups) for path in found),
                                                  key=lambda item: item["created_at"])}


@tool("save_workspace_candidate", "rewrite", "Save an implementation workspace's drafts as a candidate without "
      "changing the job's current candidate or its worktree. The saved candidate was never integrated: "
      "restore_candidate or select_candidate integrates all of it, merge_candidate_parts chosen files, and the "
      "result needs its own evidence unless the same files were observed before under the same contract, revisions "
      "and check environment (and the owner left evidence_reuse on).",
      params={"workspace_id": WORKSPACE_ID, "reason": REASON}, required=("workspace_id", "reason"), requires=_frozen,
      effects="write_state", neutral=True)
def save_workspace_candidate(ctx, workspace_id, reason):
    candidate = _keep(ctx, workspace_id, _reason(reason))
    return {"outcome": "saved", "candidate_id": candidate["id"], "workspace_id": workspace_id,
            "files": len(candidate["archive"]["files"]), "current_candidate": ledger.candidate(ctx.state)}


def _keep(ctx, workspace_id, reason, **made):
    """Save the drafts of the workspace ``workspace_id`` as a candidate that was never integrated
    (save_workspace_candidate; ``made`` adds to how its record says it was made) and return its
    record. Refused, before anything changes, for a workspace that is not usable (_usable), holds no
    generated file or links, and for drafts over the owner's limits on what repeats the original."""
    _, (directory,) = _known(ctx, [{"workspace_id": workspace_id}])
    drafts = _drafts(directory / "authoring", workspace_id)
    if not drafts:
        raise Refused(workspace_id + " holds no generated file")
    if original_overlap.setting(ctx.config) is not None:
        # Drafts over the limits are not saved, as the job's own are not (authoring.save): once the job
        # tells its authors, or when these drafts by themselves would turn that on. Only so many
        # saves of one workspace are refused (max_rewrites), counted in its record for good.
        record = ex._read(directory / "record.json")
        found = original_overlap.measure(ctx.config, directory / "authoring", drafts)
        refusal = (original_overlap.rejection(ctx.config, found)
                   if original_overlap.active(ctx.config, ex._progress(ctx.config))
                   or original_overlap.triggers(ctx.config, found) else None)
        # The same drafts as at the last refusal: no author call wrote since, so it stands and counts no
        # further time. Else only so many refusals, and none when no author call can follow.
        same = record.get("overlap_refused_sha256") == records.digest(drafts)
        from .authoring import _call_possible
        if refusal is not None and _call_possible(ctx.config, ex._progress(ctx.config)) and (
                same or record.get("overlap_refusals", 0) < original_overlap.setting(ctx.config)["max_rewrites"]):
            ex._save(directory / "record.json", {**record, "overlap_refused_sha256": records.digest(drafts),
                                                 "overlap_refusals": record.get("overlap_refusals", 0) + (not same)})
            raise Refused(workspace_id + ": " + refusal["message"] + " Functions to write again: "
                          + ", ".join(item["path"] + ":" + item["function"] + " " + str(item["percent"]) + "%"
                                      for item in refusal.get("listed_functions", [])[:12]))
    calls = ex._read(directory / "record.json")["calls"]
    made = {"by": "workspace", "mode": calls[-1].get("mode") if calls else None,
            "workspaces": [{"workspace_id": workspace_id, "files": len(drafts)}], "reason": reason, **made}
    progress = ex._progress(ctx.config)
    candidate = ledger.archive(ctx.job_dir, progress, number(ctx), made, None, drafts=directory / "authoring")
    reference = ledger.record(ctx.job_dir, ctx.state.history, progress, candidate)
    reseal(ctx, progress)  # the head names the record until the journal does (see ledger.record)
    ctx.saved.append(reference)
    return candidate


def _parallel(state):
    """run_parallel_agents' requirement: a controller job whose owner switched the parallel mode on
    (job_tools.parallel_mode), where an author call may start (authorable). One call runs without
    the mode: a layer of a first implementation (_layer_call)."""
    if parallel_mode(state.config) is None:
        return "The parallel mode is not on (the owner's strategy.parallel.enabled)"
    if not ledger.enabled(state.config):
        return "Only a controller job runs parallel groups"
    return authorable(state)


def _layer_call(state, params):
    """Whether a call of run_parallel_agents runs although the owner's parallel mode is off: the
    scopes of one layer of a first implementation, written at once (job_tools.layering): a split of
    implement requests that each name a scope and nothing else, in a controller job where an
    author call may start. The mainline makes this call in every controller job, since no
    controller round comes before the first full comparison and nobody else would cut the
    selection into scopes (strategies.advice._layer). Repairs in a group, requests by capability
    or with instructions, and versions side by side stay the mode's."""
    requests = params.get("requests")
    return (layering(state.config) is not None and ledger.enabled(state.config) and authorable(state) is None
            and params.get("group") == "split" and params.get("base") is None
            and isinstance(requests, list) and len(requests) >= 2
            and all(isinstance(item, dict) and item.get("role", "implement") == "implement"
                    and isinstance(item.get("scope"), str) and not set(item) - {"role", "scope"}
                    for item in requests))


def _same(authoring, record):
    """Whether the drafts in ``authoring`` are exactly the generated files and modes of the candidate
    ``record`` (None: no file at all)."""
    files, held = stages.generated_files(authoring), record["archive"] if record else {"files": {}, "modes": {}}
    return files == held["files"] and all((authoring / name).stat().st_mode & 0o777 == held["modes"].get(name)
                                          for name in files)


def _unsaved(entry, directory, base):
    """Why the drafts of a group's request (``entry``, in the workspace ``directory``) are not saved
    before any save is tried: its author call was rejected, or it changed no file of ``base``."""
    if entry["status"] == "rejected":
        return "its author call was rejected (" + entry["reason"] + ")"
    try:
        unchanged = _same(directory / "authoring", base)
    except (OSError, ValueError):
        return None  # links or unreadable drafts: the save refuses them, and says so
    return "its author changed no file of " + (base["id"] if base else "the empty start") if unchanged else None


def _split(ctx, base, entries, kept, reason, mode):
    """Merge what a split group's saved requests changed since ``base`` (its record; None: no candidate)
    into the job's next candidate, its current one: base's files, and over them the files each request
    added or changed, in request order (parts_plan with on_conflict first: the earlier request keeps a
    path two of them changed with other bytes). Nothing is deleted. Returns the result's fields of a
    split: conflicts and deleted by request numbers, rerun (the requests that lost a path) and the
    merge's own result, or why there was nothing to merge."""
    authoring = ctx.job_dir / "authoring"
    taken = [entry for entry in entries if entry["candidate_id"]]
    numbers = [entry["request"] for entry in taken]
    # Each request's files: what it changed since base, or without a base all it holds. Never the report mapping,
    # which every author writes: the merge combines the requests' mappings (merge_mappings), so no request is
    # written again because another one's author also updated that file.
    parts = [{"candidate_id": entry["candidate_id"], **({"changed_since": base["id"]} if base else {
                  "paths": merged_files(sorted(kept[entry["candidate_id"]]["archive"]["files"]))})}
             for entry in taken]
    try:
        plan, conflicts, deleted = parts_plan(ctx, parts, "first") if parts else ([], [], [])
    except Refused as refusal:  # never once the group was charged: a blocked line would hide what it spent
        return {"candidate_id": None, "conflicts": [], "rerun": [], "deleted": [], "outcome": "no_candidate",
                "merge": {"outcome": "blocked", "reason": str(refusal)}}
    conflicts = [{"path": item["path"], "kept": numbers[item["kept"] - 1],
                  "dropped": [numbers[index - 1] for index in item["dropped"]]} for item in conflicts]
    deleted = [{"path": item["path"], "requests": [numbers[index - 1] for index in item["parts"]]} for item in deleted]
    rerun = sorted({index for item in conflicts for index in item["dropped"]})
    fields = {"candidate_id": None, **listed("conflicts", conflicts), "rerun": rerun, **listed("deleted", deleted)}
    claimed = {name for _, _, names in plan for name in names}
    held = base["archive"] if base else {"files": {}, "modes": {}}
    # Drafts that hold base's files stay as they are, with what else they hold that is no generated file (a
    # directory an author left empty), which merge_candidate_parts reads too; other drafts are replaced first.
    same = bool(claimed) and _same(authoring, base)
    blocked = clashes(held["files"], claimed) or (clashes(authoring, claimed) if same else [])
    if not claimed or blocked:
        # Nothing to copy: no request's drafts were saved (each one's not_saved says why: a rejected call, no file of
        # base changed, a refused save), or the saved ones only removed files of base, which a merge never does.
        why = ("A file and a directory of the same name would meet at: " + ", ".join(blocked[:5]) if claimed else
               "No request's drafts were saved to merge: each request's not_saved says why" if not taken else
               "The saved requests added or changed no file of " + (base["id"] if base else "the empty start")
               + ", and a merge deletes none: deleted lists the files they removed")
        return {**fields, "outcome": "no_candidate", "merge": {"outcome": "blocked", "reason": why}}
    seal_frozen(ctx)  # as a merge does before it replaces the drafts
    progress = ex._progress(ctx.config)
    if not same:
        # The drafts hold other files (a refused save's, or what discard_drafts gives up): the split's
        # candidate is base's files and what its requests changed.
        if base:
            ledger.restore(ctx.job_dir, ctx.state.history, progress, base["id"])
        else:
            stages.clear_drafts(authoring)
    copy_parts(authoring, plan, replace=True)  # also over a draft its author left read-only, which base may hold
    merge_mappings(ctx, authoring, parts, plan)
    progress.pop("author_call", None)  # the drafts are no author call's any more
    merged = [{"candidate_id": part["candidate_id"], "request": index, "files": len(names),
               **({"changed_since": part["changed_since"]} if "changed_since" in part else {})}
              for index, part, (_, _, names) in zip(numbers, parts, plan)]
    ex._event(ctx.job_dir, "restoring", "Combining the files a parallel group's authors changed, without invoking an "
              "author.", attempt=number(ctx))
    made = save(ctx, "merge", reason, progress, copied=set(held["files"]) | claimed, mode=mode, parts=merged,
                group={"operation": ctx.operation, "kind": "split"})
    whole = all(entry["status"] == "completed" and entry["candidate_id"] for entry in entries) and not rerun
    return {**fields, "outcome": "rejected" if made["outcome"] == "rejected" else "done" if whole else "partial",
            "candidate_id": made.get("candidate_id"), "merge": {**made, "parts": merged}}


@tool("run_parallel_agents", "rewrite", "Run a parallel group while the owner's parallel mode is on: 2 to 20 author "
      "requests of one role (each with instructions, capabilities, issue_ids or a scope), each in a new implementation "
      "workspace that starts from base (a saved candidate; the current one when null, none before the first), at most "
      "the owner's max_agents at a time while the rest wait. Each workspace's drafts that changed are saved as a "
      "workspace candidate. split then merges, into one new candidate that becomes the current one, base's files and "
      "every file each request added or changed, in request order: the earlier request keeps a path two of them "
      "changed with other bytes (conflicts: path, kept, dropped, by request numbers from 1; rerun lists the requests "
      "that lost a path), and no file is deleted (deleted lists those a request removed). The requests' report "
      "mappings are combined and are never such a path. speculate, with at most the "
      "owner's speculation requests, changes no candidate: candidates lists the saved versions. The group is one "
      "author attempt (a repair group also one repair round, an optimize group one optimization attempt), charged "
      "before any author starts; every session's tokens count. Each "
      "request's result carries run_workspace_agents' call fields, its request number, candidate_id and, when its "
      "drafts were not saved, not_saved. A split replaces the drafts: it is blocked while an author call's drafts wait "
      "for a save, unless discard_drafts.",
      params={"requests": {"type": "array", "minItems": 2, "maxItems": MAX_REQUESTS, "items": {
                  "type": "object", "additionalProperties": False, "properties": GROUP_REQUEST}},
              "group": {"type": "string", "enum": list(GROUPS),
                        "description": "split: merge what the requests changed into one new candidate, the current "
                                       "one. speculate: keep each request's version as a candidate of its own."},
              "base": {**CANDIDATE_ID, "type": ["string", "null"],
                       "description": "The saved candidate every workspace starts from; null: the current candidate "
                                      "(no file before the first)."},
              "reason": REASON,
              "discard_drafts": {**DISCARD, "description": "A split replaces the drafts, also those of an author call "
                                 "that no save has taken yet; without it such drafts make a split blocked."}},
      required=("requests", "group", "reason"), requires=_parallel, waived=_layer_call,
      effects="invoke_runner write_state")
def run_parallel_agents(ctx, requests, group, reason, base=None, discard_drafts=False):
    config, authoring = ctx.config, ctx.job_dir / "authoring"
    # The parallel mode's settings, or those of a layer written without the mode (_layer_call waived the requirement).
    reason, settings = _reason(reason), layering(config)
    if group == "speculate" and len(requests) > settings["speculation"]:
        raise Refused("The owner's parallel mode lets a group speculate with at most " + str(settings["speculation"])
                      + " version" + ("" if settings["speculation"] == 1 else "s") + " (strategy.parallel.speculation)")
    roles = sorted({item.get("role", "implement") for item in requests})
    if len(roles) > 1:
        raise Refused("A parallel group is one author call, so its requests share one role (these name "
                      + " and ".join(roles) + ")")
    role, asked = roles[0], []
    for index, item in enumerate(requests, 1):
        scope, capabilities = item.get("scope"), item.get("capabilities")
        try:  # as run_agent makes its own (a scope's capabilities, authoring.scope_capabilities), its number named
            if scope:
                capabilities = scope_capabilities(ctx, scope, capabilities)
            asked.append({**request(ctx, role, item.get("instructions"), capabilities, item.get("issue_ids")),
                          **({"scope": scope} if scope else {})})
        except Refused as refusal:
            raise Refused("Request " + str(index) + ": " + str(refusal)) from None
    base = ledger.candidate(ctx.state) if base is None else base
    record, archive = saved(ctx, base) if base is not None else (None, None)
    if group == "split":  # its candidate replaces the drafts and the worktree's candidate
        unchanged_worktree(ctx, ctx.checkpoint)
        _drafts(authoring, "The job's authoring workspace")
        keep_drafts(ctx, discard_drafts)
    # The group's mode, as run_agent's call of its role would have it on the candidate the group starts from: a
    # repair group on a candidate whose performance comparison failed is one performance repair, charged to that
    # counter and no repair round. A group that starts from another candidate than the job's current one is
    # judged by that candidate's evidence, not by the current one's (role_mode's base).
    mode = role_mode(ctx, role, base)
    spend(config, deepcopy(ex._progress(config)), [role], [mode])  # what the owner's limits refuse, before anything is made
    # A workspace for each request from base, each with the contract in force and its inputs sealed (_create).
    ids = [_create(ctx, reason, base or "empty", archive if record else ctx.job_dir,
                   sorted(record["archive"]["files"]) if record else [],
                   group={"operation": ctx.operation, "kind": group, "request": index})["workspace_id"]
           for index in range(1, len(asked) + 1)]
    directories = [ctx.job_dir / ROOT / identity for identity in ids]
    # A split's request for a scope: its author is told that other scopes are written at the same time
    # (scopes.brief), as a workspace batch's is, and the author of a first draft the same of scopes of more than
    # one layer (_across: never the mainline's layer of a first implementation; a repair group's requests read
    # nothing more). A speculating group's versions each write the same code.
    split = group == "split"
    across = split and _across(ctx, asked)
    feedback = [request_feedback(ctx, item, authoring=directory / "authoring", concurrent=split, base=base, across=across,
                                 beside=others if split else None)
                for directory, item, others in zip(directories, asked, _beside(ctx, asked))]
    # One author call of the owner's limits for the group (and a repair group's one repair round), charged and sealed
    # before any author starts, as for any author call; every session's tokens count as it reports them.
    progress = ex._progress(config)
    spend(config, progress, [role], [mode])
    reseal(ctx, progress)
    for directory, item in zip(directories, feedback):
        ex._save(directory / "authoring" / rewrite.CONTROL / "feedback.json", item)
    width = min(settings["max_agents"], len(asked))
    batch = _batch(ctx, [(identity, directory, mode, item["instructions"], role)
                         for identity, directory, item in zip(ids, directories, asked)], width,
                   message="A parallel group (" + group + ") of " + str(len(asked)) + " author sessions in "
                           "implementation workspaces, " + str(width) + " at a time.")
    calls = batch["calls"]
    # Given back only when no session counted: each stopped at nanolize's time limit with drafts, or
    # could not run (authoring.uncounted, the runner's limit).
    given_back = all(call.get("time_limited") or call.get("unavailable") for call in calls)
    if given_back:
        progress = ex._progress(config)
        refund(progress, [role], [mode])
        reseal(ctx, progress)
    entries = [{"request": index, **({"scope": item["scope"]} if "scope" in item else {}),
                **{key: value for key, value in call.items() if key != "counted"}, "candidate_id": None}
               for index, (item, call) in enumerate(zip(asked, calls), 1)]
    result = {"outcome": batch["outcome"], "group": group, "base": base, "role": role, "mode": mode,
              **({"counted": False} if given_back else {}), "requests": entries}
    ctx.settled = result  # what the group's line keeps when a stop below ends it
    refused = next((call["problem"] for call in calls if call.get("unavailable")), None)
    if refused:
        # As run_workspace_agents: asking again would only spend time, so the job pauses until its owner
        # resumes it. The workspaces keep their drafts; nothing is saved or merged.
        raise ex.RunnerOutputRejected("The rewrite runner " + refused + "; resume the job once the runner can run "
                                      "again.", "runner_unavailable")
    ctx.state, kept = read_state(config), {}  # what the batch sealed: each save takes the next candidate number
    for entry, directory in zip(entries, directories):
        why = _unsaved(entry, directory, record)
        if why is None:
            try:
                candidate = _keep(ctx, entry["workspace_id"], reason,
                                  group={"operation": ctx.operation, "kind": group, "request": entry["request"]})
            except Refused as refusal:
                why = str(refusal)
            else:
                entry["candidate_id"], kept[candidate["id"]] = candidate["id"], candidate
                ctx.state = read_state(config)
        if why is not None:
            entry["not_saved"] = why
    if group == "split":
        result.update(_split(ctx, record, entries, kept, reason, mode))
        return result
    complete = all(entry["status"] == "completed" and entry["candidate_id"] for entry in entries)
    result.update(outcome="done" if complete else "partial" if kept else "no_candidate", candidates=list(kept))
    return result


@context("workspaces")
def workspaces(state):
    """The workspaces as the controller's context lists them: the twenty made last, oldest first (an id
    is random, so it says nothing of when its workspace was made)."""
    root = state.job_dir / ROOT
    found = []
    for directory in root.iterdir() if root.is_dir() else []:
        record = ex._read(directory / "record.json") if (directory / "record.json").is_file() else None
        if record:
            found.append((record, directory))
    items = []
    for record, directory in sorted(found, key=lambda item: (str(item[0].get("created_at")), item[1].name))[-20:]:
        calls = record["calls"]
        items.append({key: record.get(key) for key in ("id", "reason", "start")}
                     | {"usable": _usable(directory, state) is None,
                        "calls": [{key: call.get(key) for key in ("status", "exit_code", "changes", "instruction",
                                                                  "problem")} for call in calls][-5:],
                        "last_files": calls[-1].get("files") if calls else None})
    return {"max_parallel_agents": authors_at_once(state.config),
            "spare_author_calls": left(state.config, state.progress),
            "items": items}
