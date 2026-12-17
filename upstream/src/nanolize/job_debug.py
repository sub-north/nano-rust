# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Debug one stage at a time: inspect a job, fork it, and call single tools or strategy steps on it.

A fork is a private copy of a job at its committed checkpoint, with its own worktree and
branch, where any tool can run again without touching the original job. Manual calls run
under the repository's execution lock (so never beside a worker or a resume, see _writer), in
the foreground, and only on a fork or a job that is not running and has no terminal result
(for example, a held job). A call on a controller job its worker runs is a request the worker
runs between two steps, withdrawn when the worker does not take it in time (job_runner.TAKE_WAIT).
Such a job waits for its owner: a controller job's record is paused, a fixed job's failed with a
resume offer.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

from . import execution as ex
from . import job_runner, records, runtime_guard, scopes, strategies
from . import rewrite_stages as stages
from .job_tools import (BY_HAND, JOURNAL, begin_session, catalog, invoke, ledger, lookup,
                        operation_summary, read_journal, read_state, strategy_of)
from .job_tools.freeze import ORIGINAL
from .verification import _require_execution

LOCK_WAIT = 2.0
HELD = ex.HELD_SAID
# Not copied into a fork: the job's worktrees (recreated), its launches, controls and owner requests, and its
# delivery copy record.
SKIP = {"worktree", ORIGINAL, "launches", "controller", "design", "hold.json", "requests", "cancel.json",
        "backend.json", "export.json", ex.OWNER_STOP, "scope-baseline"}  # the last: scope_baseline.TREE, gone at the seal


def _config(job_dir):
    job_dir = Path(job_dir).expanduser().resolve(strict=True)
    config = ex._read(job_dir / "config.json")
    if Path(config["job_dir"]).resolve() != job_dir:
        raise ValueError("The job directory does not match its configuration")
    return config


def describe(job_dir, *, all_operations=False):
    """The job's checkpoint, progress, journal, owner questions and diagnostics and its next step
    without asking any agent (the strategy's peek: in a controller job, the pending call of its
    current batch, else the fixed pipeline's step, which the next round may change)."""
    from .job_tools.manage import CLARIFICATIONS, FILE, recorded_diagnostics
    config = _config(job_dir)
    state = read_state(config)
    try:
        chosen = strategies.load(config).peek(state)
    except scopes.UnknownRule as refusal:
        # The job's plan says that its scopes are cut by a rule this version does not have: no step of it is
        # this version's to name. The tool runs nothing and answers for such a job as for any other, with the
        # job's record and the refusal's words where its next step would stand. Before, it ended as a fault of
        # nanolize (the type is none of the refusals a tool or a command reports), without the words.
        chosen = strategies.Stop(refusal)
    progress = state.progress
    questions = ex._read(state.job_dir / CLARIFICATIONS) if (state.job_dir / CLARIFICATIONS).is_file() else {}
    unknowns = ex._read(state.job_dir / FILE) if (state.job_dir / FILE).is_file() else {}
    return {"job_id": config["job_id"], "job_dir": str(state.job_dir), "fork_of": config.get("fork_of"),
            "strategy": config.get("strategy", {"name": "fixed"})["name"],
            "checkpoint": {"phase": state.phase, "attempt": state.checkpoint["attempt"]} if state.checkpoint else None,
            "progress": {key: progress.get(key) for key in ("phase", "author_attempts", "repair_attempts",
                         "optimization_attempts", "restorations", "rejected_attempts", "verified_attempt",
                         "stop_reason", "stalled_rounds", "best_attempt")}
            | {"accepted_attempt": (progress.get("accepted") or {}).get("attempt")}
            # Only a job that holds its candidates to the original's performance counts these repairs.
            | ({"performance_repair_attempts": progress.get("performance_repair_attempts", 0)}
               if "performance" in config else {}),
            "session": state.session,
            "operations": [operation_summary(op) for op in (state.history if all_operations else state.ops)],
            "decisions": [entry["result"] for entry in state.decisions],
            "clarifications": [{"request_id": key, "question": item["question"], "capabilities": item["capabilities"],
                                "evidence": item.get("evidence", []),
                                "waiting": item.get("waiting") is True and item["answer"] is None,
                                "answer": item["answer"]} for key, item in questions.items()],
            "unknowns": [{"unknown_id": key, **{name: item.get(name) for name in ("question", "capabilities", "status")},
                          "evidence": item.get("evidence", [])} for key, item in unknowns.items()],
            "diagnostics": [{"diagnostics_id": key, "evidence_id": item["evidence_id"],
                             "issue_ids": list(dict.fromkeys(entry["issue_id"] for entry in item["diagnostics"]))}
                            for key, item in recorded_diagnostics(state.job_dir).items()],
            "next": ("done" if chosen == strategies.DONE else
                     {"stop": type(chosen.error).__name__,
                      **({"reason": str(chosen.error)} if isinstance(chosen.error, scopes.UnknownRule) else {})}
                     if isinstance(chosen, strategies.Stop) else
                     {"tool": chosen.tool, "params": chosen.params, "caller": chosen.caller}),
            "tools": catalog(state)}


def artifact(job_dir, artifact_id):
    """One artifact of the job's ledger with the operation, candidate and binding it was saved
    under, its bytes verified. For the owner: an artifact is private evidence, never author input."""
    state = read_state(_config(job_dir))
    reference = next((item for item in ledger.index(state.history) if item["id"] == artifact_id), None)
    if reference is None:
        raise ValueError("No such artifact: " + str(artifact_id) + " (job-state --all names each operation's artifacts)")
    return {"artifact": reference, "content": ledger.get(state.job_dir, state.history, artifact_id)}


def answer(job_dir, request_id, text, expected_revision=None):
    """The owner's answer to a clarification request of the job's controller (runs nothing)."""
    from .job_tools.manage import answer_clarification
    return answer_clarification(_config(job_dir)["job_dir"], request_id, text, expected_revision)


def diagnose(job_dir, evidence_id, diagnostics, expected_revision=None):
    """The owner's reviewed explanation of issues that failed in one piece of saved evidence
    (runs nothing; it guides the controller and the author and never resolves an issue)."""
    from .job_tools.manage import record_diagnostics
    return record_diagnostics(_config(job_dir)["job_dir"], evidence_id, diagnostics, expected_revision)


def authorize(job_dir, revision, *, request_id=None, expected_revision=None, allow_execution=False):
    """The owner's authorization of a revision of a controller job's checks or knowledge
    (job-authorize, control-authorize, MCP job_operation(action="authorize")); never a tool.

    It runs nothing; the checks it adds may run once the job is resumed, which is why it needs
    ``allow_execution``. Like a call by hand it runs as the job's only writer, on a job no worker
    runs (held, paused or stopped resumably) or a fork, and leaves the job paused. A delivered
    job is reopened as paused: its public delivery record is kept as an artifact, and a resume
    can deliver again. See job_tools.contract.grant for what is saved and checked.
    """
    from .job_tools.contract import grant
    _require_execution(allow_execution)
    config = _config(job_dir)
    directory = Path(config["job_dir"])
    if strategy_of(config) != "controller":  # the strategy that freezes a new contract again (job_tools.freeze)
        raise ValueError("Only a controller job can have its checks and knowledge revised by an authorization")
    from . import pair
    if pair.role(config) == "draft":
        # It verifies and delivers nothing (its final record is no delivery to reopen): what a revision
        # changes is the main job's contract.
        raise ValueError("The draft job of a pair takes no revision: authorize it on its main job ("
                         + pair.partner(config)["job_id"] + ")")
    if config.get("execution_authorized") is not True:
        raise PermissionError("This job has no owner execution authorization")
    problem = ex._other_runtime(config)
    if problem:
        raise ex.RuntimeMismatch(problem)

    def delivered(record):
        return record.get("status") in ex.ENDED and bool(record.get("result"))

    def admit(record):
        if not (delivered(record) or config.get("fork_of") or record.get("status") in {"failed", "paused", "cancelled"}
                and record.get("resume_available")):
            raise ValueError("Authorize a revision of a paused or delivered job (job-hold a running one first), "
                             "or of a fork")

    with _writer(config, admit) as record:
        reopens = delivered(record)
        result = grant(config, revision, request_id=request_id, expected_revision=expected_revision,
                       delivered={key: record[key] for key in ("status", "result")} if reopens else None)
        message = ("The owner authorized a revision (" + result["owner_revision"] + ")"
                   + (" of the delivered job, which is open again (its delivery is kept as " + result["reopened"]
                      + ")" if reopens else "") + "; earlier evidence no longer supports acceptance.")
        ex._update_public(directory, lambda current: _reopened(directory, current, message))
    return result


def _reopened(directory, record, message):
    """The record of a job an authorization leaves: paused, and still for what it waited for (a
    budget, its compute node: see _still_waiting). A cancelled one is no longer being cancelled, so
    its cancel.json goes with it, as a resume removes it (a resumable cancel is never a budget
    expiry): calls by hand, a resume and a cleanup then find a paused job."""
    (Path(directory) / "cancel.json").unlink(missing_ok=True)
    kept = {key: value for key, value in record.items() if key not in {"result", "actions"}}
    return (_still_waiting(ex._read(Path(directory) / "config.json"), kept, record, message)
            or ex._paused(kept, message))


def _still_waiting(config, record, before, message):
    """``record`` paused again for what ``before``, the record it had, waited for besides its owner
    (its ``waits_for``, execution.WAITS); None when ``before`` waited for nothing else. A resume
    takes what the wait names (--add-seconds, --deliver, --exclude-unrunnable) only from a job
    that still says it waits for it. Its events are ``message``, then what the wait tells the owner
    to do, so that the last one still says it (the pages refer to it): a budget's words are made
    again (a call by hand may have verified a candidate to deliver), any other wait's are those of
    its pause: the newest event of the pause that is no note. A note (ExecutionController._note:
    one more event on a record, which keeps its status and phase) carries its code and says
    something beside the wait; the pause's own words carry none. The main job of a pair that
    waits for its owner's word on its scope baseline has such a note after its pause, on its draft
    job (draft_held, draft_not_reached): said again in the pause's place, the record ended with
    the note twice and no longer with what the owner is to do."""
    waits = before.get("waits_for") if before.get("status") == "paused" else None
    if waits not in ex.WAITS:
        return None
    if waits in ("budget_exhausted", "token_budget_exhausted"):
        said = ex._budget_pause(waits, config, config["job_dir"])
    else:
        said = next((event.get("message") for event in reversed(before.get("events") or [])
                     if isinstance(event, dict) and event.get("phase") == "paused" and not event.get("codes")), None)
    record = ex._paused(record, message, waits_for=waits)
    return ex._paused(record, said, waits_for=waits) if said else record


@contextlib.contextmanager
def _writer(config, admit):
    """Hold the job as its owner's only writer: the repository's execution lock, whose holder
    record names the owner's call (execution._holding); yields the job's public record.

    The record is read and checked (``admit(record)`` raises to refuse) and the lock taken under
    the job's control lock, which a resume holds while it validates and queues the job (and a
    cancel and a hold while they decide): a call by hand never begins beside a resume, and a
    resume that comes later finds the owner's call (execution._by_hand)."""
    directory = Path(config["job_dir"])
    admit(ex._read(directory / "public.json"))  # a refusal writes nothing, not even a lock file
    with contextlib.ExitStack() as held:
        try:
            with ex._lock(directory / "control.lock", timeout=LOCK_WAIT):
                record = ex._read(directory / "public.json")
                admit(record)  # again: a resume may have queued the job meanwhile
                try:
                    held.enter_context(ex._lock(config["active_lock"], timeout=LOCK_WAIT))
                except TimeoutError as error:
                    raise _busy(config) from error
                held.enter_context(ex._holding(config, "owner"))
        except TimeoutError as error:
            raise RuntimeError("A resume, cancel or hold of this job is in progress; call again once it has "
                               "ended") from error
        yield record


def _busy(config):
    """The refusal of an owner's call while another holds the repository's execution lock, naming it."""
    holder = ex._lock_holder(config) or {}
    if holder.get("by") == "owner":
        return RuntimeError("The owner's call by hand on " + ex._holder_text({**holder, "by": None}) + " holds this "
                            "repository's execution lock; wait for it to end")
    return RuntimeError("A job worker is running on this repository" + (
        " (" + ex._holder_text(holder) + ")" if holder.get("job_id") else "") + "; hold it first or wait")


def _as_worker(config=None):
    """Run the checks of tools called by hand in a job worker's environment
    (execution._worker_environment), as the author's runner always is. Checks inherit the
    environment they are started from and a binding names it, so what a worker observed is current
    for the owner's call, and the owner's observation for the worker, whatever else the owner's
    shell exports. Only this call's context inherits it (runtime_guard.inherited): this process's
    own environment, and so every other thread's children (the MCP server runs calls in threads),
    stay the owner's. With the job's ``config`` the environment also names what the job keeps
    from its checks (its state, the original), as a worker's does while it runs the job."""
    environment = ex._worker_environment(settings=(config or {}).get("check_executor"))
    if config is not None:
        from . import codex_boundary, confinement
        environment.update(confinement.told(codex_boundary.private_paths(config)))
        from . import check_sandbox
        environment.update(check_sandbox.told(config))  # and what its manifest declares for its checks
    return runtime_guard.inheriting_environment(environment)


def _held(config, record, message, **fields):
    """The record of a job no worker runs and its owner may resume (see execution._paused). Its event carries
    the code of the owner's hold, as the event of a hold that a worker took does (execution.OWNER_HOLD_REQUESTED)."""
    fields["event_codes"] = [ex.OWNER_HOLD_REQUESTED]
    if ledger.enabled(config):
        return ex._paused(record, message, **fields)
    return ex._with_event(record, record.get("phase") or "queued", message, "failed", error=HELD,
                          resume_available=ex._has_checkpoint(config["job_dir"]), **fields)


def _settled(config, record, before):
    """The record manual calls leave: the stop the job had before them. A job stopped by an error
    (a runner that could not run, a killed worker) keeps its status and error, so the owner still
    sees why it stopped; a job paused for something besides its owner (a budget, its compute node)
    still waits for it (_still_waiting); any other held or paused job, or a fork, is held. A job its
    owner cancelled meanwhile stays cancelled, with the resume any cancelled job is offered (see
    Controller.cleanup); a cleanup that has not confirmed the shutdown yet settles it."""
    directory = Path(config["job_dir"])
    if (directory / "cancel.json").is_file():
        expired = ex._read(directory / "cancel.json").get("reason") == "budget_exhausted"
        resumable = not expired and ex._has_checkpoint(directory) and ex._budget_remaining(directory, config) > 0
        if record.get("cleanup_pending"):
            return {**record, "resume_available": resumable}
        return ex._with_event(record, "cancelled", "Manual tool calls ended; the owner cancelled the job meanwhile.",
                              "cancelled", cleanup_pending=False, resume_available=resumable)
    if before.get("status") == "failed" and before.get("error") != HELD:
        return ex._with_event(record, before.get("phase") or "failed", "Manual tool calls ended; the job keeps "
                              "its earlier stop.", "failed", error=before.get("error"),
                              resume_available=before.get("resume_available"))
    return (_still_waiting(config, record, before, "Manual tool calls ended; the job still waits.")
            or _held(config, record, "Manual tool calls ended; the job is held."))


def _manual(job_dir, allow_execution, action, *, query=False):
    """Run ``action(config)`` as the job's only writer, then leave the job stopped as it was (see
    _settled) and resumable.

    The public record shows the job running while tools run by hand (so tool events
    are kept) and stopped afterwards, unless a tool delivered it; a controller job's ``query``,
    which changes nothing, leaves the record alone. Meanwhile the repository lock's holder record
    names the owner's call, so a status read never takes the job's exited worker for one that
    died under it, and a resume waits for the call to end (execution._by_hand).

    The call runs in a window of its own: the run time the job has left, from now (a fork keeps
    the window it was given when that is longer). The window of the job's last launch
    (config.json's deadline_epoch) went on closing while the job waited, and the waiting is not
    charged (execution._consumed_seconds). The window is the call's; config.json keeps the launch's.
    """
    _require_execution(allow_execution)
    config = _config(job_dir)
    directory = Path(config["job_dir"])
    if config.get("execution_authorized") is not True:
        raise PermissionError("This job has no owner execution authorization")
    problem = ex._other_runtime(config)
    if problem:
        raise ex.RuntimeMismatch(problem)

    def admit(record):
        if not config.get("fork_of") and not (record.get("status") in {"failed", "paused"}
                                              and record.get("resume_available")):
            raise ValueError("Call tools on a held or paused job (job-hold), or on a fork (job-fork) of any other job")
        waits = record.get("waits_for") if record.get("status") == "paused" else None
        if query or waits not in ex.WAITS:
            return
        if waits == "runner_trial_failed":
            # Refused, not run: a tool by hand would do the work the trial exists to precede.
            # Running the trial here instead would start paid runners from a call that asked for
            # something else. Refused, the job stays as it is.
            raise ValueError("This job waits for its runners to pass the trial a launch begins with (the trial "
                             "call of its first step, or the proof that its Codex sessions are confined, which "
                             "every launch makes): resume it (nanolize job-resume) once the runner is repaired. "
                             "Job tools run on it after the trial has passed")
        if not ex._has_checkpoint(directory) and not (directory / "worktree").exists():
            # Refused too: the job waits before anything was created (checks it cannot execute here,
            # a compute node that cannot be used), and its resume starts it from nothing. A tool by
            # hand would do the work the wait exists to precede and leave a freeze no resume
            # continues; and a fixed job's every call writes its record. Its state is read with
            # job-state, which runs nothing. (A job whose original changed under its first baseline
            # capture waits after its freeze steps: a capture by hand is a retry its resume goes on
            # from.)
            raise ValueError("This job waits before its first checkpoint, before anything was created (" + waits
                             + "; nanolize job-status says what it waits for): resume it as its pause says. Job "
                             "tools run on it once it has started; nanolize job-state reads it now and runs nothing")
    with _writer(config, admit) as record:
        from .job_tools.contract import reconcile
        reconcile(directory)  # an unsealed change of contract is undone before a tool reads the job
        if not query:
            ex._event(directory, record.get("phase") or "queued", "The owner is running job tools by hand.",
                      reopen=True, resume_available=False, event_codes=[ex.OWNER_BY_HAND])
        token = BY_HAND.set(True)
        window = max(ex._deadline(config), time.time() + ex._budget_remaining(directory, config))
        try:
            with _as_worker(config):
                return action({**config, "deadline_epoch": window})
        finally:
            BY_HAND.reset(token)
            from . import confinement
            confinement.release_scratch(config.get("scratch"))  # as when a launch ends: gone once it is empty
            from . import check_sandbox  # and what the call's checks wrote into the manifest's cache directories
            check_sandbox.release((config.get("manifest") or {}).get("cache_directories"), config.get("job_id"))
            if not query:
                ex._update_public(directory, lambda current: None if current.get("result") else _settled(
                    config, current, record))


def call(job_dir, tool, params=None, *, allow_execution=False, request_id=None, background=False):
    """Run one tool on the job (outcome "blocked" when its state does not allow it now). A call
    made again under the same ``request_id`` returns what the first one recorded and runs nothing.

    On a controller job a worker runs, the call is a request its worker runs between two steps
    (see job_runner.request); it is named (``owner-...``) when the owner gave no request id, so it
    runs once whatever happens to the worker. A worker that does not take it within
    job_runner.TAKE_WAIT seconds (a long step, or a worker that is gone) leaves it withdrawn and
    refused (RuntimeError), and nothing ran. ``background`` then returns once the operation has
    started ({"outcome": "running", "operation_id"}). Otherwise the call runs here, by hand, on a
    held or paused job or a fork, in the foreground only: nothing would be left to run it."""
    _require_execution(allow_execution)
    config = _config(job_dir)
    if type(background) is not bool:
        raise ValueError("background must be true or false")
    if ledger.enabled(config) and job_runner.working(config):
        params = job_runner.admitted(tool, params or {}, request_id)  # refused here, before the worker sees it
        if request_id is None:
            request_id = "owner-" + uuid.uuid4().hex[:16]
        answer = job_runner.request(config, tool, params, request_id=request_id, background=background)
        if answer is not job_runner.WITHDRAWN:
            return answer
        # The job stopped running before its worker answered: a held or paused job takes the call here.
    if background:
        raise ValueError("A background call runs in the job's worker; call it while the job runs, or without "
                         "background")
    spec = lookup(tool)

    def run(config):
        configured = job_runner.configured(config)
        # Before a session of this call's environment is started; not for a request the job has answered
        # already, which starts nothing.
        if spec is not None and "invoke_runner" in spec.effects and not _answered(configured, tool, params, request_id):
            _proven(config)
        return invoke(configured, tool, params, caller="owner", request_id=request_id)

    return _manual(job_dir, allow_execution, run,
                   query=ledger.enabled(config) and spec is not None and spec.effects == ("read_state",))


def _proven(config):
    """What a worker does at every launch, for a call by hand: prove that the Codex sessions this
    process would start are kept out of the job's state and run their commands
    (codex_boundary.at_job_start; two commands, no model; nothing for a job without a Codex
    command). The sessions of a call by hand get this process's environment, not the last
    worker's, so that launch's proof says nothing of them: the proof is made for each call that
    starts a runner, under a launch name of its own and in a record of its own
    (codex_boundary.BY_HAND: the launch's proof stays what the launch found), and it writes no
    event. A proof that fails refuses the call (execution.RunnerUnconfined, with the proof's words
    and what mends it: codex_boundary.pause) and the job stays as it was."""
    from . import codex_boundary
    try:
        codex_boundary.at_job_start({**config, "launch_generation": "by-hand-" + uuid.uuid4().hex}, by_hand=True)
    except ex.RunnerUnconfined as error:
        raise ex.RunnerUnconfined(codex_boundary.pause(error, by_hand=True), error.reasons, error.closed) from error


def _answered(config, tool, params, request_id):
    """Whether the call named ``request_id`` starts nothing: the job's journal holds an operation of
    that id, whose recorded answer the call returns, or the id is one the journal refuses (another
    call's, or no request id at all), which the call itself says."""
    if request_id is None:
        return False
    from .job_tools import recorded
    try:
        return recorded(read_state(config), tool, params, request_id) is not None
    except ValueError:
        return True


def step(job_dir, count=1, *, allow_execution=False):
    """Run up to ``count`` steps of the job's own strategy, each in the foreground (see job_runner.step).
    A cancellation of the job by its owner meanwhile (execution.ExecutionController.cancel) ends them
    before the next step, which the list then names: {"stop": "JobCancelled", ...}."""
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("count must be an integer from 1 to 100")

    def steps(config):
        _proven(config)  # a step may be an author's or a designer's call
        taken = []
        while len(taken) < count and (not taken or "tool" in taken[-1]):
            if (Path(config["job_dir"]) / "cancel.json").is_file():
                taken.append({"stop": "JobCancelled", "message": "The owner cancelled the job; no further step ran"})
                break
            taken += job_runner.step(config, 1)
        return taken
    return _manual(job_dir, allow_execution, steps)


def _copied_checkpoint(directory):
    """The checkpoint a copy committed, or None when it caught a seal half written."""
    try:
        return ex._committed_checkpoint(directory)[0]
    except ex.CheckpointInvalid:
        return None


def fork(job_dir, output=None):
    """Copy the job at its committed checkpoint into ``output`` with a new worktree and branch."""
    config = _config(job_dir)
    source = Path(config["job_dir"])
    if not ex._has_checkpoint(source):
        raise ValueError("Only a job with a sealed checkpoint can be forked")
    record = ex._committed_checkpoint(source)[0]
    suffix = uuid.uuid4().hex[:8]
    output = Path(output or source.parent.parent / "forks" / (config["job_id"] + "-" + suffix)).expanduser().resolve()
    if output.exists():
        raise ValueError("The fork directory already exists")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The journal as it is now: a worker of the source job may save an artifact and name it in the
    # journal while the copy runs, and the fork's journal must name only artifacts the fork has.
    journal = (source / JOURNAL).read_bytes() if (source / JOURNAL).is_file() else None
    shutil.copytree(source, output, symlinks=True,
                    ignore=lambda directory, names: SKIP & set(names) if Path(directory) == source else set())
    if _copied_checkpoint(output) != record:
        # The worker sealed another checkpoint during the copy; the journal taken before it does not
        # index that checkpoint's evidence.
        shutil.rmtree(output)
        raise ValueError("The job sealed another checkpoint while it was copied; fork it again")
    if journal is not None:
        (output / JOURNAL).write_bytes(journal[:journal.rfind(b"\n") + 1])  # without a line being written
    from .job_tools.contract import reconcile
    reconcile(output)  # a change of contract the source job never sealed is no part of the fork
    branch = config["branch"] + "-fork-" + suffix
    ex._git(Path(config["root"]), "worktree", "add", "--quiet", "-b", branch, str(output / "worktree"),
            record["candidate_tree"]["head"])
    original = ledger.head(record["progress"]).get("original")
    if original:  # the final tool set's original worktree, at the commit its state head sealed
        ex._git(Path(config["root"]), "worktree", "add", "--quiet", "--detach", str(output / ORIGINAL),
                original["commit"])
    for tree in ("worktree", ORIGINAL):
        private = ex._project_path(config, tree) / ".nanolize"  # the frozen original baselines live here
        if (source / private).is_dir() and (output / tree).is_dir():
            shutil.copytree(source / private, output / private, symlinks=True)
    old, new = str(source), str(output)
    from .capability_verification import relocate_baseline
    single = (output / "baseline.json").is_file()  # a job with one worktree has one baseline
    if single:
        plan_digest = relocate_baseline(output / "baseline.json", old, new)  # sealed: moved by its owner
    for path in [*output.glob("*.json"), *output.glob("*.jsonl"), *(output / "attempts").rglob("*.json"),
                 *(output / "checkpoints").glob("*.json"), *(output / "plans").glob("*.json")]:
        text = path.read_text(encoding="utf-8")
        if old in text and path.name != "baseline.json":
            path.write_text(text.replace(old, new), encoding="utf-8")
    result = ex._read(output / "baseline-result.json")
    if single:
        ex._save(output / "baseline-result.json", {**result, "plan_sha256": plan_digest})
    else:
        moved = _relocate_baselines(output, old, new)[result["baseline_path"]]
        ex._save(output / "baseline-result.json", {**result, "plan_sha256": moved["plan_sha256"],
                                                    "files": moved["files"]})
    forked = ex._read(output / "config.json")
    if forked.get("scratch"):
        # The temporary trees of the fork's checks in a directory of its own: its source job removes its
        # own when a launch ends, under a check of the fork that had just asked for it.
        from . import confinement
        forked["scratch"] = str(confinement.scratch_of(config["job_id"] + "-fork-" + suffix))
    now = time.time()
    forked.update(branch=branch, fork_of={"job_dir": old, "job_id": config["job_id"], "checkpoint": record["phase"],
                                          "attempt": record["attempt"], "time": ex._now()},
                  launch_generation="fork-" + suffix, launch_epoch=now, consumed_before_launch=0,
                  deadline_epoch=now + forked["job_timeout"])
    ex._save(output / "config.json", forked)
    public = ex._read(output / "public.json")
    public = {key: value for key, value in public.items() if key not in {"result", "actions"}}
    ex._save(output / "public.json", _held(forked, public, "Forked from job " + config["job_id"] + " at its "
                                           + record["phase"] + " checkpoint.", branch=branch))
    sealed = _reseal(forked)
    if ledger.enabled(forked):
        # As a resume does: the fork starts from the progress its checkpoint sealed, not from what
        # an unfinished step of the source job left on disk (see ledger.check_progress).
        ex._save(output / stages.STATE, sealed["progress"])
    begin_session(output, "fork")
    return {"fork": str(output), "branch": branch, "checkpoint": record["phase"], "attempt": record["attempt"]}


def _relocate_baselines(directory, old, new):
    """Move the final tool set's baselines from job directory ``old`` into the fork ``new``, the
    copy at ``directory``; returns each relocated record by its wrapper's path.

    Each saved baseline names its source job's files: the wrapper, the original baseline in the
    original's worktree and their digests. Its files are relocated and sealed again by their owner
    (capability_verification.relocate_baseline), the artifact is rewritten with the new paths,
    plan digest and file digests, and the fork's journal names the artifact's new digest, so the
    fork reads only its own files and its baselines stay reusable. Nothing of the source changes."""
    from .capability_verification import relocate_baseline

    def moved(text):
        return text.replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1])
    digests, relocated = {}, {}
    for item in ledger.index(read_journal(directory)):
        if item["kind"] != "baseline":
            continue
        path = directory / ledger.ROOT / (item["id"] + ".json")
        record = json.loads(moved(path.read_text(encoding="utf-8")))
        record.update(plan_sha256=relocate_baseline(Path(record["baseline_path"]), old, new),
                      files=ex._file_hashes(record["files"]))
        ex._save(path, record)
        digests[item["id"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        relocated[record["baseline_path"]] = record
    journal = directory / JOURNAL
    lines = journal.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        entry = json.loads(line)
        if any(item["id"] in digests for item in entry.get("artifacts") or []):
            entry["artifacts"] = [{**item, "sha256": digests.get(item["id"], item["sha256"])}
                                  for item in entry["artifacts"]]
            lines[number] = json.dumps(entry, sort_keys=True, default=str)
    journal.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return relocated


def _reseal(config):
    """Seal the copied checkpoint again: its evidence moved, so its paths and digests change."""
    directory = Path(config["job_dir"])
    record = ex._read(directory / "checkpoint.json")
    record["frozen_hashes"] = ex._file_hashes(record["frozen_hashes"])
    record["artifact_hashes"] = ex._file_hashes(record["artifact_hashes"])
    if ex._candidate_tree(directory / "worktree") != record["candidate_tree"]:
        raise ValueError("The forked worktree does not reproduce the checkpoint's candidate")
    name = str(record["attempt"]) + "-" + record["phase"] + ".json"
    ex._save(directory / "checkpoints" / name, record)
    ex._save(directory / "checkpoint-seal.json", {"sha256": records.digest(record), "record": name})
    ex._save(directory / "checkpoint.json", record)
    ex._validate_checkpoint(config)
    return record
