# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a job: recover its sealed state, then let its strategy choose tools until delivery.

``run`` is what a job worker does (see execution._worker, which owns cancellation, the
deadline and process cleanup). ``step`` runs strategy steps on a job that no worker runs,
such as a held job or a fork (see job_fork), one tool at a time for debugging.

The owner reaches a running controller job through its ``requests/`` directory, which its worker
reads between two steps, so the job always has exactly one writer:

- a call, ``<ticket>.call.json`` (tool, parameters, request id, background, when it expires): the
  worker claims it (``<ticket>.taken.json``), runs it with ``invoke(..., caller="owner",
  request_id=...)`` and writes ``<ticket>.answer.json``, the tool's result or the error the call
  raised (see serve). A call that would wait for a background operation is taken once that has
  ended. A call no worker took within TAKE_WAIT is withdrawn, and never run (see request). The
  request id makes the call happen once, also when a worker dies between the call and the answer:
  the next one serves the claimed ticket again and the journal answers it (see job_tools.recorded).
- the hold, ``hold.json``: the worker stops after its current step, once its background
  operations have ended, and the job is paused. That holds for a controller job in its freeze
  too, where it has no checkpoint yet: a resumed freeze goes on after the steps that ran
  (job_tools.freeze._in_order counts the steps of every launch), so the hold stops it between
  two of them (_held). The worker claims it (``held.json``), so a resume
  that comes first withdraws it and one that comes later knows the worker is stopping. A resume
  removes both.

A fixed job keeps its ``hold.json`` beside its other records and takes no calls while it runs.
Its freeze is one step that nothing continues, so a hold asked during it waits for the first
checkpoint, which the seal of the contract writes (_held).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
import uuid

from . import execution as ex
from . import strategies
from .effort_runner import _validate
from .job_tools import (CONCURRENT, REQUEST_ID, background, begin_session, invoke, ledger, lookup, read_state,
                        recorded)

HOLD = "hold.json"
HELD = "held.json"
REQUESTS = "requests"
TICK = 0.1  # seconds between two looks at the requests (the worker waiting, the owner waiting for an answer)
RUNNING = {"queued", "running"}  # a worker runs the job, or is about to
# Seconds an owner's call waits for the job's worker to take it (request). A worker takes calls between
# two steps, so one in a long step, or gone, does not take it in time: the call is withdrawn, nothing ran.
TAKE_WAIT = 60.0


def run(config):
    ex._require_unified_config(config)
    ex._require_runtime_contract(config)  # before any step, a runner's trial or a check: such a job cannot end here
    # Before any step too, the catalog of what this job's agents are told is read and checked whole: one
    # that cannot be used stops the job here, with the place of the fault, and not at the first step that
    # needs a text, where some callers take the fault for a failure of that step.
    from . import prompts
    prompts.require()
    config = configured(config)
    job_dir = Path(config["job_dir"])
    ex._require_known_cut(job_dir)  # before any step too: a plan that another version's rule cut is not cut here
    # For as long as this worker runs the job, each batch of checks it submits to a scheduler says in the
    # job's events that it waits in the queue, and when it started (check_executor.told).
    from . import check_executor
    with check_executor.told(config, ex.batch_events(job_dir)):
        _run(config, job_dir)


def _run(config, job_dir):
    """run's work, for the configured job in ``job_dir``."""
    # Before anything else, in every launch: a job whose sessions are Codex's proves that their
    # sandbox keeps them out of its state and starts their commands (one command in that sandbox for
    # each mode, no model call). The proof is of this worker's environment, which a resume from
    # another shell or stage changes. A Codex that does not stops the job here, resumably, like a
    # runner that fails its trial.
    from . import codex_boundary
    codex_boundary.at_job_start(config)
    if config.get("runner_trial"):
        # The first step of a job whose owner asked for it, before anything is prepared or recovered:
        # one small call of each runner that is not the built-in codex command. A runner that fails
        # stops the job here, resumably, instead of hours later at its first real call.
        from . import runner_trial
        runner_trial.at_job_start(config)
    checkpoint = ex._recover_checkpoint(config) if ex._has_checkpoint(job_dir) else None
    if checkpoint:
        # A job that asks for GPUs for every batch does not go on where its checks would run without
        # one: asked now, before an author is paid for a candidate that cannot be checked.
        from . import check_executor
        check_executor.held(config)
        ex._event(job_dir, "resuming", "Resuming a validated " + checkpoint["phase"] + " checkpoint.")
    else:
        # As the freeze starts, before a worktree exists. Where the checks run is settled now (a
        # probe, for a job that would use a node), and the run page says where and why: a job that
        # fell back to this machine does not do so silently. Then checks that cannot be executed
        # there stop the job for its owner, here and not after authors were paid.
        from . import check_executor
        # A freeze that is resumed has no checkpoint to recover, and what its earlier launch left with
        # the scheduler is cleared here, as a recovery clears it (execution._recover_checkpoint): a batch
        # a killed worker waited for, and one whose submission got no answer. Nothing for a job's first
        # launch, which has sent none.
        check_executor.reap(config)
        try:
            where = check_executor.resolved(config)
        except check_executor.CheckExecutorUnavailable as error:
            # The job stops in its freeze: the pages show the wait there.
            ex._event(job_dir, "preparing",
                      "The job's checks ask for GPUs for every batch, and this machine, where they would run, has none."
                      if isinstance(error, check_executor.NoGpuHere)
                      else "The job's checks were to run on a compute node, and none could be used.")
            raise
        said = ex.checks_place(where, config.get("check_executor"))
        # Not for a job of a pair whose place is the pair's own word and not its owner's: its first event says
        # where both jobs run (a local pair) or that this one freezes and verifies on a node.
        if said and not (isinstance(config.get("pair"), dict) and where.get("reason") == "configured"):
            ex._event(job_dir, "preparing", said)
        ex._unrunnable_gate(config)
    begin_session(job_dir, "resume" if checkpoint else "start")
    try:
        while _advance(config, hold=True):
            pass
    except BaseException:
        background.stop(job_dir)  # their lines say they stopped, before the worker settles the record
        raise


def step(config, count=1):
    """Run up to ``count`` strategy steps; returns what each did (the tool and its result).

    Every step runs in the foreground, also one its controller chose to run in the background: no
    worker runs the job to keep a background operation alive, and a call by hand ends, and
    releases the job, only once its tools have ended (see job_debug.call)."""
    config, taken = configured(config), []
    for _ in range(count):
        state = _state(config)
        chosen = strategies.load(config).next_step(state)
        if chosen == strategies.DONE or isinstance(chosen, strategies.Stop):
            taken.append({"done": True} if chosen == strategies.DONE else {"stop": type(chosen.error).__name__,
                                                                         "message": str(chosen.error)})
            break
        taken.append({"tool": chosen.tool, "params": chosen.params, "caller": chosen.caller,
                      "result": _invoke(config, replace(chosen, background=False))})
    return taken


def configured(config):
    """The configuration a launch of the job runs under: config.json as the owner's authorizations
    in force extend it (see job_tools.contract.effective_config), recomputed from the saved
    records every time; config.json itself never changes. Only a controller job can have them."""
    if not ledger.enabled(config) or not ex._has_checkpoint(config["job_dir"]):
        return config
    from .job_tools import contract
    state = read_state(config)
    revision = ledger.head(state.checkpoint["progress"])["owner_revision"]
    return contract.effective_config(config, contract.authorizations(state.job_dir, state.history), revision)


def _state(config):
    """The job's state between two steps. In a controller job the progress on disk must be the
    progress the last checkpoint sealed (see ledger.check_progress), before a strategy decides
    anything from it; while a background operation changes the job, its next call checks it."""
    state = read_state(config)
    if not background.busy(state.job_dir):
        ledger.check_progress(state)
    return state


def hold_path(job_dir, config=None):
    """Where the owner's hold of the job is: among its requests (controller jobs), else hold.json."""
    job_dir = Path(job_dir)
    config = config if config is not None else ex._read(job_dir / "config.json")
    return job_dir / REQUESTS / HOLD if ledger.enabled(config) else job_dir / HOLD


def holding(job_dir):
    """Whether the owner's hold waits for the worker, or the worker is stopping for it."""
    path = hold_path(job_dir)
    return path.is_file() or path.with_name(HELD).is_file()


def release(job_dir):
    """Remove the owner's hold (a resume)."""
    path = hold_path(job_dir)
    path.unlink(missing_ok=True)
    if path.parent != Path(job_dir):
        path.with_name(HELD).unlink(missing_ok=True)


def hold(job_dir, reason="owner"):
    """Ask the job's worker to stop after its current step (resumable); the worker of a fixed job
    that has no checkpoint yet stops after the step that writes the first one, the seal of the
    contract (_held)."""
    ex._save(hold_path(job_dir), {"reason": reason, "time": ex._now()})


def _held(state):
    # Only between steps, and only where a resume can go on from. A fixed job can once a checkpoint
    # makes it resumable; never between the fixed pipeline's author call and the save of its drafts,
    # which seals the call (a resume would call the author again: plugin's pipeline held the job after
    # the integrated candidate). A controller job can from its first step on: before its first
    # checkpoint its freeze goes on after the steps it ran (freeze._in_order), as it does after the
    # two waits a freeze already had (execution's original_changed and controller_unavailable). Before,
    # a hold asked in a freeze waited for the seal, through every design call a controller still made
    # (two jobs ran on for more than an hour and had to be cancelled, which nothing resumes).
    call = state.progress.get("author_call") or {}
    if not state.checkpoint:
        if not ledger.enabled(state.config):
            return
    elif call.get("charge") == "after" and call["attempt"] > state.checkpoint["attempt"]:
        return
    path = hold_path(state.job_dir, state.config)
    if ledger.enabled(state.config):
        try:
            path.replace(path.with_name(HELD))  # taken: a resume from now on waits for this worker to stop
        except FileNotFoundError:
            return
        _drain(state.config)
    elif not path.is_file():
        return
    raise ex.JobHeld("The owner held the job between two steps; resume it to continue")


def _drain(config):
    """Wait for the job's background operations to end, serving the owner's requests meanwhile (a
    cancel among them)."""
    job_dir = Path(config["job_dir"])
    while background.busy(job_dir):
        serve(config)
        time.sleep(TICK)
    _surface(job_dir)


def _surface(job_dir):
    """Raise what a background operation raised that stops its job, as the call would have in the
    foreground (an integrity error, a stop, a bug); its journal line already says what happened."""
    error = background.failure(job_dir)
    if error is not None:
        raise error


def _advance(config, *, hold):
    job_dir = Path(config["job_dir"])
    _surface(job_dir)
    if hold and ledger.enabled(config):
        serve(config)
    changing = background.busy(job_dir)  # before the state is read: what ends meanwhile changed it
    state = _state(config)
    if hold:
        _held(state)
    chosen = strategies.load(config).next_step(state)
    if chosen == strategies.DONE or isinstance(chosen, strategies.Stop):
        if background.busy(job_dir):
            # The run ends once its background operations have ended, and a stop is chosen again
            # then (an agent may override it): never by stopping them.
            _wait(config)
            return True
        if chosen == strategies.DONE:
            return False
        raise chosen.error
    if hold:
        _held(state)  # a hold that came while a controller round chose this step (a resume asks again)
    spec = lookup(chosen.tool)
    if (changing or background.busy(job_dir)) and not set(spec.effects) <= CONCURRENT:
        # The step would wait for the background operation, and was chosen from a state it is
        # changing (or was, when the state was read: a save that ended rejected since then leaves
        # no candidate for the comparison chosen after it): wait serving the owner's requests (a
        # cancel among them), and choose again once it has ended.
        _wait(config)
        return True
    result = _invoke(config, chosen)
    if result.get("outcome") == "blocked" and chosen.ref is None:
        # A blocked call the controller chose ends its batch and reaches its next round;
        # the fixed order never chooses a blocked tool, so that is a bug.
        raise RuntimeError("Strategy chose a tool its state does not allow: " + chosen.tool + ": " + result["reason"])
    return True


def _invoke(config, chosen):
    """Run the step a strategy chose, under the request id its caller gave it (see job_tools.recorded)
    and in the background when it asked for that."""
    return invoke(config, chosen.tool, chosen.params, caller=chosen.caller, ref=chosen.ref,
                  request_id=chosen.request_id, background=chosen.background)


def _wait(config):
    """Wait for the job's background operations, serving the owner's requests (and a hold) meanwhile."""
    job_dir = Path(config["job_dir"])
    while background.busy(job_dir):
        serve(config)
        _held(read_state(config))
        time.sleep(TICK)
    _surface(job_dir)


# The owner's calls on a running controller job.

def serve(config, *, beside=False):
    """Run the owner's calls waiting in the job's requests, oldest first (a call a dead worker had
    claimed is served again; one no worker took before it expired is withdrawn: its owner no longer
    waits for it, see request), and answer each. While a background operation runs, a call that
    would wait for it stays in the requests, and the calls behind it that answer beside it (a
    query, cancel_operation) are served; with ``beside`` (while a controller round asks its agent,
    which decides from the job as it is) only those are served, whether an operation runs or not. A call the job refuses before it runs (see admitted, and
    a request id that names another call) is answered with its error and the job goes on; what a
    call raises once it runs stops the job, as it would the controller's own call (an integrity
    error, a stop, a bug): it is answered, saying so, then raised."""
    job_dir = Path(config["job_dir"])
    directory = job_dir / REQUESTS
    if not directory.is_dir():
        return
    tickets = []
    for path in [*directory.glob("*.taken.json"), *directory.glob("*.call.json")]:
        try:
            tickets.append((ex._read(path).get("time", ""), path.name, path))
        except (OSError, ValueError):
            continue  # withdrawn meanwhile
    for _, _, path in sorted(tickets):
        ticket = path.name.split(".", 1)[0]
        taken = directory / (ticket + ".taken.json")
        if path != taken and _expired(path):
            path.unlink(missing_ok=True)  # no owner waits for it any more (see request): it never runs
            continue
        if _waits(config, path, beside):
            continue  # served once the operation has ended; the calls behind it meanwhile
        if path != taken:
            try:
                path.replace(taken)
            except FileNotFoundError:
                continue  # its owner withdrew it
        _answer(config, taken, directory / (ticket + ".answer.json"))


def _expired(path):
    """Whether the owner's call at ``path``, which no worker took, is past the time its owner waits
    for that (``expires``, see request). A call written without one never expires."""
    try:
        expires = ex._read(path).get("expires")
    except (OSError, ValueError, AttributeError):
        return False  # withdrawn, or refused once taken (see _answer)
    return type(expires) in (int, float) and time.time() > expires


def _waits(config, path, beside=False):
    """Whether the owner's call at ``path`` would wait for a background operation of the job (with
    ``beside``, for the step it runs beside): a call that changes the job, which the journal does
    not answer (see job_tools.recorded)."""
    job_dir = Path(config["job_dir"])
    try:
        request = ex._read(path)
        spec = lookup(request.get("tool")) if isinstance(request.get("tool"), str) else None
        if spec is None or set(spec.effects) <= CONCURRENT or not (beside or background.busy(job_dir)):
            return False
        request_id = request.get("request_id")
        return request_id is None or recorded(read_state(config), spec.name, request.get("params") or {},
                                              request_id) is None
    except (OSError, ValueError, TypeError):
        return False  # withdrawn, or refused at once (see _answer)


def admitted(tool, params, request_id):
    """The parameters of an owner's call of ``tool`` once its form is checked: a tool that exists,
    parameters its schema allows and a request id of the allowed form (or None). Raises ValueError,
    the owner's mistake, which runs nothing."""
    spec = lookup(tool) if isinstance(tool, str) else None
    if spec is None:
        raise ValueError("Unknown job tool: " + str(tool))
    if not isinstance(params, dict):
        raise ValueError("A call's parameters are an object")
    params = dict(params)
    _validate(params, spec.params)
    if request_id is not None and not (isinstance(request_id, str) and REQUEST_ID.fullmatch(request_id)):
        raise ValueError("A request id is 1 to 100 letters, digits, - or _ and does not start with op-")
    return params


def _answer(config, taken, answer):
    request = ex._read(taken)
    try:
        if type(request.get("background", False)) is not bool:
            raise ValueError("A call says whether it runs in the background with true or false")
        params = admitted(request.get("tool"), request.get("params") or {}, request.get("request_id"))
    except ValueError as error:  # refused before it ran; the job goes on
        _reply(request, taken, answer, error=error)
        return
    try:
        result = invoke(config, request["tool"], params, caller="owner", request_id=request.get("request_id"),
                        background=request.get("background", False))
    except ex.IdempotencyConflict as error:  # its request id names another call (job_tools.recorded): refused
        _reply(request, taken, answer, error=error)
    except BaseException as error:
        _reply(request, taken, answer, error=error, stopped=True)
        raise
    else:
        _reply(request, taken, answer, result=result)


def _reply(request, taken, answer, *, result=None, error=None, stopped=False):
    ex._save(answer, {"request_id": request.get("request_id"), "time": ex._now(),
                      **({"error": {"type": type(error).__name__, "message": str(error)[:2000], "stopped": stopped}}
                         if error is not None else {"result": result})})
    taken.unlink(missing_ok=True)


WITHDRAWN = object()  # request(): the job stopped running before its worker answered


def working(config):
    """Whether a worker runs the job or is about to: its record says so and, for a local worker,
    its process lives (on another machine, where its process cannot be seen, its heartbeat says
    so: execution_backends.worker_lives). A Slurm worker's lease is taken at its word: only the
    scheduler tells whether its batch job still runs (squeue or sacct, a command too slow for every
    look at the requests), and job-status asks it and settles the record of a worker that is gone.
    Until then a call no worker takes is withdrawn after TAKE_WAIT (see request)."""
    from .execution_backends import worker_lives
    job_dir = Path(config["job_dir"])
    try:
        if ex._read(job_dir / "public.json").get("status") not in RUNNING:
            return False
        lease = job_dir / "launches" / str(ex._read(job_dir / "config.json").get("launch_generation")) / "lease.json"
        handle = ex._read(lease) if lease.is_file() else None
    except (OSError, ValueError):
        return False
    return handle is None or handle.get("kind") != "local" or worker_lives(handle)


def request(config, tool, params, *, request_id, background=False, wait=None):
    """Leave the owner's call for the job's worker and wait for its answer: the tool's result, or
    the error it raised (raised here). WITHDRAWN when the job stopped running first: either no
    worker took the call, or the one that took it died before it answered; under its request id
    the journal then tells what happened (see job_tools.recorded).

    A worker takes calls between two steps. A call no worker took within ``wait`` seconds
    (TAKE_WAIT: the worker is in a long step, or gone while its record still says it runs, see
    working) is withdrawn and refused (RuntimeError): nothing ran. The call says when it expires,
    and a worker withdraws one it finds later (serve), so a call whose owner stopped waiting without
    withdrawing it (a killed client) never runs later. A call that was taken is waited for."""
    wait = TAKE_WAIT if wait is None else wait
    directory = Path(config["job_dir"]) / REQUESTS
    ticket = uuid.uuid4().hex
    call, taken, answer = (directory / (ticket + suffix) for suffix in (".call.json", ".taken.json", ".answer.json"))
    deadline = time.monotonic() + wait
    ex._save(call, {"request_id": request_id, "tool": tool, "params": params, "background": background,
                    "caller": "owner", "time": ex._now(), "expires": time.time() + wait})
    try:
        while True:
            if answer.is_file():
                return _answered(answer)
            if not working(config):
                try:
                    call.unlink()
                    return WITHDRAWN
                except FileNotFoundError:
                    pass
                if answer.is_file():
                    continue
                taken.unlink(missing_ok=True)
                return WITHDRAWN
            if deadline is not None and time.monotonic() >= deadline:
                deadline = None  # the call is taken, or withdrawn now
                try:
                    call.unlink()
                except FileNotFoundError:
                    # Taken (its answer follows), else the worker withdrew it as expired (serve). In this
                    # order: a call that is answered has its answer saved before its claim goes.
                    if not (taken.is_file() or answer.is_file()):
                        raise _untaken(wait) from None
                else:
                    raise _untaken(wait)
            time.sleep(TICK)
    except BaseException:
        call.unlink(missing_ok=True)  # an owner who stops waiting withdraws a call no worker took
        raise


def _untaken(wait):
    """The refusal of an owner's call no worker took within ``wait`` seconds (see request)."""
    return RuntimeError("The job's worker did not take this call within " + format(wait, "g") + " seconds, so it "
                        "was withdrawn and nothing ran. A running job's worker takes calls between two steps (a "
                        "query also while a controller round or a background operation runs): its current step may "
                        "still be running, or the worker is gone. Call again later, hold the job (job-hold) and "
                        "call the tool by hand once it has stopped, or check the job (job-status)")


def _answered(answer):
    value = ex._read(answer)
    answer.unlink(missing_ok=True)
    if "error" not in value:
        return value["result"]
    error = value["error"]
    if error.get("stopped"):
        raise RuntimeError("The job's worker stopped on this call (" + str(error.get("type")) + "): "
                           + str(error.get("message")))
    raise (ex.IdempotencyConflict if error.get("type") == "IdempotencyConflict" else ValueError)(error.get("message"))
