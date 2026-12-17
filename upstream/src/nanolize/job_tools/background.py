# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background operations: a tool call that runs in a thread of the job's one writer process.

A job changes under one operation at a time. Every call but a query and cancel_operation holds
the job's operation lock while it runs, so a call in the foreground waits for a background
operation to end; queries answer at once beside it (see job_tools.invoke). A background call
returns once its operation has started (its start line names it, see job_tools) and its thread
journals the operation's line when it ends.

The processes an operation starts are tagged with it: those its own thread starts, and those any
helper thread starts while it is the only background operation of the process (a tool's thread
pool). The main thread's processes (a controller round) never are. ``cancel`` ends only the tagged
processes and their descendants. The operation's processes are also its cancellation points:
once it is cancelled it cannot start another process, and waiting for or polling one of its
processes raises execution.OperationCancelled in its thread. A cancel can come at any point of
the call, also while it seals what it did, so the job then returns to its last sealed checkpoint
as a resume would (see settle): what the call sealed stays, what it had not sealed is undone, and
the drafts stay where an author left them (a cancelled author call keeps its drafts).

Background operations exist only in controller jobs and only while the process that started
them lives: a job's worker waits for them before it ends a run or holds, and stops them when it
stops (see job_runner). An operation whose process died is "interrupted" (see job_tools).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import threading

CANCEL_WAIT = 30.0  # seconds cancel waits for a cancelled operation's thread to end
STOP_WAIT = 10.0  # the same when its job stops

_GUARD = threading.Lock()  # guards the registries below
_LOCKS: dict[str, threading.RLock] = {}  # job directory -> its operation lock
_RUNNING: dict[str, dict] = {}  # job directory -> {operation id: Operation}
_THREADS: dict[int, "Operation"] = {}  # thread ident -> the operation it runs
_FAILED: dict[str, list] = {}  # job directory -> errors of ended operations its worker has not taken


@dataclass(eq=False)
class Operation:
    job_dir: str
    id: str
    processes: list = field(default_factory=list)  # identities of the processes it started
    stopping: str | None = None  # "cancelled" (cancel_operation) or "stopped" (its job stopped)
    error: BaseException | None = None  # what it raised that would stop its job (see failure)
    settling: bool = False  # its call ended: no process of it is tagged or stopped any more
    done: threading.Event = field(default_factory=threading.Event)


def _key(job_dir):
    return str(Path(job_dir))


def lock(job_dir):
    """The job's operation lock (reentrant: a tool may call another tool in its own thread)."""
    with _GUARD:
        return _LOCKS.setdefault(_key(job_dir), threading.RLock())


def running(job_dir):
    """The ids of the job's background operations that have not ended, oldest first."""
    with _GUARD:
        return list(_RUNNING.get(_key(job_dir), {}))


def busy(job_dir):
    return bool(running(job_dir))


def stopping(job_dir, operation_id):
    """How the operation was told to end ("cancelled", "stopped"), or None."""
    with _GUARD:
        operation = _RUNNING.get(_key(job_dir), {}).get(operation_id)
        return operation and operation.stopping


def start(job_dir, body):
    """Run ``body(started)`` in a thread of its own; it calls ``started(operation_id)`` once its
    operation is on record, before the tool runs. Returns ``(operation_id, None)`` then, or
    ``(None, result)`` when ``body`` returned before starting an operation (a refused or replayed
    call). What ``body`` raises before it started is raised here."""
    _install()
    handed = {}
    ready = threading.Event()

    def started(operation_id):
        operation = Operation(_key(job_dir), operation_id)
        with _GUARD:
            _RUNNING.setdefault(operation.job_dir, {})[operation_id] = operation
            _THREADS[threading.get_ident()] = operation
        handed["operation"] = operation
        ready.set()

    def run():
        try:
            result = body(started)
        except BaseException as error:  # noqa: B036 - handed to the caller, or kept for the worker
            if not ready.is_set():
                handed["error"] = error
            elif not isinstance(error, _ended()):
                handed["operation"].error = error
        else:
            handed.setdefault("result", result)
        finally:
            operation = handed.get("operation")
            if operation is not None:
                with _GUARD:
                    _THREADS.pop(threading.get_ident(), None)
                    _RUNNING.get(operation.job_dir, {}).pop(operation.id, None)
                    if operation.error is not None:
                        _FAILED.setdefault(operation.job_dir, []).append(operation.error)
                operation.done.set()
            ready.set()
    threading.Thread(target=run, name="nanolize-operation", daemon=True).start()
    while not ready.wait(0.5):  # in slices, so a signal handler of the main thread can run
        pass
    if "error" in handed:
        raise handed.pop("error")
    if "operation" in handed:
        return handed["operation"].id, None
    return None, handed.get("result")


def _ended():
    from ..execution import OperationCancelled
    return OperationCancelled


def failure(job_dir):
    """An exception a finished background operation of the job raised that stops its job (an
    integrity error, a stop, a bug: what the call would have raised in the foreground), once;
    None when there is none. The job's worker raises it between two steps (see job_runner)."""
    with _GUARD:
        errors = _FAILED.get(_key(job_dir))
        return errors.pop(0) if errors else None


def cancel(job_dir, operation_id, *, how="cancelled", wait=CANCEL_WAIT):
    """End a background operation of the job: mark it, end its processes' trees, and wait up to
    ``wait`` seconds for its thread. None for an id that is no background operation of this
    process; else ``{"signalled", "stopped", "ended"}``."""
    from ..execution_backends import process_matches, terminate_owned_processes
    with _GUARD:
        operation = _RUNNING.get(_key(job_dir), {}).get(operation_id)
        if operation is None:
            return None
        operation.stopping = operation.stopping or how
        processes = list(operation.processes)
    released = [terminate_owned_processes(identity) for identity in processes if process_matches(identity)]
    if _THREADS.get(threading.get_ident()) is not operation:
        operation.done.wait(wait)
    return {"signalled": len(released), "stopped": all(item.get("stopped") for item in released),
            "ended": operation.done.is_set()}


def stop(job_dir, wait=STOP_WAIT):
    """Its job stops: end every background operation of the job (their lines say "stopped")."""
    for operation_id in running(job_dir):
        cancel(job_dir, operation_id, how="stopped", wait=wait)


def settle(config):
    """After a call of this thread's operation ended: once the operation was cancelled, return its
    job to the last sealed checkpoint (execution._recover_checkpoint, as a resume does). Its job's
    operation lock is still held, so nothing runs in between."""
    from .. import execution
    operation = _THREADS.get(threading.get_ident())
    if operation is None or operation.stopping != "cancelled":
        return
    operation.settling = True
    if execution._has_checkpoint(config["job_dir"]):
        execution._recover_checkpoint(config)


def _owner():
    """The operation a process started by this thread belongs to, or None (see the module docstring)."""
    with _GUARD:
        operation = _THREADS.get(threading.get_ident())
        if operation is None and threading.current_thread() is not threading.main_thread():
            operations = [item for items in _RUNNING.values() for item in items.values()]
            operation = operations[0] if len(operations) == 1 else None
        return None if operation is None or operation.settling else operation


def _check(operation):
    if operation is not None and operation.stopping and not operation.settling:
        from ..execution import OperationCancelled
        raise OperationCancelled("The operation was " + operation.stopping + "; it starts and waits for no process")


def _install():
    """Tag the processes of background operations (idempotent; again after a worker restored the
    Popen it had replaced)."""
    if getattr(subprocess.Popen, "_nanolize_operations", False):
        return
    from ..execution_backends import process_identity, terminate_owned_processes

    class Popen(subprocess.Popen):
        _nanolize_operations = True

        def __init__(self, *args, **kwargs):
            operation = _owner()
            _check(operation)
            self._operation = operation
            super().__init__(*args, **kwargs)
            if operation is not None:
                identity = process_identity(self.pid)
                if identity:
                    with _GUARD:
                        operation.processes.append(identity)
                    if operation.stopping:  # cancelled while it started: the cancel did not see it
                        terminate_owned_processes(identity)

        def wait(self, timeout=None):
            code = super().wait(timeout)
            _check(getattr(self, "_operation", None))
            return code

        def poll(self):
            code = super().poll()
            _check(getattr(self, "_operation", None))
            return code
    subprocess.Popen = Popen
