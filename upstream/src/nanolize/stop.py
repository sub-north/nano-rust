# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize stop``: end the nanolize processes that earlier sessions left running (Linux, macOS).

Codex keeps the ``nanolize plugin-serve`` MCP server of each finished conversation, and job
workers, review services and run pages outlive the session that started them, each on the
code it started with. This scans the caller's own processes through /proc (macOS: ps and sysctl):

- job workers (``-m nanolize.execution --worker``) are cancelled: SIGTERM makes a worker cancel
  its job and release its runner processes itself. A job with a checkpoint can be resumed
  (nanolize job-resume); one stopped before its first checkpoint cannot;
- review services and run pages stop; their SIGTERM handlers mark their receipts stopped;
- the workers of test environment installations (``-m nanolize.test_environment --worker``) stop:
  SIGTERM makes a worker end its installer and close its preparation as interrupted, so no
  installation goes on after a stop;
- MCP servers stop when they run code other than the caller's. A pinned server names its
  runtime copy in ``NANOLIZE_RUNTIME`` (see runtime.pin); an unpinned one counts as other
  code. ``include_current`` also stops other sessions' servers on the caller's code.

The caller and its ancestors are never signalled, and each process's start time and owner
are checked again right before its signal.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
import signal
import sys
import time

from .codex_trust import forget_job_trust
from .execution_backends import process_identities, process_identity, process_matches
from .runtime import PINNED, target as runtime_target

WORKERS = {"nanolize.execution": "job", "nanolize.execution_server": "review_service",
           "nanolize.run_dashboard": "run_page",
           # The worker of a test environment's installation (test_environment._launch): on SIGTERM it stops
           # its installer and closes the preparation as interrupted.
           "nanolize.test_environment": "environment_installer",
           # The worker of a trial before a job (check_trial._launch): on SIGTERM it ends what the trial waits in
           # and closes the trial as interrupted. Before it had a worker, the trial ended with the server that ran it.
           "nanolize.check_trial": "check_trial"}
ORDER = ("job", "environment_installer", "check_trial", "review_service", "run_page", "mcp_server")
JOB_WAIT, SERVICE_WAIT, KILL_WAIT = 30.0, 5.0, 2.0  # seconds; services still running get SIGKILL
ACTIONS = {"job": ("would_cancel", "cancelled")}  # (dry run, done); other kinds stop
# What a cancelled job can still do, said whenever a job is (or would be) cancelled.
JOBS_CANCELLED = ("a cancelled job with a checkpoint can be resumed (nanolize job-resume), one stopped before its "
                  "first checkpoint cannot")
_MACOS = sys.platform == "darwin"  # no /proc: ps lists processes, sysctl reads argv and environment


def _kind(argv):
    """Which nanolize process a command line starts, if any."""
    python = bool(argv) and os.path.basename(argv[0]).startswith("python")
    for index, word in enumerate(argv):
        rest = argv[index + 1:]
        if python and word == "-m" and rest:
            if rest[0] in WORKERS and "--worker" in rest[1:]:
                return WORKERS[rest[0]]
            if rest[:2] == ["nanolize", "plugin-serve"]:
                return "mcp_server"
        # The console script, executed directly or through its interpreter.
        if index == int(python) and os.path.basename(word) == "nanolize" and rest[:1] == ["plugin-serve"]:
            return "mcp_server"
    return None


def _procargs(pid):
    """macOS: argv and environment from sysctl KERN_PROCARGS2, NUL-separated like /proc's files."""
    libc = ctypes.CDLL(None, use_errno=True)
    mib, size = (ctypes.c_int * 3)(1, 49, pid), ctypes.c_size_t()  # CTL_KERN, KERN_PROCARGS2
    if libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "sysctl KERN_PROCARGS2")
    buffer = ctypes.create_string_buffer(size.value)
    if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "sysctl KERN_PROCARGS2")
    data = buffer.raw[:size.value]
    argc, rest = int.from_bytes(data[:4], sys.byteorder), data[4:]
    rest = rest[rest.index(b"\0"):].lstrip(b"\0").split(b"\0")  # skip the executable path and padding
    words = rest[argc:] + [b""]
    environment = words[:words.index(b"")]  # the environment ends at the first empty string
    return {"cmdline": b"\0".join(rest[:argc]) + b"\0", "environ": b"\0".join(environment) + b"\0"}


def _read(pid, name):
    if _MACOS:
        return _procargs(pid)[name]
    return Path("/proc", str(pid), name).read_bytes()


def _environment(pid):
    pairs = (item.partition(b"=") for item in _read(pid, "environ").split(b"\0") if item)
    return {os.fsdecode(key): os.fsdecode(value) for key, _, value in pairs}


def _runtime():
    """The runtime copy that runtime.pin uses for this code."""
    return str(runtime_target())


@lru_cache(maxsize=1)
def _boot_time():
    return next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                if line.startswith("btime "))


def _started(record):
    if _MACOS:  # ps start text, in UTC (see execution_backends._ps)
        start = datetime.strptime(record["start"], "%a %b %d %H:%M:%S %Y").replace(tzinfo=timezone.utc)
        return datetime.fromtimestamp(start.timestamp()).isoformat(timespec="seconds")
    seconds = _boot_time() + int(record["start"]) / os.sysconf("SC_CLK_TCK")
    return datetime.fromtimestamp(seconds).isoformat(timespec="seconds")


def _pids():
    if _MACOS:
        return [item["pid"] for item in process_identities()]
    return [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]


def _protected():
    """The calling process and its ancestors."""
    protected, pid = set(), os.getpid()
    while pid > 0 and pid not in protected:
        protected.add(pid)
        record = process_identity(pid)
        pid = record["ppid"] if record else 0
    return protected


def find_processes(include_current=False):
    """This user's nanolize processes, in stopping order; reads only."""
    if not _MACOS and not Path("/proc/self/stat").is_file():
        raise RuntimeError("nanolize stop finds processes through /proc or macOS ps, "
                           "so it works on Linux and macOS only")
    runtime, protected, found = _runtime(), _protected(), []
    for pid in _pids():
        record = process_identity(pid)
        if not record or record["uid"] != os.getuid() or record["zombie"] or pid in protected:
            continue
        try:
            kind = _kind([os.fsdecode(word) for word in _read(pid, "cmdline").rstrip(b"\0").split(b"\0")])
            environment = _environment(pid) if kind else {}
        except OSError:
            continue  # it ended meanwhile
        if kind:
            code = "current" if runtime in (environment.get(PINNED),
                                            environment.get("PYTHONPATH", "").split(os.pathsep)[0]) else "other"
            found.append({"kind": kind, "pid": pid, "started": _started(record), "code": code, "identity": record,
                          "target": kind != "mcp_server" or code == "other" or include_current})
    return sorted(found, key=lambda item: (ORDER.index(item["kind"]), item["pid"]))


def _signal(items, signum):
    for item in items:
        if process_matches(item["identity"]):  # still the process found, not a reused PID
            try:
                os.kill(item["pid"], signum)
            except OSError:
                pass


def _wait(items, seconds):
    """The items still running after up to ``seconds``."""
    deadline = time.monotonic() + seconds
    while any(process_matches(item["identity"]) for item in items) and time.monotonic() < deadline:
        time.sleep(0.1)
    return [item for item in items if process_matches(item["identity"])]


def stop_processes(*, dry_run=False, include_current=False):
    """Cancel jobs (their workers), then stop the workers of environment installations, review
    services, run pages and MCP servers on other code.

    ``dry_run`` lists what would happen and signals nothing. The summary says what a cancelled job
    can still do (JOBS_CANCELLED).
    """
    processes = find_processes(include_current)
    for kind in ORDER:
        batch = [item for item in processes if item["kind"] == kind and item["target"]]
        planned, done = ACTIONS.get(kind, ("would_stop", "stopped"))
        left = []
        if batch and not dry_run:
            _signal(batch, signal.SIGTERM)
            left = _wait(batch, JOB_WAIT if kind == "job" else SERVICE_WAIT)
            if left and kind != "job":  # a job worker is never killed: its cleanup releases runners
                _signal(left, signal.SIGKILL)
                left = _wait(left, KILL_WAIT)
        for item in batch:
            item["action"] = planned if dry_run else "still_running" if item in left else done
        if kind == "job":  # no paused job needs Codex to trust its authoring folder any more
            trust = forget_job_trust(dry_run=dry_run)
    listed = [{"kind": item["kind"], "pid": item["pid"], "started": item["started"], "code": item["code"],
               "action": item.get("action", "kept")} for item in processes]
    counts = Counter(item["action"] for item in listed)
    summary = (", ".join(f"{count} {action.replace('_', ' ')}" for action, count in counts.items())
               or "no nanolize processes found")
    summary += f"; {'would remove' if dry_run else 'removed'} {len(trust)} Codex trust entries for job folders"
    if any(item["action"] in ACTIONS["job"] for item in listed):
        summary += "; " + JOBS_CANCELLED
    return {"schema_version": 1, "operation": "stop", "dry_run": dry_run, "processes": listed,
            "codex_trust_entries": trust, "summary": summary}
