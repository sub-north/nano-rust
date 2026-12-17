# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned execution leases for local processes and explicitly configured Slurm jobs.

Backends run the *same* trusted nanolize worker; they never reinterpret a verification
result. Scheduler success only means that worker exited, not that behavior passed.
All lease files and command output are owner-private, outside the target checkout.
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import getpass
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time

from .records import read_json, write_json

MAX_LEASE_BYTES = 1024 * 1024
KILL_WAIT = 5.0  # seconds a SIGKILLed process may take to end
# A job worker stops its own processes and saves its receipts and record when it gets SIGTERM
# (see execution._worker); a cancellation gives it this long before its process tree is killed.
WORKER_GRACE = 10.0
# A job worker rewrites its heartbeat, the job's budget.json, this often (execution._record_consumed).
WORKER_HEARTBEAT = 5.0
# What a reader that cannot see a worker's process makes of that heartbeat (see heartbeat): a beat
# younger than HEARTBEAT_FRESH by the reader's clock is a living worker's, and the worker is gone only
# once the reader has then watched for HEARTBEAT_WATCH seconds without seeing a beat.
HEARTBEAT_FRESH = 6 * WORKER_HEARTBEAT
HEARTBEAT_WATCH = 4 * WORKER_HEARTBEAT
# Beside a local launch's lease: EXITED, the last thing its worker writes when it ends by itself
# (execution._worker), which tells such a reader at once what the heartbeat tells after its window;
# SILENT, the state in which a watch found the heartbeat silent, so that the watch is made once.
EXITED, SILENT = "exited.json", "silent.json"


def save_record(path, value):
    """An owner-private lease or process record (see records.write_json); effort runners use it too."""
    write_json(path, value, indent=None)


def read_record(path):
    return read_json(path, limit=MAX_LEASE_BYTES)


class FileLocksUnsupported(OSError):
    """A directory nanolize keeps locks in is on a filesystem without file locks.

    Every lock is needed (job registry, job control, one job per repository), so there is no
    lock-free way on: the owner moves the directory. ``public_reason`` is what a browser may read.
    """
    public_reason = ("the service keeps its state on a filesystem without file locks; its owner must start the "
                     "review again with another --state-root")


# What flock raises on a mount that has no file locks (some network and container filesystems).
_NO_LOCKS = {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOLCK}


def _flock(stream, operation, path):
    import fcntl
    try:
        fcntl.flock(stream.fileno(), operation)
    except OSError as error:
        if error.errno not in _NO_LOCKS:
            raise  # also a lock another process holds (BlockingIOError)
        raise FileLocksUnsupported(error.errno, "The filesystem of " + str(path.parent) + " does not support file "
                                   "locks (" + os.strerror(error.errno) + "), which nanolize needs there. Choose "
                                   "another --state-root on a filesystem with file locks, such as a local disk; "
                                   "if this directory is the repository's .git, move the repository") from error


def require_file_locks(directory):
    """Refuse a directory nanolize keeps locks in (the state root, the repository's Git directory)
    whose filesystem has no file locks (FileLocksUnsupported), before anything is kept or started:
    each job would fail at its first lock there. Takes one lock on a probe file, which does not stay."""
    probe = Path(directory) / (".lock-probe-" + str(os.getpid()))
    try:
        with file_lock(probe):
            pass
    finally:
        probe.unlink(missing_ok=True)


@contextmanager
def file_lock(path, *, timeout=None):
    """Hold an exclusive owner-private advisory lock on ``path``.

    ``timeout`` (seconds) bounds the wait for readers that must not hang behind a
    stopped holder; ``TimeoutError`` is raised when it elapses. ``None`` waits.
    The kernel releases the lock when its holder exits, so no lock goes stale.
    A filesystem without file locks raises FileLocksUnsupported; nothing runs unlocked.
    """
    import fcntl
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        os.chmod(path, 0o600)
        if timeout is None:
            _flock(stream, fcntl.LOCK_EX, path)
        else:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    _flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB, path)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Another process holds " + path.name + "; retry shortly") from None
                    time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


_PROC = Path("/proc").is_dir()


def _ps(*selector):
    """macOS: no /proc, so read pid, ppid, uid, state and start time from ps (minus ps itself)."""
    popen = subprocess.Popen
    while getattr(popen, "_nanolize_operations", False):
        # Background operations tag the processes they start through a Popen subclass that asks
        # for this identity; the ps probe itself is no operation's process, and must not recurse.
        popen = popen.__mro__[1]
    process = popen(["/bin/ps", *selector, "-o", "pid=,ppid=,uid=,stat=,lstart="],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                               env={"LC_ALL": "C", "TZ": "UTC"})  # the same start text in every caller
    rows = [line.split(None, 4) for line in process.communicate()[0].splitlines()]
    return [{"pid": int(pid), "start": start.strip(), "ppid": int(ppid), "uid": int(uid),
             "zombie": state.startswith("Z")} for pid, ppid, uid, state, start in
            (row for row in rows if len(row) == 5) if int(pid) != process.pid]


def process_identities():
    """Identities of every visible process: one /proc scan, or one ps listing on macOS."""
    if not _PROC:
        return _ps("-A")
    found = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            item = process_identity(int(path.name))
            if item:
                found.append(item)
    return found


def process_identity(pid):
    """Start time and uid (Linux start ticks, or macOS ps start time) prevent a stale lease
    from signalling a reused PID."""
    if not _PROC:  # macOS: same fields from ps; start time has one-second resolution
        rows = _ps("-p", str(int(pid)))
        return rows[0] if rows else None
    try:
        path = Path("/proc", str(pid))
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "start": fields[19], "ppid": int(fields[1]),
                "uid": path.stat().st_uid, "zombie": fields[0] == "Z"}
    except (OSError, IndexError, ValueError):
        return None


def process_matches(record):
    pid = record.get("pid")
    if type(pid) is not int or pid <= 0 or not record.get("start"):
        return False
    current = process_identity(pid)
    return bool(current and not current["zombie"] and current["start"] == record["start"]
                and current["uid"] == record.get("uid"))


def machine():
    """What tells the process table this process reads from every other one: the host's name, the
    kernel's boot id and the PID namespace. The name alone does not: two containers on one node can
    share a name and no process table, and a node that restarted kept its name and none of its
    processes. A part this system does not tell (no /proc) is None."""
    def told(read, path):
        try:
            return str(read(path)).strip() or None
        except OSError:
            return None
    return {"host": socket.gethostname(),
            "boot_id": told(lambda path: Path(path).read_text(), "/proc/sys/kernel/random/boot_id"),
            "pid_namespace": told(os.readlink, "/proc/self/ns/pid")}


def on_this_machine(handle):
    """Whether the process a local lease names is one of the table this process reads: True or
    False by the machine the lease recorded (see machine), None for a lease that recorded none
    (one written before leases did). The kernel's boot id and the PID namespace name a process
    table by themselves: where both sides tell both, they decide whatever the host is called now
    (a host that was renamed under its job, containers that share a PID namespace under names of
    their own). Taken for another machine, a worker that was killed left the children it had
    recorded running, unreported and unended. Elsewhere all three parts are compared."""
    recorded = handle.get("machine")
    if not isinstance(recorded, dict):
        return None
    here, table = machine(), ("boot_id", "pid_namespace")
    if all(recorded.get(part) and here[part] for part in table):
        return all(recorded[part] == here[part] for part in table)
    return recorded == here


def heartbeat_files(handle):
    """The files that show a local worker alive to a reader that cannot see its process: the
    launch's lease, written when the worker is started, and the job's budget.json, which the worker
    rewrites every WORKER_HEARTBEAT seconds from then on. The lease lies beside the launch's
    children.json, two directories below the job's (execution._launch)."""
    launch = Path(handle.get("children_path", "/nonexistent-nanolize-lease/children.json")).parent
    return [launch / "lease.json", launch.parent.parent / "budget.json"]


def _beat(path):
    """(inode, modification time in ns, size) of a heartbeat file; None when it is not there. Read
    from the opened file: on a network filesystem an open asks the server, where a stat by name may
    be answered from this client's cache."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        stat = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def exited(handle):
    """Whether the worker of a local lease said that it has ended (EXITED beside its lease)."""
    return Path(handle.get("children_path", "/nonexistent-nanolize-lease/children.json")).with_name(EXITED).is_file()


_AHEAD = {}  # heartbeat file -> seconds this machine's clock is ahead of the clock that stamps it (heartbeat)


def heartbeat(files):
    """Whether a worker whose process this machine cannot see lives, by the files it keeps new
    (heartbeat_files): {"alive", "age_seconds"}, the age being the newest file's by this machine's
    clock (0 for a beat seen while watching, None where no file is there).

    A beat younger than HEARTBEAT_FRESH is a living worker's. That compares two clocks, the one
    that stamped the file (the worker's machine's or the file server's) and this machine's, which
    may differ, so it is trusted only for the answer that changes nothing. Before a worker is
    taken for gone, which lets the caller end its job, the files are watched for HEARTBEAT_WATCH
    seconds of this machine's monotonic clock, and a file that changes meanwhile is a beat
    whatever the clocks say. A beat stamped later than this machine's clock by more than one
    period shows that the clocks differ, and is watched in the same way instead of being trusted.

    The watch ends with a look that began after its length had passed, however long a look takes
    on a slow file system: counted on the clock alone, one slow look made the whole watch. A beat
    seen while watching is at most one look old, so what its time says beyond that is what the two
    clocks differ by: this process remembers it (_AHEAD) and judges later reads with it, where
    every read of a living worker watched until the next beat before. And the state in which a
    watch found the files silent is kept beside the first of them (SILENT): a reader that finds
    them in that state again answers at once, where each call that settles nothing (an owner's
    call, a resume that is refused) watched again before."""
    key, memo = str(files[-1]), Path(files[0]).with_name(SILENT)

    def read():
        beats = [_beat(path) for path in files]
        newest = max((beat[1] for beat in beats if beat), default=None)
        return beats, newest, None if newest is None else time.time() - newest / 1e9 - _AHEAD.get(key, 0.0)

    def gone(age):
        return {"alive": False, "age_seconds": None if age is None else round(max(age, 0.0), 1)}

    before, stamped, age = read()
    if age is not None and -WORKER_HEARTBEAT <= age <= HEARTBEAT_FRESH:
        return {"alive": True, "age_seconds": round(max(age, 0.0), 1)}
    silent = {"beats": [beat and list(beat) for beat in before]}
    try:
        if read_record(memo) == silent:
            return gone(age)  # watched in this very state before
    except (OSError, ValueError):
        pass
    deadline = time.monotonic() + HEARTBEAT_WATCH
    while True:
        time.sleep(HEARTBEAT_WATCH / 40)
        last = time.monotonic() >= deadline  # asked before the look, which may be slow
        beats, newest, age = read()
        if beats != before:
            if newest is not None and (stamped is None or newest > stamped):  # a new beat, not a file that went
                _AHEAD[key] = _AHEAD.get(key, 0.0) + age
            return {"alive": True, "age_seconds": 0.0}
        if last:
            break
    try:
        save_record(memo, silent)
    except OSError:
        pass
    return gone(age)


def worker_lives(handle):
    """Whether the worker of a local lease lives: its process is in this machine's table or, where
    that table is not known to be the worker's (the lease names another machine, or none), it has
    not said that it ended (exited) and its heartbeat says so (heartbeat, which may watch for
    HEARTBEAT_WATCH seconds before it says no)."""
    here = on_this_machine(handle)
    if here is not False and process_matches(handle):
        return True
    return not here and not exited(handle) and heartbeat(heartbeat_files(handle))["alive"]


def descendant_identities(record):
    """Every live descendant of an unchanged owned process, found by one process scan."""
    if not process_matches(record):
        return []
    discovered = [item for item in process_identities() if item["uid"] == record["uid"]]
    result, frontier = [], [record["pid"]]
    while frontier:
        parent = frontier.pop()
        children = [p for p in discovered if p["ppid"] == parent]
        result.extend(children)
        frontier.extend(p["pid"] for p in children)
    return result


def _gone(processes, seconds):
    """Wait up to ``seconds`` for ``processes`` to exit; True once none is left."""
    deadline = time.monotonic() + seconds
    while any(process_matches(p) for p in processes):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def terminate_owned_processes(record, *, include_root=True, grace=0.3):
    """Signal only verified descendants of an unchanged owned process identity."""
    if not process_matches(record) or record.get("uid") != os.getuid():
        return {"stopped": not process_matches(record), "signalled": 0}
    if include_root and record["pid"] == os.getpid():
        raise ValueError("Refusing to terminate the calling process")
    selected = descendant_identities(record)[::-1]
    if include_root:
        selected.append(record)
    for item in selected:
        if process_matches(item):
            try:
                os.kill(item["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
    _gone(selected, grace)
    killed = [item for item in selected if process_matches(item)]
    for item in killed:
        try:
            os.kill(item["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    # A killed process is gone only once the kernel has ended it; on a busy machine that takes a
    # moment, and reporting it alive meanwhile leaves the owner a cleanup that is already done.
    _gone(killed, KILL_WAIT)
    return {"stopped": not any(process_matches(p) for p in selected),
            "signalled": len(selected)}


def normalize_backend(value=None):
    value = {"kind": "local"} if value is None else dict(value)
    kind = value.get("kind", "local")
    allowed = {"kind"} if kind == "local" else {
        "kind", "shared_root", "partition", "account", "cpus", "memory_mb",
        "gpus", "time_minutes", "python", "nodes"}
    if kind not in {"local", "slurm"} or set(value) - allowed:
        raise ValueError("Unsupported execution backend or options")
    value["kind"] = kind
    if kind == "slurm":
        root = value.get("shared_root")
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError("Slurm requires an explicit absolute shared_root")
        value["shared_root"] = str(Path(root).resolve())
        for field, default in (("cpus", 1), ("memory_mb", 4096), ("gpus", 0),
                               ("time_minutes", 120), ("nodes", 1)):
            number = value.get(field, default)
            if type(number) is not int or number < (0 if field == "gpus" else 1):
                raise ValueError("Invalid Slurm resource: " + field)
            value[field] = number
        if value["nodes"] != 1:
            raise ValueError("The current worker supports one node; distributed checks need an explicit launcher")
        for field in ("partition", "account"):
            if field in value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value[field]):
                raise ValueError("Invalid Slurm " + field)
        if "python" in value and (not isinstance(value["python"], str)
                                  or not Path(value["python"]).is_absolute()):
            raise ValueError("Slurm python must be an absolute executable path")
    return value


class LocalBackend:
    kind = "local"

    def __init__(self, config=None):
        self.config = normalize_backend(config)
        self.processes = {}

    def probe(self, requirements=None):
        req = requirements or {}
        unsupported = []
        if req.get("cpus", 1) > (os.cpu_count() or 1):
            unsupported.append("cpu_count")
        if req.get("nodes", 1) > 1:
            unsupported.append("multi_node")
        if req.get("gpus", 0) and not any(Path("/dev").glob("nvidia[0-9]*")):
            unsupported.append("gpu_device")
        return {"kind": self.kind, "available": os.name == "posix",  # macOS reads identities from ps
                "supported": not unsupported, "unsupported": unsupported,
                "capabilities": {"cpu": True, "gpu": "device-dependent", "nodes": 1,
                                 "submit": True, "poll": True, "cancel": True}}

    def submit(self, argv, *, cwd, env, lease_path, owner, timeout=None):
        path = Path(lease_path)
        with file_lock(path.with_suffix(".lock")):
            if path.exists():
                return self._owned(read_record(path), owner)
            log_path = path.parent / "worker.log"
            with log_path.open("ab", buffering=0) as log:
                os.chmod(log_path, 0o600)
                process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
            identity = process_identity(process.pid)
            if not identity:
                process.terminate()
                process.wait(timeout=5)
                raise RuntimeError("Cannot establish owned process identity")
            # The machine whose process table holds the worker: a reader on another one does not
            # take a process it cannot see for one that stopped (see poll).
            handle = {"schema_version": 1, "kind": self.kind, "owner": owner,
                      **identity, "log_path": str(log_path), "submitted_at": time.time(),
                      "children_path": str(path.parent / "children.json"), "machine": machine()}
            try:
                save_record(path, handle)
            except BaseException:
                # Without its lease the worker could never be found or cancelled.
                process.kill()
                process.wait(timeout=5)
                raise
            self.processes[owner] = process
            return handle

    @staticmethod
    def _owned(handle, owner):
        if handle.get("owner") != owner or handle.get("kind") != "local":
            raise ValueError("Backend lease belongs to another owner")
        return handle

    def poll(self, handle, *, owner):
        """Whether the worker runs. On the machine its lease names, this machine's process table
        says so. On another machine or in another container (or where the lease names none) a
        worker that is not in this table is not taken for stopped: its heartbeat says whether it
        lives, and the answer then says where it runs and how old the heartbeat is (``elsewhere``).
        Only a heartbeat that stopped ends such a worker's job from here."""
        self._owned(handle, owner)
        return self._observed(handle, owner, on_this_machine(handle))

    def _observed(self, handle, owner, here):
        """poll's answer; ``here`` as on_this_machine says, or True where the caller saw the worker
        in this machine's table itself (cancel)."""
        process = self.processes.get(owner)
        code = process.poll() if process else None
        running = here is not False and process_matches(handle)
        if not running and not here:
            # Nothing here can tell which of the worker's children live either: they are another
            # table's processes, and the worker ends them itself when it stops.
            beat = {"alive": False} if exited(handle) else heartbeat(heartbeat_files(handle))
            host = (handle.get("machine") or {}).get("host")
            return {"state": "running" if beat["alive"] else "finished", "terminal": not beat["alive"],
                    "worker_stopped": not beat["alive"], "exit_code": code,
                    **({"elsewhere": {
                        "host": host, "heartbeat_age_seconds": beat["age_seconds"],
                        "message": "The job's worker is not a process of this machine (" + socket.gethostname()
                                   + "): its lease names " + (host or "no machine") + ", and its heartbeat is "
                                   + format(beat["age_seconds"], "g") + " seconds old, so it is taken to run "
                                   + ("there" if host else "on another machine or in another container")
                                   + ". The job is left as it is; from here only a heartbeat that has stopped "
                                     "ends it."}} if beat["alive"] else {})}
        children = self._children(handle, owner)
        orphans = not running and any(process_matches(p) for p in children)
        return {"state": "running" if running else "orphaned" if orphans else "finished",
                "terminal": not running and not orphans, "worker_stopped": not running,
                "exit_code": code}

    @staticmethod
    def _children(handle, owner):
        path = Path(handle.get("children_path", "/nonexistent-nanolize-lease"))
        if path.is_file():
            record = read_record(path)
            if record.get("owner") != owner:
                raise ValueError("Child resource lease belongs to another owner")
            return record.get("processes", [])
        return []

    def cancel(self, handle, *, owner):
        self._owned(handle, owner)
        here = on_this_machine(handle)
        if here is False:
            # Another machine's processes: nothing in this machine's table is theirs to signal. The
            # worker stops itself at the job's cancel.json, which its watchdog reads every tick
            # (execution._guard), and its heartbeat tells when it has.
            observed = self._observed(handle, owner, here)
            return {**observed, "cleanup_pending": not observed["terminal"]}
        seen = process_matches(handle)
        if seen and handle.get("uid") == os.getuid():
            # The worker first, alone: killing its tree at once would cut short the cleanup it does
            # itself (the round's or author's receipt, the job record).
            try:
                os.kill(handle["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
            _gone([handle], WORKER_GRACE)
        result = terminate_owned_processes(handle)
        for child in self._children(handle, owner):
            terminate_owned_processes(child)
        # A worker this call saw in this machine's table is this machine's, whatever its lease names.
        observed = self._observed(handle, owner, here or seen or None)
        return {**observed, "cleanup_pending": not observed["terminal"] or not result["stopped"]}


class SlurmBackend:
    kind = "slurm"
    _terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                 "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    COMMAND_TIMEOUT = 30
    # After an uncertain submission, "no job with the owned name" is trusted only
    # after this delay; the scheduler may still be processing a lost request.
    RECONCILE_GRACE = 120

    def __init__(self, config, command=None):
        self.config = normalize_backend(config)
        self.command = command or self._command

    @staticmethod
    def _command(argv):
        try:
            result = subprocess.run(argv, text=True, capture_output=True,
                                    timeout=SlurmBackend.COMMAND_TIMEOUT, check=False)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Scheduler command timed out: " + argv[0]) from error
        if result.returncode:
            raise RuntimeError("Scheduler command failed: " + result.stderr[:2000])
        return result.stdout

    def probe(self, requirements=None):
        missing = [name for name in ("sbatch", "squeue", "sacct", "scancel", "srun")
                   if shutil.which(name) is None]
        req = requirements or {}
        unsupported = [name for name in ("cpus", "gpus", "nodes")
                       if req.get(name, 0) > self.config.get(name, 0)]
        return {"kind": self.kind, "available": not missing, "supported": not unsupported,
                "missing_commands": missing, "unsupported": unsupported,
                "capabilities": {"cpu": True, "gpu": self.config["gpus"], "nodes": 1,
                                 "submit": True, "poll": True, "cancel": True},
                "limitations": ["Queue access and node environment are verified only by an authorized job."]}

    @staticmethod
    def _owned(handle, owner):
        if handle.get("owner") != owner or handle.get("kind") != "slurm":
            raise ValueError("Backend lease belongs to another owner")
        if handle.get("job_id") and not re.fullmatch(r"[0-9]+", handle["job_id"]):
            raise ValueError("Invalid scheduler job id")
        if handle.get("job_name") != "nanolize-" + owner or handle.get("user") != getpass.getuser():
            raise ValueError("Scheduler lease ownership changed")
        return handle

    def submit(self, argv, *, cwd, env, lease_path, owner, timeout=None):
        if not re.fullmatch(r"[a-f0-9-]{32,80}", owner):
            raise ValueError("Invalid scheduler owner identity")
        path = Path(lease_path)
        shared = Path(self.config["shared_root"])
        if not Path(cwd).resolve().is_relative_to(shared) or not path.resolve().is_relative_to(shared):
            raise ValueError("Slurm working and state paths must be inside shared_root")
        with file_lock(path.with_suffix(".lock")):
            if path.exists():
                previous = self._owned(read_record(path), owner)
                if not previous.get("job_id"):
                    # The submit acknowledgement may have been lost. Refuse to resubmit:
                    # a scheduler job might already exist, even if accounting lags.
                    raise RuntimeError("Scheduler submission is uncertain; reconcile the owned job name before retrying")
                return previous
            name = "nanolize-" + owner
            handle = {"schema_version": 1, "kind": self.kind, "owner": owner,
                      "job_name": name, "user": getpass.getuser(), "submitted_at": time.time(),
                      "log_path": str(path.parent / "worker.log"), "lease_path": str(path),
                      "state": "submitting"}
            script = path.parent / "worker.sbatch"
            lines = ["#!/bin/sh", "set -eu", "cd " + shlex.quote(str(cwd))]
            lines += ["export " + key + "=" + shlex.quote(value) for key, value in env.items()
                      if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)]
            # NIL does not reconstruct the login environment (NONE does). Once
            # the owner allowlist is restored, let srun inherit that environment.
            # https://slurm.schedmd.com/sbatch.html#OPT_export
            lines.append("export SLURM_EXPORT_ENV=ALL")
            lines.append("exec srun --kill-on-bad-exit=1 " + shlex.join(argv))
            script.write_text("\n".join(lines) + "\n")
            os.chmod(script, 0o700)
            args = ["sbatch", "--parsable", "--export=NIL", "--job-name=" + name,
                    "--chdir=" + str(cwd), "--output=" + handle["log_path"],
                    "--error=" + handle["log_path"], "--nodes=1", "--ntasks=1",
                    "--cpus-per-task=" + str(self.config["cpus"]),
                    "--mem=" + str(self.config["memory_mb"]) + "M",
                    "--time=" + str(self.config["time_minutes"])]
            # Slurm's latest start is deadline minus the requested runtime.
            # Preserve the owner's full allocation and guard its latest start at
            # nanolize's remaining total budget; the worker keeps the absolute total
            # deadline (including queue time). Do not silently shrink allocation.
            end_deadline = max(1, math.ceil(timeout or 7200)) + self.config["time_minutes"] * 60
            args.append("--deadline=now+" + str(end_deadline) + "seconds")
            for key in ("partition", "account"):
                if self.config.get(key):
                    args.append("--" + key + "=" + self.config[key])
            if self.config["gpus"]:
                args.append("--gpus=" + str(self.config["gpus"]))
            save_record(path, handle)  # Intent precedes the irreversible scheduler submission.
            try:
                result = self.command([*args, str(script)]).strip().split(";", 1)[0]
                if not re.fullmatch(r"[0-9]+", result):
                    raise RuntimeError("Scheduler returned an invalid job identity")
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                # sbatch may have reached the scheduler (for example before a
                # timeout). Never resubmit: poll and cancel reconcile this intent
                # by its unique job name.
                handle.update(state="submission_uncertain", error=str(error)[:500])
                save_record(path, handle)
                raise RuntimeError("Scheduler submission is uncertain: " + str(error)[:500]) from error
            handle.update(job_id=result, state="submitted")
            save_record(path, handle)
            return handle

    def _reconcile(self, handle):
        """Find an uncertain submission by its owned job name; never resubmit.

        Returns the scheduler job id, ``None`` while the outcome is still
        uncertain, or ``"absent"`` once no owned job exists after the grace period.
        """
        name, user = handle["job_name"], handle["user"]
        fields = ["--noheader", "--name=" + name, "--user=" + user]
        rows = self.command(["squeue", *fields, "--format=%i|%.100j|%.100u|%T"]).strip().splitlines()
        if not rows:
            since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(handle.get("submitted_at", time.time()) - 300))
            rows = self.command(["sacct", "-X", "--parsable2", *fields, "--starttime=" + since,
                                 "--format=JobIDRaw,JobName%100,User%100,State,ExitCode"]).strip().splitlines()
        found = set()
        for row in rows:
            parts = [part.strip() for part in row.split("|")]
            if len(parts) >= 3 and parts[1] == name and parts[2] == user and re.fullmatch(r"[0-9]+", parts[0]):
                found.add(parts[0])
        if len(found) > 1:
            raise ValueError("Several scheduler jobs carry this owned name; reconcile them manually")
        if found:
            handle.update(job_id=found.pop(), state="submitted")
            lease = Path(handle.get("lease_path") or Path(handle["log_path"]).parent / "lease.json")
            if lease.is_file() and read_record(lease).get("owner") == handle["owner"]:
                save_record(lease, handle)
            return handle["job_id"]
        if time.time() - handle.get("submitted_at", time.time()) < self.RECONCILE_GRACE:
            return None
        return "absent"

    def poll(self, handle, *, owner):
        self._owned(handle, owner)
        if not handle.get("job_id"):
            reconciled = self._reconcile(handle)
            if reconciled is None:
                return {"state": "unknown", "terminal": False, "exit_code": None}
            if reconciled == "absent":
                # The lost submission never created a scheduler job: nothing to cancel.
                return {"state": "not_submitted", "terminal": True, "worker_stopped": True, "exit_code": None}
        rows = self.command(["squeue", "--noheader", "--jobs=" + handle["job_id"],
                             "--format=%i|%.100j|%.100u|%T"]).strip().splitlines()
        if not rows:
            rows = self.command(["sacct", "-X", "--noheader", "--parsable2",
                                 "--jobs=" + handle["job_id"],
                                 "--format=JobIDRaw,JobName%100,User%100,State,ExitCode"]).strip().splitlines()
        for row in rows:
            parts = [p.strip() for p in row.split("|")]
            if len(parts) < 4 or parts[0] != handle["job_id"]:
                continue
            if parts[1] != handle["job_name"] or parts[2] != handle["user"]:
                raise ValueError("Scheduler identity no longer belongs to this execution owner")
            state = parts[3].split()[0].rstrip("+")
            code = None
            if len(parts) > 4 and re.fullmatch(r"[0-9]+:[0-9]+", parts[4]):
                exit_code, sig = map(int, parts[4].split(":"))
                code = exit_code if not sig else 128 + sig
            return {"state": state.lower(), "terminal": state in self._terminal, "exit_code": code}
        return {"state": "unknown", "terminal": False, "exit_code": None}

    def cancel(self, handle, *, owner):
        status = self.poll(handle, owner=owner)  # verifies scheduler name and user before signalling
        if status["state"] == "unknown":
            return {**status, "cleanup_pending": True}
        if not status["terminal"]:
            self.command(["scancel", handle["job_id"]])
            status = self.poll(handle, owner=owner)
        return {**status, "cleanup_pending": not status["terminal"]}


def execution_backend(config=None):
    value = normalize_backend(config)
    return LocalBackend(value) if value["kind"] == "local" else SlurmBackend(value)
