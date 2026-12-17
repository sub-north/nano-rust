# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the toolkits of nanolize.compiled share: starting a program under limits, the places a compiler
names, one build of a directory at a time.

A toolkit starts no program itself: every one (a compiler, a build tool, a helper of the verifier's) goes
through the ``execute`` its caller gave, and through execute here where the caller gave none. That one starts
the program in a session of its own, so that it and whatever it left running are ended together when its
time is over, and under a limit of processes (limited), so that a program that starts processes without end
stops at the limit and not at the machine's. Its output is kept in files, not in pipes, so that megabytes of
a compiler's notes neither stop it nor stay in memory; only the start and the end are read back.

A compiler's output is never handed on whole: it names the files of the tree and of the designed files, and
an author or a designer is told only where an error is and the compiler's word for it (places).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import tempfile
import time
from pathlib import Path

PROCESS_LIMIT = 4096   # processes of the account while a started program runs (the shell's ``ulimit``)
# The limit of processes is ``-u`` in bash, ksh and zsh and ``-p`` in dash and ash, where ``-u`` is no option.
# It is set where the caller's own is higher or none: a lower one stays as it is. And no core file: a program
# that dies by a signal (a compiler that crashes, a designed file's case) would else leave one in its working
# directory, which is the tree.
_LIMIT = ('ulimit -c 0 2>/dev/null; now=$(ulimit -u 2>/dev/null || ulimit -p 2>/dev/null); '
          'if [ "$now" = unlimited ] || [ "${now:-0}" -gt %d ] 2>/dev/null; then ulimit -u %d 2>/dev/null || ulimit -p %d 2>/dev/null; fi; '
          'exec "$@"')
MAX_OUTPUT = 256 * 1024  # bytes read back of a program's output: this much of its start and of its end
TAIL = 4000            # characters of a log's end that a result keeps
MAX_PLACES = 20        # places kept of one build
MAX_WORD = 200         # characters of the compiler's word for one place
KILL_WAIT = 5          # seconds a program is given to end after it was told to
SWEEPS = 100           # times the processes of a session are looked for and ended, until none is left
SLOW_COUNTS = "NANOLIZE_SLOW_COUNTS"  # in a program's environment: the file its slowdown keeps its counts in
# What a slowdown by statement (Go, Rust) counts of what it decided, in the file's order, each a 64-bit integer
# in the machine's byte order: outermost calls into the slowed files; calls entered below one; nanoseconds the
# outermost calls took as they were counted; nanoseconds set out to spend again; outermost calls whose time was
# cut to the processor time used meanwhile; readings of the processor time at an entry; nanoseconds the marking
# of one call was measured to take; the program's factor in millionths.
SLOW_COUNTED = ("calls", "below", "seen", "spend", "held", "read", "marking", "factor")

# ``file:line[:column]: [fatal ]error: word``, as GCC and Clang write a diagnostic.
_DIAGNOSTIC = re.compile(r"^(?P<file>[^\s:][^:\n]*):(?P<line>\d+)(?::\d+)?:\s*(?:fatal\s+)?error:\s*(?P<word>.*)$")
# What a linker says of a symbol, with or without a place in a source file before it.
_LINK = re.compile(r"^(?:.*?:\s)??(?:(?P<file>[^\s:()][^:()\n]*):(?:(?P<line>\d+)|\([^)]*\)):\s*)?"
                   r"(?P<word>(?:undefined reference to|multiple definition of|undefined symbol:?|"
                   r"duplicate symbol|cannot find)\s.*)$")


def limited(argv, processes=PROCESS_LIMIT):
    """``argv`` as it is started: behind a shell line that first sets the limit of processes. Where there is no
    such shell (no POSIX system), ``argv`` itself."""
    if os.name != "posix" or not os.path.exists("/bin/sh"):
        return list(argv)
    return ["/bin/sh", "-c", _LIMIT % (processes, processes, processes), "nanolize-compiled", *argv]


def execute(argv, *, cwd=None, env=None, timeout=None):
    """Run the program ``argv`` to its end: {"status": "passed" | "failed" | "timed_out" | "execution_failed",
    "exit_code", "stdout", "stderr", "seconds"}.

    This is how a toolkit starts a program where its caller names no other way (the ``execute`` of a
    toolkit's build): a plain process under the limit of processes, ended with everything in its session
    after ``timeout`` seconds. A job passes its own function of this shape instead, which runs the program
    confined as a check of the verifier's is. "passed" is exit status 0; "execution_failed" a program that
    could not be started (the reason is its stderr; exit_code None, as for one that was ended). Of each
    stream at most MAX_OUTPUT bytes of the start and as much of the end are read back."""
    started = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            process = subprocess.Popen(limited(argv), cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                       start_new_session=True)
        except OSError as error:
            return {"status": "execution_failed", "exit_code": None, "stdout": "",
                    "stderr": type(error).__name__ + ": " + str(error.strerror or error), "seconds": time.monotonic() - started}
        try:
            timed_out = not _ended(process, timeout)
        finally:
            _end(process)
        status = "timed_out" if timed_out else "passed" if process.returncode == 0 else "failed"
        return {"status": status, "exit_code": None if timed_out else process.returncode, "stdout": _kept(out),
                "stderr": _kept(err), "seconds": time.monotonic() - started}


def _kept(stream):
    size = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    data = stream.read(MAX_OUTPUT)
    if size > 2 * MAX_OUTPUT:
        stream.seek(size - MAX_OUTPUT)
        data += b"\n...\n" + stream.read(MAX_OUTPUT)
    else:
        data += stream.read()
    return data.decode("utf-8", "replace")


def said(result):
    """What a program wrote, of an execute's result: its standard error, then its standard output."""
    return "\n".join(text for text in (result.get("stderr"), result.get("stdout")) if text)


def _ended(process, timeout):
    """Wait until ``process`` has ended or ``timeout`` seconds are over: whether it has ended. Where the
    system lets it be asked so, the ended process is not taken away yet: while it is still there, its number
    names its session and no other process's, so that _end ends what it left running and nothing else."""
    if not hasattr(os, "waitid"):
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            return False
        return True
    try:
        if timeout is None:
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            return True
        deadline, pause = time.monotonic() + timeout, 0.0005
        while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
            if time.monotonic() >= deadline:
                return False
            time.sleep(pause)
            pause = min(pause * 2, 0.005)
    except ChildProcessError:  # taken away already
        pass
    return True


def _end(process):
    """End what is left of ``process``'s session: the program itself where its time was over, and what it
    started and left behind in any case. Then the process is taken away.

    The program is the leader of a session of its own. What it started in its own group is ended with the
    group. What set itself apart in a group of its own (a build tool starts every compiler so, the runner
    every case) is still of the session: every process of it is looked for and ended, until none is left.
    Only a process that started a session of its own is beyond this (a system without a table of processes
    ends the group alone)."""
    if os.name == "posix":
        if process.returncode is None:  # still there, running or ended: its number is its session's
            with contextlib.suppress(OSError):
                os.killpg(process.pid, signal.SIGKILL)
        for _ in range(SWEEPS):
            left = _session(process.pid)
            if not left:
                break
            for pid in left:
                _kill(pid, process.pid)
            time.sleep(0.02)
    elif process.poll() is None:
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(KILL_WAIT)


def _of_session(pid):
    """The session the process ``pid`` is of and whether it still runs, from the system's table: (session,
    running), or None where it is not there (any more) or there is no table."""
    try:
        with open("/proc/%d/stat" % pid, "rb") as stream:
            fields = stream.read().decode("ascii", "replace").rpartition(")")[2].split()
    except OSError:
        return None
    return (int(fields[3]), fields[0] != "Z") if len(fields) > 3 and fields[3].lstrip("-").isdigit() else None


def _session(leader):
    """The processes of the session ``leader`` leads that still run (the leader itself left out), or None
    where the system has no table of processes."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    found = []
    for name in names:
        if name.isdigit() and int(name) != leader:
            said = _of_session(int(name))
            if said is not None and said == (leader, True):
                found.append(int(name))
    return found


def _kill(pid, leader):
    """End the process ``pid`` of the session ``leader``. Where the system gives a handle on a process, the
    signal goes to the process that was looked at and no other (a number can be another process's a moment
    later)."""
    opened = getattr(os, "pidfd_open", None)
    send = getattr(signal, "pidfd_send_signal", None)
    with contextlib.suppress(OSError):
        if opened is None or send is None:
            os.kill(pid, signal.SIGKILL)
            return
        handle = opened(pid)
        try:
            if _of_session(pid) == (leader, True):
                send(handle, signal.SIGKILL)
        finally:
            os.close(handle)


def tail(text, limit=TAIL):
    """The end of ``text``, at most ``limit`` characters, from the start of a line where one starts there."""
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    first = cut.find("\n")
    return cut[first + 1:] if 0 <= first < limit // 4 else cut


def places(log, tree=None, known=()):
    """Where a compiler or a linker found errors, from its output ``log``: [{"file", "line", "word"}], at
    most MAX_PLACES, each once, in the order of the log.

    ``file`` is the path from ``tree`` for a file inside it (``known``: {path a tool may write: the name it
    is told by}, for files outside it such as the verifier's own); any other file is told by its name alone,
    so that no place holds a path of the machine. ``line`` is None where the tool named none (a linker
    without debugging information). ``word`` is the tool's own sentence for the place, one line of at most
    MAX_WORD characters, with the tree's path taken out."""
    root = os.path.realpath(tree) if tree is not None else None
    found, seen = [], set()
    for line in log.splitlines():
        match = _DIAGNOSTIC.match(line.strip()) or _LINK.match(line.strip())
        if not match:
            continue
        place = {"file": _told(match.group("file"), tree, root, known),
                 "line": int(match.group("line")) if match.group("line") else None,
                 "word": tellable(match.group("word"), tree)}
        key = (place["file"], place["line"], place["word"])
        if key not in seen:
            seen.add(key)
            found.append(place)
            if len(found) >= MAX_PLACES:
                break
    return found


def tellable(word, tree=None):
    """A tool's sentence as it may be told: one line of at most MAX_WORD characters, without the path of
    ``tree`` (as it was given and as it resolves) and without control characters."""
    word = str(word).strip()
    for path in filter(None, (str(tree) if tree is not None else None, os.path.realpath(tree) if tree is not None else None)):
        word = word.replace(path + os.sep, "").replace(path, ".")
    return "".join(character if character >= " " and character != "\x7f" else " " for character in word)[:MAX_WORD]


def _told(file, tree, root, known):
    """What the file a tool named is told by (see places); None where it named none."""
    if not file:
        return None
    for path, name in dict(known).items():
        if file == path or os.path.realpath(file) == os.path.realpath(path):
            return name
    if root is not None:
        path = file if os.path.isabs(file) else os.path.join(str(tree), file)
        real = os.path.realpath(path)
        if real == root or real.startswith(root + os.sep):
            return Path(os.path.relpath(real, root)).as_posix()
    return os.path.basename(file)


def place_line(place):
    """One place as a line: ``file:line: word`` (``file: word`` without a line, ``word`` without a file)."""
    where = ":".join(str(part) for part in (place.get("file"), place.get("line")) if part is not None)
    return (where + ": " if where else "") + str(place.get("word") or "")


@contextlib.contextmanager
def locked(directory):
    """Hold ``directory`` (made where it is not there) for one build at a time: two checks of one tree that
    start together build one after the other, and the second finds what the first built. Where the file
    system has no locks the build goes on without one."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # no POSIX system
        yield
        return
    with open(directory / ".lock", "a") as stream:
        held = True
        try:
            fcntl.flock(stream, fcntl.LOCK_EX)
        except OSError:
            held = False
        try:
            yield
        finally:
            if held:
                with contextlib.suppress(OSError):
                    fcntl.flock(stream, fcntl.LOCK_UN)


def digest(*parts):
    """A short name for ``parts`` (anything JSON holds): the same for the same parts, wherever it is asked."""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def write_json(path, value):
    """Write ``value`` to ``path`` so that a reader finds the old file or the new one, never a part."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def slow_counts(path):
    """What the slowdown decided in the program that last started with ``SLOW_COUNTS`` naming ``path``
    (``SLOW_COUNTED`` by name), ``None`` where there is no such file: a program without a slowed file keeps
    none, and neither does one whose slowdown is the compiler's (C and C++: no statement runs). The file is the
    memory the counts are kept in: current while the program runs and after it ended in any way. The counts
    are the process's: of one workload where the program ran that one alone, and of the last case where every
    case is a process. They are the same on every machine, which a time is not."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if len(data) != 8 * len(SLOW_COUNTED):
        return None
    return dict(zip(SLOW_COUNTED, struct.unpack("=%dq" % len(SLOW_COUNTED), data)))


def cores():
    """How many processors this process may use: the default number of compiler calls at a time."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def relative(path, what="a path"):
    """``path`` as a path from the tree, in POSIX form; ValueError for one that is absolute, empty or leads
    out of the tree."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(what + " must be a path from the tree, not " + repr(path))
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    if path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", path) or ".." in parts:
        raise ValueError(what + " must stay inside the tree: " + repr(path))
    return "/".join(parts) or "."
