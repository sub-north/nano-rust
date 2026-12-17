# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launcher of a step that runs under limits: a program of the verifier's own, started in the place of
the step's command, which starts the command as ITS child and stays until every process of the step is gone.

The verifier never imports this file where a step runs: it reads the text and starts its own interpreter with
it (``python -I -S -c <a line that reads the text from a descriptor> <descriptor> <settings> [NAME=VALUE ...] --
<command ...>``, verification._launched; a NAME=VALUE is a variable of the command's that an interpreter would
read for itself), so nothing of a project's tree, of its environment's Python variables or of nanolize's
packages is loaded by the launcher, and its command line is short. It uses what every interpreter has built
in, and one library call.

Why a process between the verifier and the command, and not the verifier itself:

- What the system counts for a process is counted from the process that started it. The largest resident set
  of a command the verifier starts itself is never less than what the verifier's own process held (the mark is
  taken over at the start), so a small command read the verifier's size on both sides of a comparison. A child
  of this small process starts from this process's few megabytes, and its figures are its own.
- A process whose parent has ended belongs to nobody the verifier knows. This process makes itself the one
  that such processes of the step are handed to (a "subreaper"), so every process of the step is always one of
  its descendants, whatever it did to its session, its group, its parent or its environment: all of them are
  counted while the step runs, all of them are waited for, and all that are left at the end are ended here.
- The time of the command is taken here, around the command alone: from just before it is started to the
  moment it is known to have ended. The verifier's own look at its processes, in turns, is no part of it: a
  look that is under way when the command ends is left for it.
- What this process says is its own. The command runs as the same account, so it could open a pipe of this
  process through /proc and write a record of its own choosing, or reach into this process. The record goes to
  a socket (which cannot be opened that way), this process makes itself unreadable to other processes of the
  account before it starts the command (the command is readable again once it is the program it was started
  as), and the verifier takes one whole record and only from a launcher that it saw end by itself with the
  exit status the record says.

What it does, in order: starts the command; waits for it, and looks at the step's processes in turns (their
number, each thread counted, and the memory they hold, where the settings name a limit); when the command has
ended and processes of the step are left, a run whose figures are asked for (``whole``) is waited for until
its last process has ended, with the same looks (its seconds end there: a tool that leaves its work to a
process of its own is not measured by its first process), and any other step waits a short while for
processes that still hold the step's output (as a check's own processes are waited for); it then ends what is
left, and writes what it found to the descriptor it was given, a line a fact, in one piece:

    reaper 0|1               whether orphans of the step are handed to this process on this system
    exit N | signal N        how the command ended (as a wait status says it)
    wall S, cpu S, rss N     the seconds from the start to the end of the command (of a ``whole`` run: to the
                             end of its last process); the processor seconds of every process of the step
                             that ended; the largest resident set of one of them (as the system counts it:
                             kibibytes, bytes on macOS)
    limit KIND ALLOWED SEEN  the step passed a limit (processes: threads; memory: megabytes) and was ended
    left N                   processes that still held the step's output when their wait was over
    told 1                   the verifier asked for the end (its time limit, an interruption)
    late 1                   and the command itself had ended by then: what it left was still there
    error N TEXT             the command could not be started (the system's number and words)
    held HEX                 a file of the memory file system that a process this launcher ended had open or
                             mapped (its path's bytes in hexadecimal): the verifier removes it where it ended
                             the step, which then never reached a clean-up of its own
    done                     the last line: a record without it is none

Told to end (SIGTERM), it ends every process of the step first and then itself. Where it is killed outright
nothing is written, and the verifier ends what it can still find of the step (verification._end_step). Its exit
status repeats the record (the command's own; 128 and the signal's number; 127 where the command could not be
started; 143 where the command had not ended), and the verifier holds the record to it.

What a look costs: the number of the step's processes and their own memory figures take one read of each
process (some milliseconds for a thousand processes of the machine). Only while those figures together pass
the allowance, each process's proportional share is read, which takes the system some milliseconds for each
gigabyte a process maps and holds that process's memory map meanwhile; where the claim confines its run to
processors, this process runs on them too.
"""
import os
import signal
import sys
import time

SUBREAPER = 36       # prctl's PR_SET_CHILD_SUBREAPER
DUMPABLE = 4         # prctl's PR_SET_DUMPABLE
STEP = 0.05          # seconds between two looks while processes are ended or waited for
LINGER = 0.05        # seconds a process that ends with the command may take to be gone, before the step is looked at
ROUNDS = 200         # of ending what is left: every round stops and kills what it finds
KIB = 1024
MEMORY_FILES = b"/dev/shm/"  # the memory file system: what a file there holds is memory, mapped or not
HELD = 32            # files of it that a record names at most


def processes(root, gone=None):
    """{pid: threads} of the processes below ``root`` as /proc lists them now; None where it cannot be read, and
    where ``gone`` says so meanwhile (the command has ended: the look is left, so that its end is taken now)."""
    try:
        names = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return None
    children, threads = {}, {}
    for name in names:
        if gone is not None and gone():
            return None
        try:
            with open("/proc/" + name + "/stat", "rb") as stream:
                fields = stream.read().rpartition(b")")[2].split()
            children.setdefault(int(fields[1]), []).append(int(name))
            threads[int(name)] = int(fields[17])
        except (OSError, ValueError, IndexError):
            continue  # it ended meanwhile
    found, queue = {}, list(children.get(root, ()))
    while queue:
        pid = queue.pop()
        if pid not in found:
            found[pid] = threads[pid]
            queue.extend(children.get(pid, ()))
    return found


def _fields(path, names):
    """{name: its number} of the lines ``Name:   N kB`` of the /proc file ``path``; {} where it cannot be read."""
    found = {}
    try:
        with open(path, "rb") as stream:
            for line in stream:
                name, _, rest = line.partition(b":")
                if name in names:
                    found[name] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        return {}
    return found


def own(pid):
    """The bytes the process ``pid`` holds by its own figures: its anonymous and its shared-memory pages that
    are resident. 0 for a process that has no memory: one that has ended, also while nobody has waited for it
    yet (it is still listed, and holds nothing)."""
    held = _fields("/proc/%d/status" % pid, (b"RssAnon", b"RssShmem"))
    if held:
        return (held.get(b"RssAnon", 0) + held.get(b"RssShmem", 0)) * KIB
    try:  # an older system: what is resident and not shared
        with open("/proc/%d/statm" % pid, "rb") as stream:
            fields = stream.read().split()
        return max(0, int(fields[1]) - int(fields[2])) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def memory(pids, allowed, gone=None):
    """The bytes the processes ``pids`` hold together, as a batch's control group would count what they map:
    what is resident and is no page of a file, a shared page once. First each process's own figures (``own``;
    a page that several of them map is then counted for each: never too little), which is all that is read
    while that sum is within ``allowed``. Beyond it, each process's proportional share (a shared page divided
    among those that map it), where the system gives it. A process whose share cannot be read counts with its
    own figures: that is nothing for one that has ended (a process nobody waited for yet, one that ends during
    this look), and never too little for one that made itself unreadable. 0 where ``gone`` says meanwhile that
    the look is left."""
    most = sum(own(pid) for pid in pids)
    if most <= allowed:
        return most
    shared = 0
    for pid in pids:
        if gone is not None and gone():
            return 0
        share = _fields("/proc/%d/smaps_rollup" % pid, (b"Pss_Anon", b"Pss_Shmem", b"Pss"))
        if b"Pss_Anon" in share or b"Pss_Shmem" in share:
            shared += (share.get(b"Pss_Anon", 0) + share.get(b"Pss_Shmem", 0)) * KIB
        elif b"Pss" in share:
            shared += share[b"Pss"] * KIB
        else:
            shared += own(pid)
    return shared


def looked(root, most, allowed, gone=None):
    """What the step has passed, or None: ("processes", allowed, seen) where its processes, each thread
    counted, are more than ``most``; ("memory", allowed, seen) in megabytes where they hold more than
    ``allowed`` bytes. 0 for a limit says that there is none. ``gone``: asked between two processes; where it
    says so the look is left and has found nothing."""
    found = processes(root, gone)
    if not found:
        return None
    if most and sum(found.values()) > most:
        return ("processes", most, sum(found.values()))
    if allowed:
        held = memory(found, allowed, gone)
        if held > allowed:
            return ("memory", allowed // (KIB * KIB), held // (KIB * KIB))
    return None


def holding(root):
    """How many processes of the step hold what this process's standard output or error is (a pipe the
    verifier reads): 0 where those are no pipes, and where nothing can be read. A process whose
    descriptors this process may not read (one that a sandbox program started in a place of its own, or
    that made itself unreadable) counts as one that holds them: it may, and nothing shows that it does not."""
    try:
        mine = {os.readlink("/proc/self/fd/%d" % number) for number in (1, 2)}
    except OSError:
        return 0
    mine = {name for name in mine if name.startswith("pipe:")}
    count = 0
    for pid in processes(root) or ():
        try:
            if any(os.readlink("/proc/%d/fd/%s" % (pid, name)) in mine for name in os.listdir("/proc/%d/fd" % pid)):
                count += 1
        except PermissionError:
            count += 1
        except OSError:
            continue  # it ended meanwhile
    return count if mine else 0


def held(pids):
    """The files of the memory file system (MEMORY_FILES) that the processes ``pids`` have open or mapped now,
    as the paths the system names (bytes). A file that was removed already is none."""
    found = set()
    for pid in pids:
        try:
            for name in os.listdir("/proc/%d/fd" % pid):
                try:
                    found.add(os.readlink(b"/proc/%d/fd/%s" % (pid, name.encode())))
                except OSError:
                    continue
            with open("/proc/%d/maps" % pid, "rb") as stream:
                for line in stream:
                    fields = line.rstrip(b"\n").split(None, 5)
                    if len(fields) == 6:
                        found.add(fields[5])
        except OSError:
            continue  # it ended meanwhile, or it may not be read
    return {path for path in found if path.startswith(MEMORY_FILES) and not path.endswith(b" (deleted)")}


def end(pids, stopped=None):
    """Stop every process of ``pids`` and then kill each: all are stopped first, so that none starts another
    while the others are ended. ``stopped`` is called between the two, when none of them runs."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            pass
    if stopped is not None:
        stopped()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def main(arguments):
    out, settings = int(arguments[0]), dict(part.split("=", 1) for part in arguments[1].split(",") if "=" in part)
    command = arguments[arguments.index("--") + 1:]
    given = dict(pair.split("=", 1) for pair in arguments[2:arguments.index("--")])  # variables of the command's alone
    os.set_inheritable(out, False)
    most, allowed = int(settings.get("tasks") or 0), int(settings.get("bytes") or 0)
    every, grace = float(settings.get("watch") or 2.0), float(settings.get("grace") or 0.0)
    watching, whole = bool(most or allowed), settings.get("whole") == "1"
    me, said = os.getpid(), {}
    try:
        import ctypes
        system = ctypes.CDLL(None)
        said["reaper"] = int(system.prctl(SUBREAPER, 1, 0, 0, 0) == 0)
    except Exception:  # no such call on this system: an orphan of the step is then init's, as it always was
        system, said["reaper"] = None, 0
    try:
        # Unreadable to other processes of the account from here on: its descriptors, its memory. The command
        # is the account's too, and what this process says of it must be this process's own words.
        system.prctl(DUMPABLE, 0, 0, 0, 0)
    except Exception:
        pass
    waited = {signal.SIGCHLD, signal.SIGTERM}
    signal.signal(signal.SIGCHLD, lambda *_: None)  # so that the system keeps it for the wait below
    timed = hasattr(signal, "sigtimedwait")
    state = {"told": False}
    if timed:
        signal.pthread_sigmask(signal.SIG_BLOCK, waited)
    else:
        signal.signal(signal.SIGTERM, lambda *_: state.update(told=True))

    def wait(seconds):
        """Until a child changes or the verifier asks for the end, ``seconds`` at most (None: as long as it takes)."""
        if not timed:
            time.sleep(min(STEP / 10, seconds if seconds is not None else STEP / 10))
            return
        got = signal.sigtimedwait(waited, max(0.0, seconds)) if seconds is not None else signal.sigwaitinfo(waited)
        if got is not None and got.si_signo == signal.SIGTERM:
            state["told"] = True

    failed_read, failed_write = os.pipe()  # closed when the command is started: what is read then says that it was not
    begun = time.monotonic()
    child = os.fork()
    if child == 0:
        try:
            if timed:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, waited)
            for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):  # what an interpreter ignores for itself: the command's are its own
                if hasattr(signal, name):
                    signal.signal(getattr(signal, name), signal.SIG_DFL)
            os.environ.update(given)
            os.execvp(command[0], command)
        except BaseException as error:
            try:
                os.write(failed_write, ("%d %s" % (getattr(error, "errno", 0) or 0, error)).encode("utf-8", "replace")[:2000])
            finally:
                os._exit(127)
    os.close(failed_write)
    failed = os.read(failed_read, 4096)
    os.close(failed_read)
    used = {"status": None, "wall": None, "cpu": 0.0, "rss": 0}

    def reap():
        """Take every process that has ended; False where this process has no child left at all."""
        now = time.monotonic()
        while True:
            try:
                pid, status, counted = os.wait4(-1, os.WNOHANG)
            except ChildProcessError:
                return False
            if pid == 0:
                return True
            used["cpu"] += counted.ru_utime + counted.ru_stime
            used["rss"] = max(used["rss"], counted.ru_maxrss)
            if pid == child:
                used["status"] = status
            if pid == child or whole:
                used["wall"] = now - begun  # of a whole run: the last of its processes that ended so far

    def ended():
        """Whether the command's own process has ended (it is not taken here: reap takes it and the moment)."""
        try:
            return os.waitid(os.P_PID, child, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except OSError:
            return True

    gone = ended if hasattr(os, "waitid") else None
    limit, last = None, begun
    while used["status"] is None and limit is None and not state["told"]:
        wait(max(0.0, last + every - time.monotonic()) if watching else None)
        reap()
        if watching and used["status"] is None and time.monotonic() - last >= every:
            # A look that is under way when the command ends is left (``gone``): the command's seconds end
            # with the command and not with the look.
            last, limit = time.monotonic(), looked(me, most, allowed, gone)
    left = 0
    if used["status"] is not None and not state["told"] and reap():
        # A child is left. Where a sandbox program started the command, that may be the program's own inner
        # process, which ends with the command and a moment after it: it is given that moment, so that a step
        # which left nothing is not looked at for it.
        wait(LINGER)
    if used["status"] is not None and not state["told"] and reap():
        # The command has ended and processes of the step are left. Looked at once more: a program that was
        # refused a further process may have ended for that, and its processes are still there. Then those
        # that hold the step's output have their short while, as a check's descendants have.
        limit = looked(me, most, allowed) if watching else None
        until = time.monotonic() + grace
        while whole and limit is None and not state["told"]:
            # A run whose figures are asked for: its seconds end when its last process has ended, so every
            # process of it is waited for, under the same looks. The verifier's time for the step bounds the
            # wait: it then asks for the end, and is told that the command itself had ended ("late").
            wait(max(0.0, last + every - time.monotonic()) if watching else None)
            if not reap():
                break
            if watching and time.monotonic() - last >= every:
                last, limit = time.monotonic(), looked(me, most, allowed)
        while not whole and limit is None and not state["told"] and time.monotonic() < until and holding(me):
            wait(min(STEP, max(0.0, until - time.monotonic())))
            if not reap():
                break
        left = holding(me) if limit is None and not whole else 0  # also of a step that is asked for its end meanwhile
    own = used["status"] is not None  # the command has ended by itself: nothing was ended here yet
    # The end of the step: nothing of it is left behind. Each process is stopped first, so that none starts
    # another while the others are ended, and then killed; again while any is there. What the stopped ones
    # hold in the memory file system is noted: they are ended here and remove nothing themselves.
    files = set()
    for _ in range(ROUNDS):
        if not reap():
            break  # no child is left, so no process of the step is: nothing is counted for a step that left nothing
        alive = processes(me)
        if alive is None and used["status"] is not None:
            break  # the processes cannot be listed: none can be found to end here (the verifier removes this process's group)
        end(alive or (() if used["status"] is not None else (child,)),
            (lambda: files.update(held(alive))) if alive and len(files) < HELD else None)
        wait(STEP)
        reap()
    status = used["status"]
    lines = ["reaper %d" % said["reaper"]]
    if failed:
        lines.append("error " + failed.decode("utf-8", "replace").replace("\n", " "))
    elif status is not None:
        lines.append("signal %d" % os.WTERMSIG(status) if os.WIFSIGNALED(status) else "exit %d" % os.WEXITSTATUS(status))
        lines += ["wall %.6f" % used["wall"], "cpu %.6f" % used["cpu"], "rss %d" % used["rss"]]
    if limit is not None:
        lines.append("limit %s %d %d" % limit)
    if left:
        lines.append("left %d" % left)
    if state["told"]:
        lines.append("told 1")
    if state["told"] and own:
        lines.append("late 1")
    lines += ["held " + path.hex() for path in sorted(files)[:HELD]]
    lines.append("done")
    try:
        os.write(out, ("\n".join(lines) + "\n").encode("utf-8"))
    except OSError:
        pass
    if status is None or failed:
        return 127 if failed else 143
    return 128 + os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)


if __name__ == "__main__":
    os._exit(main(sys.argv[1:]))
