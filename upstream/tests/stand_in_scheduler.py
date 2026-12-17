# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A scheduler's four commands as programs, with this machine as its one compute node.

A test that puts a callable in the scheduler's place (test_check_executor.Scheduler) starts no
program, so it says nothing of what a job's worker really does with a scheduler: how its commands
are found on PATH, what they are handed, what a batch finds in its environment, how an allocation
that stays is asked about and ended. ``install`` writes ``sbatch``, ``squeue``, ``scancel`` and
``sinfo`` into a directory. With that directory first on PATH, nanolize.check_executor runs as it
does on a cluster, down to the processes it starts, and no command of a real scheduler is reached.

What the programs do, which is what check_executor asks of a scheduler and no more:

- ``sinfo`` names one partition that is up and lets a job run four hours.
- ``sbatch`` takes the options check_executor writes, gives the batch the next job id, starts its
  script at once as a process group of its own and prints the id. The script gets the working
  directory and the output file it asked for, and an environment that holds PATH and what a
  scheduler sets for an allocation (``SLURM_*``), nothing else of the submitter's
  (``--export=NIL``). A batch that runs past the time it asked for is ended (TIMEOUT).
- ``squeue`` says PENDING, RUNNING or the state a batch ended in (COMPLETED, FAILED, CANCELLED,
  TIMEOUT) for a job id or a job name; a job id it never gave is an error that says
  ``Invalid job id specified``, as a scheduler's is. Asked by a name it shows what it still has
  to run, and with ``--states=all`` what has ended too; with ``--format=%i`` it names each job's
  id in the place of its state (how a batch whose submission got no answer is found).
- ``scancel`` ends a batch, by id or by name, with everything it started.

Their state is kept beside them (``<directory>/state``), so two installations never share a job,
and a test that removes its directory removes everything. ``stop`` ends what still runs: an
allocation that stays for a job's next batch (check_worker serve) lives for minutes otherwise.

As a command: ``python stand_in_scheduler.py install <directory>`` writes the programs and prints
the directory, for a run by hand with ``PATH=<directory>:$PATH``.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

COMMANDS = ("sbatch", "squeue", "scancel", "sinfo")
PARTITION, LIMIT = "batch", "4:00:00"
ENDED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT")
STOP_SECONDS = 20


def install(directory):
    """Write the four programs into ``directory`` (made when missing); returns it. Each is a shell
    script that starts this file with the interpreter that installed it, so the programs need
    nothing of the PATH or the environment they are started in."""
    directory = Path(directory).resolve()
    (directory / "state").mkdir(parents=True, exist_ok=True)
    for name in COMMANDS:
        program = directory / name
        program.write_text("#!/bin/sh\nexec " + " ".join(_quoted(part) for part in (
            sys.executable, "-S", "-B", "-E", str(Path(__file__).resolve()), name, str(directory / "state")))
            + ' "$@"\n')
        program.chmod(0o755)
    return directory


def _quoted(text):
    return "'" + text.replace("'", "'\\''") + "'"


def jobs(directory):
    """The batches the installation in ``directory`` was handed, oldest first: each as sbatch
    recorded it (``id``, ``name``, ``script``: the scheduler's copy of the script it was handed,
    ``submitted``: where that was, ``options``: every ``--name=value`` it was given) with its
    ``state`` now."""
    state = Path(directory) / "state"
    return [{**_record(folder), "state": _state(folder)} for folder in _folders(state)]


def stop(directory):
    """End every batch of the installation in ``directory`` that has not ended, and wait until
    nothing of them runs (STOP_SECONDS at most)."""
    state = Path(directory) / "state"
    folders = _folders(state)
    for folder in folders:
        _cancel(folder)
    deadline = time.monotonic() + STOP_SECONDS
    while time.monotonic() < deadline and any((folder / "pid").exists() and not (folder / "left").exists()
                                              for folder in folders):
        time.sleep(0.05)


def _folders(state):
    try:
        found = [entry for entry in Path(state).iterdir() if entry.name.isdigit() and (entry / "job.json").is_file()]
    except OSError:
        return []
    return sorted(found, key=lambda entry: int(entry.name))


def _record(folder):
    return json.loads((folder / "job.json").read_text())


@contextlib.contextmanager
def _locked(path):
    """One process at a time: the counter of job ids, and the start and the end of one batch (a
    cancel that comes while a batch starts finds either nothing started or a process to end)."""
    with open(path, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _write(path, text):
    """``text`` as the whole of ``path``, or nothing: a reader never finds half of it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def _state(folder):
    try:
        return (folder / "ended").read_text().strip()
    except OSError:
        return "RUNNING" if (folder / "pid").exists() else "PENDING"


def _end(folder, word):
    """Say how the batch in ``folder`` ended, unless that is said already (a cancel's word stays)."""
    try:
        with os.fdopen(os.open(folder / "ended", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            stream.write(word + "\n")
    except FileExistsError:
        pass


def _cancel(folder):
    with _locked(folder / "lock"):
        if (folder / "ended").exists():
            return
        _end(folder, "CANCELLED")
        try:
            group = json.loads((folder / "pid").read_text())["batch"]
        except (OSError, ValueError, KeyError):
            return  # nothing of it started, and nothing will (_run looks before it starts)
        # The batch's first process is still there, or is still waited for: _run says how a batch
        # ended before it lets go of that process, so this id is no other group's.
        with contextlib.suppress(OSError):
            os.killpg(group, signal.SIGKILL)


def _options(arguments):
    """``arguments`` as (the ``--name=value`` options, the words that are no option)."""
    options, words = {}, []
    for argument in arguments:
        if argument.startswith("--"):
            name, _, value = argument[2:].partition("=")
            options[name] = value
        else:
            words.append(argument)
    return options, words


def _seconds(limit):
    """A time limit as sbatch takes it (``minutes``, ``minutes:seconds``, ``hours:minutes:seconds``)
    in seconds; None for anything else, which bounds nothing here."""
    parts = limit.split(":")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        return None
    numbers = [int(part) for part in parts]
    if len(numbers) == 1:
        return 60 * numbers[0]
    return sum(number * 60 ** power for power, number in enumerate(reversed(numbers)))


def _sbatch(state, arguments):
    options, words = _options(arguments)
    if len(words) != 1 or not Path(words[0]).is_file():
        raise SystemExit("sbatch: error: Unable to open file " + " ".join(words))
    with _locked(state / "lock"):
        counter = state / "next"
        number = int(counter.read_text()) if counter.is_file() else 1
        counter.write_text(str(number + 1))
    folder = state / str(number)
    folder.mkdir()
    # The script as it is now: a scheduler keeps its own copy, and runs that.
    _write(folder / "script", Path(words[0]).read_text())
    _write(folder / "job.json", json.dumps({"id": str(number), "name": options.get("job-name", Path(words[0]).name),
                                            "script": str(folder / "script"), "submitted": str(Path(words[0]).resolve()),
                                            "options": options}))
    # A process of its own that outlives this command and holds none of its pipes: the caller reads
    # the id and goes on, as after a scheduler's sbatch.
    subprocess.Popen([sys.executable, "-S", "-B", "-E", str(Path(__file__).resolve()), "run", str(state), str(number)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    print(number)


def _run(state, arguments):
    """The batch ``arguments[0]``, from its start to its end: what a node's daemon does for a job."""
    folder = state / arguments[0]
    record = _record(folder)
    options = record["options"]
    cpus = options.get("cpus-per-task") or "1"
    environment = {"PATH": os.environ.get("PATH", os.defpath), "SLURM_JOB_ID": record["id"],
                   "SLURM_JOB_NAME": record["name"], "SLURM_CPUS_PER_TASK": cpus, "SLURM_CPUS_ON_NODE": cpus,
                   "SLURM_JOB_PARTITION": options.get("partition") or PARTITION,
                   "SLURM_JOB_NODELIST": socket.gethostname(), "SLURMD_NODENAME": socket.gethostname()}
    try:
        with _locked(folder / "lock"):
            if (folder / "ended").exists():
                return  # cancelled before it started
            with open(options.get("output") or os.devnull, "ab") as log:
                batch = subprocess.Popen(["/bin/sh", record["script"]], cwd=options.get("chdir") or None,
                                         env=environment, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            _write(folder / "pid", json.dumps({"batch": batch.pid}))
        seconds = _seconds(options.get("time", ""))
        limit = time.monotonic() + seconds if seconds else None
        # Its end is seen without being collected: until this says how the batch ended, its first
        # process keeps its id, so a cancel that comes now ends this batch and nothing else.
        while os.waitid(os.P_PID, batch.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
            if limit is not None and time.monotonic() > limit:
                break
            time.sleep(0.05)
        with _locked(folder / "lock"):
            found = os.waitid(os.P_PID, batch.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
            if found is None:  # past the minutes it asked for
                _end(folder, "TIMEOUT")
                os.killpg(batch.pid, signal.SIGKILL)
            else:
                _end(folder, "COMPLETED" if found.si_code == os.CLD_EXITED and found.si_status == 0 else "FAILED")
            batch.wait()
    except OSError:
        _end(folder, "FAILED")  # a script, a directory or a log that could not be used
    finally:
        _write(folder / "left", "")


def _squeue(state, arguments):
    options, _ = _options(arguments)
    if options.get("jobs"):
        folders = [state / number for number in options["jobs"].split(",")]
        if not all((folder / "job.json").is_file() for folder in folders):
            raise SystemExit("slurm_load_jobs error: Invalid job id specified")
    else:
        folders = [folder for folder in _folders(state)
                   if "name" not in options or _record(folder)["name"] in options["name"].split(",")]
        # Asked without a job id, a scheduler shows what it still has to run, unless it is asked for every state.
        if options.get("states") != "all":
            folders = [folder for folder in folders if _state(folder) not in ENDED]
    for folder in folders:
        print(folder.name if options.get("format") == "%i" else _state(folder))


def _scancel(state, arguments):
    options, words = _options(arguments)
    for folder in _folders(state):
        if folder.name in words or ("name" in options and _record(folder)["name"] == options["name"]):
            _cancel(folder)


def _sinfo(state, arguments):
    options, _ = _options(arguments)
    print((options.get("partition") or PARTITION + "*") + " up " + LIMIT)


def main(arguments=None):
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments[:1] == ["install"] and len(arguments) == 2:
        print(install(arguments[1]))
        return
    programs = {"sbatch": _sbatch, "squeue": _squeue, "scancel": _scancel, "sinfo": _sinfo, "run": _run}
    if len(arguments) < 2 or arguments[0] not in programs:
        raise SystemExit("usage: stand_in_scheduler.py install <directory>")
    programs[arguments[0]](Path(arguments[1]), arguments[2:])


if __name__ == "__main__":
    main()
