# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On a compute node: run one batch of checks for a job and write its results (see check_executor).

    python -m nanolize.check_worker <batch directory>

The batch directory holds ``request.json``: the function to call (one of FUNCTIONS: a batch of
checks, a knockout matrix, a performance measurement), its arguments, the environment the job's
worker had (checks inherit it, as they do when run there) and how many checks may run at once; the
function ``probe`` calls nothing and only reports the node.
The result is ``result.json``: the function's value and what this node is (machine, system,
Python), which the job records with its baseline.

    python -m nanolize.check_worker --serve <batch directory> <idle seconds> <life seconds>

keeps the allocation for the job's next batches (``serve``): after the first request it takes
those the job puts into ``next/<n>/`` one after another, each in a process of its own, and ends
once none came for ``idle`` seconds or its time is nearly over. It says so first (``closed``)
and then takes what arrived meanwhile, so a request is either answered or left for an
allocation of its own. A request that needs longer than the allocation has left is answered
``refused``, and one whose process ends without a result is answered ``failed``. An allocation
whose first request is not there to be read serves nothing: the job gave that batch up (its wait
ended, or its submission got no answer and the batch was sent again under another name) and never
hands such an allocation a batch, so it says that it closed and ends at once instead of idling.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# What a batch may call, and the module that has it; "probe" calls nothing.
FUNCTIONS = {"_run_checks": "verification", "run_each": "verification", "knockouts": "leaf_test_validity",
             # Every arm of a performance measurement in one request: the original twice and what is judged,
             # run in turns on this node (performance.measure).
             "measure": "performance",
             # The sampled checks of a trial before a job is submitted, each once and measured (check_trial.run).
             "trial_items": "check_trial",
             # And the builds of a trial in a tree that holds what a candidate holds (leaf_test_design.edition_rounds).
             "edition_rounds": "leaf_test_design"}
# What a scheduler sets for the allocation it started: this node's own, never the login machine's.
DEVICES = ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "NVIDIA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
           "ZE_AFFINITY_MASK")


def _assigned(name):
    return name.startswith("SLURM") or name in DEVICES


def environment(requested, here):
    """The checks' environment on this node: the one the job's worker has, as when they run there
    (its PYTHONPATH too: nothing of this worker is added), except what the scheduler assigned to
    this allocation. Those variables are this node's; the login machine's say nothing here."""
    return {**{name: value for name, value in requested.items() if not _assigned(name)},
            **{name: value for name, value in here.items() if _assigned(name)}}


def main(argv=None):
    batch = Path((argv or sys.argv[1:])[0])
    request = json.loads((batch / "request.json").read_text())
    function = request.get("function")
    if function != "probe" and function not in FUNCTIONS:
        raise SystemExit("Unknown batch function")
    wanted = environment(request.get("environment", {}), dict(os.environ))
    os.environ.clear()
    os.environ.update(wanted)
    from . import check_executor, verification
    check_executor.on_node(request["workers"] if type(request.get("workers")) is int else None)
    node = {"machine": platform.machine(), "system": platform.system(), "release": platform.release(),
            "python": platform.python_version(), "cpu": check_executor.cpu_model(), "gpu": check_executor.gpu_models()}
    value = None
    if function != "probe" and isinstance(request.get("node"), dict) and not check_executor.same_kind(request["node"], node):
        # Another kind of node than the one the job's checks run on (its probe's, until the job
        # moved): nothing is run here, so nothing is observed here. The job sends the batch again,
        # without this node, or, before its first baseline, settles on this kind (check_executor).
        return _answer(batch, {"value": None, "node": node, "other_node": True, "host": os.environ.get("SLURMD_NODENAME")})
    if function != "probe":
        arguments = dict(request["arguments"])
        arguments["root"] = Path(arguments["root"])
        for name in ("blocked", "parallel"):
            if arguments.get(name) is not None:
                arguments[name] = set(arguments[name])
        if arguments.get("repeat_light") is not None:
            arguments["repeat_light"] = tuple(arguments["repeat_light"])
        import importlib
        value = getattr(importlib.import_module("nanolize." + FUNCTIONS[function]), function)(**arguments)
    temporary = batch / "result.json.tmp"
    temporary.write_text(json.dumps({"value": value, "node": node}))
    os.replace(temporary, batch / "result.json")

SERVE_POLL = 0.5     # seconds between two looks for the next request
CLOSE_GRACE = 3.0    # seconds an allocation that said it closed still takes what was on its way
LIFE_MARGIN = 60.0   # seconds of its time an allocation does not promise to a request


class CannotAnswer(Exception):
    """An answer could not be written where the job reads it (a full disk, a quota): this
    allocation can serve nothing more."""


def _answer(directory, value):
    """Write a request's answer whole. A request folder that is gone was answered and collected
    already (the job removes it as soon as it has read the answer): nothing is left to say. A
    folder that is there and cannot be written to ends the allocation (CannotAnswer): the job
    then sees it end without an answer and stops for its owner, instead of waiting."""
    try:
        temporary = directory / "result.json.tmp"
        temporary.write_text(json.dumps(value))
        os.replace(temporary, directory / "result.json")
    except OSError as error:
        if directory.is_dir() and not (directory / "result.json").is_file():
            raise CannotAnswer(type(error).__name__) from error


def _serve_one(directory, left, log=None):
    """Run the request in ``directory`` in a process of its own (its environment is the request's)
    and make sure it has an answer: ``refused`` when it needs longer than ``left`` seconds, and
    ``failed`` when its process ended without one. Returns whether there was a request to read."""
    try:
        request = json.loads((directory / "request.json").read_text())
        needs = request.get("needs_seconds")
    except (OSError, ValueError):
        _answer(directory, {"failed": "the request could not be read on the node"})
        return False
    if log is not None:  # what this allocation was asked to run, in order (no argument, no environment)
        try:
            with log.open("a") as stream:
                stream.write(str(request.get("function")) + ("" if not (type(needs) in (int, float) and needs > left)
                                                             else " refused") + "\n")
        except OSError:
            pass  # a line of a log: nothing depends on it
    if type(needs) in (int, float) and needs > left:
        _answer(directory, {"refused": "time"})
        return True
    launch = ("import sys; sys.path.insert(0, " + repr(str(Path(__file__).resolve().parent.parent))
              + "); from nanolize.check_worker import main; main(sys.argv[1:])")
    done = subprocess.run([sys.executable, "-B", "-c", launch, str(directory)], check=False)
    # No answer, and the request still there: the job has not collected one (it removes the request
    # with the answer, the answer last), so the process ended without one, whatever its status.
    if not (directory / "result.json").is_file() and (directory / "request.json").is_file():
        _answer(directory, {"failed": "the batch's process on the node ended without a result (exit "
                                      + str(done.returncode) + ")"})
    return True


def serve(argv=None):
    """Serve the batch directory's first request, then the job's next ones, until idle or out of time."""
    arguments = argv or sys.argv[1:]
    batch, idle, life = Path(arguments[0]), float(arguments[1]), float(arguments[2])
    started, queue = time.monotonic(), batch / "next"

    def left():
        return life - (time.monotonic() - started) - LIFE_MARGIN

    served = set()  # a request is taken once, whatever became of its answer

    def pending():
        found = []
        try:
            for entry in queue.iterdir():
                number = entry.name.split("-")[0]
                if (number.isdigit() and not entry.name.endswith((".tmp", ".done")) and entry.name not in served
                        and (entry / "request.json").is_file() and not (entry / "result.json").exists()):
                    found.append((int(number), entry))
        except OSError:
            pass
        return [entry for _, entry in sorted(found, key=lambda item: (item[0], item[1].name))]

    def take(entry):
        served.add(entry.name)
        _serve_one(entry, left(), log)

    queue.mkdir(exist_ok=True)
    log = batch / "served.log"
    try:
        # The batch this allocation was asked for: the scheduler's limit is its own.
        if not _serve_one(batch, float("inf"), log):
            # Its request is gone: the job no longer waits for this batch, and hands an allocation it
            # gave up no other. Nothing is on its way: it closes now.
            try:
                (batch / "closed").write_text("closed\n")
            except OSError:
                pass  # its folder is gone too: there is nobody to tell
            return
        last = time.monotonic()
        while True:
            waiting = pending()
            if waiting:
                take(waiting[0])
                last = time.monotonic()
                continue
            if time.monotonic() - last >= idle or left() <= 0:
                break
            time.sleep(SERVE_POLL)
        (batch / "closed").write_text("closed\n")  # said first: what is on its way now is still taken below
        time.sleep(CLOSE_GRACE)
        for entry in pending():
            take(entry)
    except CannotAnswer:
        raise SystemExit(75)  # it ends without a word that it closed: the job does not hand it another batch


if __name__ == "__main__":
    serve(sys.argv[2:]) if sys.argv[1:2] == ["--serve"] else main()
