# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sessions of a job's design call, and which of them a call that is taken again need not run.

A job's design step (design_leaf_tests) runs a designer for each leaf and reviewers for what the
designers wrote: sessions of a model, minutes each. The step keeps nothing unless it returns. One
that was interrupted (its worker was stopped or held, the compute node its trials need could not be
used) is taken again from nothing, in a directory of its own (execution._design_place). Before,
every session then ran again with exactly the inputs it had the first time: in one job 60 designer
and 30 reviewer sessions, after 268 minutes of the first attempt, while their answers and files lay
in the first attempt's directory.

Now each session of a job's design call has a key: one digest of everything it reads (Call.key),
written beside the session when it starts (KEY). A call that is taken again looks, for each of its
sessions, among the sessions of the job's earlier calls of the step that did not end (their
directory holds no ENDED): one with the same key that completed gives its answer and the files it
left in its leaf's directory, and no runner is started (Call.take). Its receipt says so
(``taken_over``), and it used nothing in this call. Everything else runs.

What is kept is sessions alone. Every trial runs again, so a file that was taken over is tried,
reviewed and run with the others as any file is: a session of the same inputs that answered the
same is all that is assumed, and that only of sessions that ended ``completed`` (a session that
was stopped at its limit, failed or answered what could not be read is run again, as is one
whose key cannot be told).

Nothing is taken from a call that ended, whichever way. One that wrote its record is what later
calls design from (designed-tests.json: they design only for what is still open, as before), and
the calls it took sessions from end with it, after the record is written: the step was taken again
and has its result, and a design the job makes later is no retake. One that stopped on an error
(the design's own refusal of what it was given, or any exception it leaves by that is not known
to be the machine's or the job's own doing: execution._interrupted) may have stopped on what one
of its sessions answered, so neither it nor the calls it could take sessions from are a source
again. What keeps a call a source, with the calls it could take from: a stop of the worker, the
loss of the compute node the job is bound to, an interrupt, and an error of the machine (no room
for the record, a file that cannot be read), also one raised after every session completed.
And nothing is taken across what makes a session another one: the key holds the job's side
(``context``: the original's commit and how often its environment was prepared, the plan, the
leaf test policy, the call's targets and the nanolize that runs) and the session's own (its role,
prompt, payload, schema, the files put into its workspace, the tree it is a copy of and the
runner). An earlier session is taken over once, and one that was given less than its role's full
time is no source: it may have answered less than a session with the whole time would.

A design outside a job (leaf_test_design.design_tests called by itself) opens no call: its
sessions get no key and run as they always did. A job's call that follows no interrupted one
writes its keys and reads none.
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import threading

from . import effort_runner, records
from .design_static import MAX_CONTENT_BYTES
from .repository import run_git

KEY = "session.json"  # beside a session's workspace and runner records: the key of what it read
ENDED = "ended.json"  # in a call's directory once the call returned: nothing is taken from it any more
DESIGNER = "test_designer"  # the role whose sessions leave files: in its leaf's directory, which its payload names
# The directories of a call that hold no session of its own: the copies of the original a session or a trial
# works in, the private repository and a session's own records (read by name, never walked).
NOT_SESSIONS = frozenset({"workspace", "tree", "tree.git", "runner"})
_OPEN, _LOCK = {}, threading.Lock()  # the design calls this process runs, by their directory
ASK = object()  # (Call.key) the content of the tree is read of the tree itself


class Call:
    """One design call of a job: the digest of what all its sessions read through the job
    (``context``), the sessions earlier calls completed that it may take over, by key, and how
    many sessions it took over (``taken``) and ran (``ran``). ``limits``: the time a session of each
    role has when nothing cuts it short ({role: seconds}); a session that starts with less says so
    beside its key (``limited``) and is no source for a later call."""

    def __init__(self, directory, context, earlier, limits=None):
        self.directory, self.limits = Path(directory), dict(limits or {})
        try:
            self.context = None if context is None else records.digest(context)
        except (TypeError, ValueError):
            self.context = None  # nothing names what the call's sessions read: none has a key, none is taken over
        self.sources = [Path(item) for item in earlier if _source(Path(item))] if self.context else []
        self.sessions = _completed(self.sources, self.context)
        self.offered = sum(len(found) for found in self.sessions.values())
        self.taken, self.ran = 0, 0
        self.lock = threading.Lock()

    def key(self, role, tree, prompt, payload, schema, files, config, content=ASK):
        """The key of a session: one digest of everything it reads. Its role, its prompt and its
        payload without ``session_seconds`` (the limit it is told, which follows the clock; the
        limit itself is no part of the key either: a session that completed under another limit
        answered the same request), the schema of its answer, the files put into its workspace
        (path and text), the content of the tree its workspace is a copy of (_tree; ``content``: that
        content as its caller read it when the tree stood still, where the tree has moved on since: a round's
        start in a design with waves), the runner as
        a call's record names it (effort_runner.session_settings: its command, model and limits
        on output) and the call's ``context``. None when it cannot be told: the session then runs
        and is no source for a later call."""
        try:
            content = (_tree(tree) if content is ASK else content) if self.context else None
            if content is None:
                return None
            return records.digest({
                "schema_version": 1, "context": self.context, "role": role, "prompt": prompt,
                "payload": {name: value for name, value in payload.items() if name != "session_seconds"},
                "schema": schema, "files": dict(files or {}), "tree": content,
                "runner": effort_runner.session_settings(config)})
        except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
            return None

    def take(self, key, directory, role, payload, config=None):
        """Write ``key`` beside the session that starts in ``directory`` and, where an earlier call
        completed a session of that key, take that one over (_taken): its receipt, as
        effort_runner.run_agent would return this session's. None when the session is to run:
        no key, no such earlier session, or one that could not be taken over. ``config``: the
        runner configuration the session would run under, for the time it is given (limits)."""
        directory, found = Path(directory), None
        if key is not None:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                effort_runner.save_record(directory / KEY, {
                    "schema_version": 1, "sha256": key, "context": self.context, "role": role,
                    **({"limited": True} if self._limited(role, config) else {})})
                with self.lock:  # an earlier session is taken over once: two sessions of one key are two requests
                    waiting = self.sessions.get(key)
                    source = waiting.pop(0) if waiting else None
                found = _taken(source, directory, role, payload, key) if source is not None else None
            except OSError:
                found = None  # the session's own set-up says what is wrong with its directory
        with self.lock:
            self.taken, self.ran = self.taken + (found is not None), self.ran + (found is None)
        return found

    def _limited(self, role, config):
        """Whether a session of ``role`` under ``config`` starts with less than its role's full time
        (the design's window is closing: leaf_test_design._bounded). The key holds no time, so such
        a session and one with the whole time are one request; what the short one answers, a later
        call must not take for what the long one would have."""
        try:
            return float(config["run_timeout"]) < float(self.limits[role])
        except (KeyError, TypeError, ValueError):
            return False

    def counts(self):
        """How many sessions this call took over and how many it ran, when it had an earlier call
        to take any from; None for a call that had none (it says nothing, as before)."""
        with self.lock:
            return {"taken_over": self.taken, "ran": self.ran} if self.sources else None


def opened(directory, context, earlier, limits=None):
    """Begin the design call that works in ``directory`` (not made yet): every session started
    below it gets a key (``context``: what all of them read through the job, any JSON value) and
    may take over a completed session of the same key from one of ``earlier``, the directories of
    the job's earlier calls of the step, of which only those that did not end count (_source).
    ``limits``: each role's full time (Call). Returns the call; ended(directory) closes it, and
    whoever opened it calls left(directory) however the call ends."""
    call = Call(directory, context, earlier, limits)
    with _LOCK:
        _OPEN[_name(directory)] = call
    return call


def of(directory):
    """The open design call that the session directory ``directory`` belongs to (the nearest
    directory above it that one was opened for), or None: a design outside a job."""
    with _LOCK:
        if not _OPEN:
            return None
        current = Path(_name(directory))
        for place in (current, *current.parents):
            call = _OPEN.get(str(place))
            if call is not None:
                return call
    return None


def ended(directory, *, stopped=False):
    """The design call in ``directory`` ended: nothing is taken from it any more (ENDED). Nor
    from the calls it could take sessions from, where it took one (the step they began has its
    result now: a design the job makes later is another design, which asks its designers), or with
    ``stopped`` (it stopped on an error an answer may have caused, with no record: one of the
    answers it took may have caused it). Whoever ends a call that has a record calls this once the record is
    written. Returns its counts (Call.counts); None for a directory no call is open for. A call
    that is interrupted, or that an error of the machine stopped, never gets here, and stays a
    source."""
    with _LOCK:
        call = _OPEN.pop(_name(directory), None)
    if call is None:
        return None
    for place in (call.directory, *(call.sources if stopped or call.taken else ())):
        try:
            effort_runner.save_record(place / ENDED, {"schema_version": 1, "stopped": bool(stopped)})
        except OSError:
            pass  # a directory that was never made holds no session
    return call.counts()


def left(directory):
    """The process is done with the design call in ``directory``, however it ended: it is no longer
    open. Nothing is written: a call that was interrupted stays a source for the one that takes
    the step again, in whichever process."""
    with _LOCK:
        _OPEN.pop(_name(directory), None)


def _name(directory):
    return os.path.abspath(str(directory))


def _source(directory):
    """Whether the earlier call in ``directory`` may give sessions: it is there and did not end."""
    return directory.is_dir() and not (directory / ENDED).exists()


def _completed(sources, context):
    """{key: [session directory, ...]} of the sessions under ``sources`` (call directories) that a
    call of ``context`` may take over: they have a key of that context, had their role's full time
    and ran to a receipt that says completed with an answer. A session that was itself taken over
    is none: the one it was taken from is, where its call is a source too."""
    found = {}
    for source in sources:
        for current, names, files in os.walk(source):
            # Nor a later call's directory inside the first one's (execution._design_place): a source of its own.
            names[:] = sorted(name for name in names if name not in NOT_SESSIONS
                              and not (Path(current) == source and name.startswith("call-")))
            if KEY not in files:
                continue
            session = Path(current)
            try:
                key, receipt = _read(session / KEY), _read(session / "runner" / "run.json")
            except (OSError, ValueError):
                continue
            if (isinstance(key, dict) and key.get("context") == context and isinstance(key.get("sha256"), str)
                    and not key.get("limited") and _answered(receipt)):
                found.setdefault(key["sha256"], []).append(session)
    return found


def _answered(receipt):
    return (isinstance(receipt, dict) and receipt.get("status") == "completed"
            and isinstance(receipt.get("result"), dict) and "taken_over" not in receipt)


def _read(path):
    return effort_runner._read_json(path)


def _tree(tree):
    """What identifies the content of the private repository's tree ``tree`` that a session's
    workspace is a copy of: the tree object of its commit, which names every tracked byte and, unlike
    the commit, no time. None while a tracked file differs from the commit (a run in the tree
    changed one) or Git cannot say: such a session has no key. Files Git does not track there
    (caches of earlier runs, the binaries lent from the original's build) are not named."""
    found = run_git(Path(tree), "rev-parse", "--verify", "--quiet", "HEAD^{tree}", timeout=120)
    if found.returncode:
        return None
    changed = run_git(Path(tree), "status", "--porcelain", "--untracked-files=no", timeout=120)
    if changed.returncode or changed.stdout.strip():
        return None
    return found.stdout.decode("ascii").strip() or None


def _taken(source, directory, role, payload, key):
    """Take the completed session at ``source`` over as the session of ``directory``: its receipt in
    ``runner/run.json`` and, for a designer, the files it left directly in its leaf's directory
    (``payload["directory"]``: what leaf_test_design._written reads of a session) in a workspace
    that holds nothing else. Returns the receipt: the earlier one's status, answer and records,
    with ``taken_over`` naming where it came from and what it used there, and with no time and no
    usage of its own (it used nothing in this call). No runner/request.json is written: none was
    sent. None, and nothing left behind, when it cannot be taken over (the session then runs)."""
    workspace, runner = directory / "workspace", directory / "runner"
    try:
        receipt = _read(source / "runner" / "run.json")
        if not _answered(receipt):
            return None
        own = payload.get("directory") if role == DESIGNER else None
        if own is not None:
            workspace.mkdir()
            _copy_own(source / "workspace", workspace, own)
        runner.mkdir(mode=0o700)
        usage = receipt.get("usage") if isinstance(receipt.get("usage"), dict) else {}
        taken = {**receipt, "duration_seconds": 0.0,
                 "usage": {**{name: (0 if type(value) in (int, float) else value) for name, value in usage.items()},
                           "status": "complete", "source": None, "observed_turns": 0, "reason": "taken_over"},
                 "taken_over": {"from": str(source), "sha256": key, "invocation_id": receipt.get("invocation_id"),
                                "duration_seconds": receipt.get("duration_seconds"), "usage": receipt.get("usage")}}
        effort_runner.save_record(runner / "run.json", taken)
        return taken
    except (OSError, ValueError, TypeError):
        shutil.rmtree(workspace, ignore_errors=True)
        shutil.rmtree(runner, ignore_errors=True)
        return None


def _copy_own(earlier, workspace, own):
    """Copy the files an earlier session left directly in ``own`` (a leaf's directory, relative)
    of its workspace ``earlier`` to the same place in ``workspace``: regular files of at most
    design_static.MAX_CONTENT_BYTES, by their bytes. A link, a larger file and anything in a
    directory below are not copied: nothing of a session reads them. ValueError where ``own`` is no
    plain relative path or leads through a link in the earlier workspace: what the design read
    there cannot be said from a copy."""
    parts = PurePosixPath(own).parts
    if not parts or PurePosixPath(own).is_absolute() or ".." in parts:
        raise ValueError("Not a directory inside a session's workspace")
    current = Path(earlier)
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("The leaf's directory is reached through a link")
    if not current.is_dir():
        return  # the session wrote no file: its answer holds what it has
    target = Path(workspace).joinpath(*parts)
    target.mkdir(parents=True)
    with os.scandir(current) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_size <= MAX_CONTENT_BYTES:
                shutil.copyfile(entry.path, target / entry.name, follow_symlinks=False)
