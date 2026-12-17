# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job tools: every stage of an execution job as one step that can be called on its own.

A tool does one stage's work on a job directory exactly as the job does it, from the job's
sealed state (checkpoint, rewrite progress and records), and leaves one operation in the
job's journal, ``operations.jsonl``. Strategies (see nanolize.strategies) only choose the next
tool; the job runner, the CLI (``nanolize job-*``) and MCP (``job_operation``) call the same tools.
A tool's ``requires`` states what its stage needs (the job's integrity, not an order of
convenience), so any caller, including the controller agent, can call any tool: one whose
state is not met, or that refuses its parameters in this state (``Refused``), returns
"blocked" with the reason and changes nothing. A tool keeps what it observed with
``ctx.save`` (see job_tools.ledger); the call's journal line names those artifacts.

A name is one tool, which every job has, whatever its strategy: the fixed strategy calls the same
tools as the controller, in plugin's order, with the options only it takes (charge="after",
adopt=true), and a fixed job's tools keep plugin's records (``pipeline``) in its shared
workspace layout (``layout``). One exception to "every job": a tool may say which jobs have it
(``Tool.available``, read through ``offered``). It belongs to something an owner turns on for a job
(compare_performance, to performance acceptance), and a job without that switch must read nothing
about it: its controller's agent is neither shown the tool nor may it call it (strategies.controller).
The registry, the catalog and a call by hand still know the tool; called on such a job it answers
that the job has that part off and changes nothing.

The journal is append-only. A session line starts each worker launch (and each fork); the
operations after the last session line are the work done since the job's state was last
recovered, which is what the fixed strategy reads to choose the next step.

An operation is one "op" line, written when its call ends. In a controller job a tool that is
about to run first leaves a "start" line (a query, which only reads, does not), so an operation
in progress, or one whose worker died, can be found: until its op line exists, the job's state
shows the start line as that operation, "running" or "interrupted" (see _unfinished). The
operation's id is ``op-<seq>`` of its first line, and its op line carries it. A start line keeps
the call under one key, "op", and has none of an op line's fields beside it, so whoever selects
journal lines by kind, tool or status sees every operation once, as before. Fixed jobs write no
start lines. A tool that seals a state head naming an artifact it saved names it first in a
"saved" line (Context.name), which keeps the operation's id and the references under "op" too:
until the op line names them, the operation of its start line has them (a contract the head
names stays on record when the worker dies before its op line).

A delivered job runs only queries and cancel_operation (see _blocked).

A caller may name its call with a ``request_id``, which becomes the operation's id: the same
request made again returns what the journal recorded and runs nothing (see recorded).

An owner's write that saves ledger artifacts outside any tool (job-authorize) is an "owner"
line with an op line's fields. The job's history lists it, so the ledger indexes its artifacts
and history shows it, but it is no step of the job: it never counts as the last one (see
_sequencing), and readers of "op" lines do not see it.

One operation changes a job at a time; a controller job may run it in the background, where
queries and cancel_operation still answer (see invoke and job_tools.background).
"""
from __future__ import annotations

import contextvars
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Callable

JOURNAL = "operations.jsonl"
OWNER = "owner"  # the line kind of an owner's write that saves ledger artifacts (job-authorize); never a tool's
MAX_MESSAGE = 300
# A caller's name for its call: 1 to 100 letters, digits, - or _. Not "op-...": those ids are the
# journal's own (see operation_id). The prefix is ruled out letter by letter, not with a lookahead,
# so that the same expression is the ``pattern`` of an answer schema (REQUEST_ID_SCHEMA): a service
# that holds a model to a schema takes plain regular expressions only.
REQUEST_ID = re.compile(r"(?:[A-Za-np-z0-9_-][A-Za-z0-9_-]{0,99}|o(?:[A-Za-oq-z0-9_-][A-Za-z0-9_-]{0,98})?"
                        r"|op(?:[A-Za-z0-9_][A-Za-z0-9_-]{0,97})?)")
# A call's request id in a structured answer (strategies.controller.answer_schema): null for none,
# else exactly what REQUEST_ID takes, so an answer that passes its schema names no id a call refuses
# (effort_runner._validate reads a pattern anchored at both ends against the whole value).
REQUEST_ID_SCHEMA = {"type": ["string", "null"], "maxLength": 100, "pattern": "^" + REQUEST_ID.pattern + "$"}
INTERRUPTED = "The worker stopped before this operation ended; nothing is known of what it did"
RESTORING = frozenset({"restore", "restore_best"})  # the phases of a restore the fixed pipeline's decision scheduled
# True while the owner calls tools by hand (job_debug._manual): no worker runs the job then, so a tool
# that would stop its worker to wait for the owner seals the wait and returns instead.
BY_HAND = contextvars.ContextVar("nanolize_by_hand", default=False)


@dataclass(frozen=True)
class Tool:
    name: str
    stage: str  # the run page stage (run_dashboard.STAGES) this tool belongs to
    summary: str
    fn: Callable
    params: dict  # JSON schema of the keyword parameters
    requires: Callable | None  # state -> why the tool cannot run now, or None
    effects: tuple
    neutral: bool = False  # leaves the candidate's state alone (job sequencing skips it)
    available: Callable | None = None  # config -> whether a job has this tool; None: every job has it (see offered)
    # (state, params) -> whether this call runs although ``requires`` blocks the tool on this state: one narrow
    # form of the tool that needs less than the tool as a whole. The tools table keeps the tool's own reason.
    waived: Callable | None = None


TOOLS: dict[str, Tool] = {}  # every tool by name, in registration (stage) order


class Refused(Exception):
    """Raised by a tool, before it changes anything, for parameters this state refuses; the call
    is journaled and returned as "blocked" with the message as its reason."""


def tool(name, stage, summary, *, params=None, required=(), requires=None, effects=(), neutral=False, available=None,
         waived=None):
    """Register a job tool; a name is registered once."""
    def register(fn):
        if name in TOOLS:
            raise ValueError("Job tool " + name + " is already registered")
        schema = {"type": "object", "properties": params or {}, "additionalProperties": False}
        if required:
            schema["required"] = list(required)
        TOOLS[name] = Tool(name, stage, summary, fn, schema, requires,
                           tuple(effects.split() if isinstance(effects, str) else effects), neutral, available,
                           waived)
        return fn
    return register


def offered(spec, config):
    """Whether a job with ``config`` has the tool ``spec`` (Tool.available): what its controller's
    agent is shown and may call. Without a configuration (a schema or a view made for no job) only
    the tools every job has."""
    return spec.available is None or bool(spec.available(config or {}))


def strategy_of(config):
    """The job's strategy (a job saved without a strategy is a fixed job)."""
    return config.get("strategy", {}).get("name", "fixed")


def parallel_mode(config):
    """The job's parallel mode while its owner switched it on: strategy.parallel, complete as
    strategies.controller.normalize_policy keeps it ({"enabled": true, "max_agents", "speculation",
    "widen"}); None for a job whose owner left it off, a fixed job and one saved without it."""
    mode = config.get("strategy", {}).get("parallel")
    return mode if mode and mode.get("enabled") is True else None


# What a group of authors may do in a controller job whose owner left the parallel mode off: write the
# scopes of one layer of a first implementation at once, max_agents at a time, and nothing else of that mode.
LAYERS = {"enabled": False, "max_agents": 4, "speculation": 0, "widen": False}


def layering(config):
    """The settings a controller job writes a first implementation of several scopes with, layer by
    layer (strategies.advice._layer): its parallel mode while the owner switched it on, else LAYERS.
    Without that mode no controller round comes before the first full comparison
    (strategies.controller.admission), so the mainline is what cuts the selection into scopes; with
    it the agent is asked before each author call of the first implementation, and the layers write
    what its calls leave or what it does not answer for (strategies.advice.planned). So the layers
    are every controller job's, and only the layers: the wider concurrency defaults, repairs
    in groups and speculation stay the parallel mode's. None for a fixed job, whose one implement
    call writes its scopes in sessions one after another."""
    if strategy_of(config) != "controller":
        return None
    return parallel_mode(config) or dict(LAYERS)


def pipeline(config):
    """Whether the job runs plugin's fixed pipeline (the fixed strategy, which adopts the repair
    policy's advice). Its tools then keep exactly the records, events and progress plugin's
    pipeline keeps: the run page, the deliverables and the author's inputs are a fixed job's
    invariants (tests/test_fixed_parity.py), and a controller job keeps its own."""
    return strategy_of(config) == "fixed"


def layout(config):
    """The job's workspace layout (plan.md 4.13): "shared", one worktree that holds the original until
    the first candidate (the fixed pipeline's), or "separate", the original in a worktree of its own
    beside the candidate's (a controller job's). It follows the strategy the job was saved with, so
    no key is written to a fixed job's configuration."""
    return "shared" if pipeline(config) else "separate"


def builds(config):
    """Whether the job's own preparation builds its trees: its owner configured preparation recipes
    and each tree has a worktree of its own (the separate layout), in which the job runs them: in
    the original's at the freeze, and in the candidate's again whenever the candidate holds other
    files than its last preparation ran on (freeze.preparation_due). Only such a job reads a
    program that a recipe builds into the tree and a check starts as the tree's own
    (verification.built_programs): its baselines record it so, its comparisons hold a candidate to
    no bytes of it, and its binding names it by its place. A job without recipes, a fixed job's one
    worktree (prepared once, as the original) and everything outside a job rebuild nothing, and
    hold every file a command names by its bytes, as they always did."""
    return bool((config or {}).get("prepare_checks")) and layout(config) == "separate"


def lookup(name):
    """The tool named ``name``, None for a name no tool has."""
    _load()
    return TOOLS.get(name)


def tools():
    """Every tool, in registration (stage) order."""
    _load()
    return list(TOOLS.values())


_CONTEXT: dict[str, Callable] = {}


def context(name):
    """Register what a tool module adds to the controller's context: ``fn(state)`` -> JSON data."""
    def register(fn):
        _CONTEXT[name] = fn
        return fn
    return register


def context_providers():
    _load()
    return dict(_CONTEXT)


def _sequencing(op):
    """A finished operation that moves the candidate's state (neutral tools do not, and an owner's
    write is no step of the job)."""
    spec = lookup(op["tool"])
    return op.get("kind") != OWNER and op["status"] == "ok" and not (spec and spec.neutral)


@dataclass(frozen=True)
class JobState:
    """A read-only view of one job: config, committed checkpoint, progress and journal."""
    config: dict
    checkpoint: dict | None
    progress: dict
    ops: tuple  # this session's operations, oldest first
    history: tuple  # every operation of the job
    session: int = 0
    decisions: tuple = ()  # every strategy decision record (kind "decision"), oldest first

    @property
    def job_dir(self):
        return Path(self.config["job_dir"])

    @property
    def phase(self):
        return self.checkpoint["phase"] if self.checkpoint else None

    @property
    def strategy(self):
        return strategy_of(self.config)

    def last(self, *names):
        """This session's latest finished operation (of one of ``names``), or None; neutral tools
        (see Tool.neutral) never count as the job's last step."""
        return next((op for op in reversed(self.ops) if _sequencing(op) and (not names or op["tool"] in names)), None)


def read_journal(job_dir, *, strict=False):
    """The journal's entries. A crash can cut off only the line being written, the last one, and
    the next append drops it (see _append). ``strict`` (a controller job's ledger index) treats
    any other unreadable line as changed evidence; otherwise such a line is skipped."""
    path = Path(job_dir) / JOURNAL
    if not path.is_file():
        return []
    entries = []
    text = path.read_bytes().decode("utf-8", errors="replace")  # undecodable bytes make their line unreadable
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        # Strict: every line but a cut-off last one is an entry numbered by its position, so a
        # damaged, removed or repeated line is noticed (a lost tail is not: no seal names the last line).
        cut_off = number == len(lines) and not text.endswith("\n")
        if strict and not cut_off and (not isinstance(entry, dict) or entry.get("seq") != len(entries) + 1):
            from .. import execution
            raise execution.CheckpointInvalid("The job's operation journal changed")
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


_JOURNALS: dict[str, threading.Lock] = {}  # job directory -> the lock of its journal's appends
_JOURNALS_GUARD = threading.Lock()


def _append(job_dir, entry):
    """Append one journal line; ``seq`` numbers every line of the journal. Returns the line's seq.
    A job has one writer process, whose threads (a background operation's, see job_tools.background)
    append one at a time."""
    with _JOURNALS_GUARD:
        journal = _JOURNALS.setdefault(str(Path(job_dir)), threading.Lock())
    with journal:
        return _append_line(job_dir, entry)


def _append_line(job_dir, entry):
    path = Path(job_dir) / JOURNAL
    if path.is_file():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            # A crash cut off the last line. Drop it, or this entry would join it on one unreadable line.
            os.truncate(path, data.rfind(b"\n") + 1)
    # After the last readable line's number, so a skipped damaged line never makes two lines share one.
    entry = {**entry, "seq": max((item.get("seq", 0) for item in read_journal(job_dir)), default=0) + 1}
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return entry["seq"]


def begin_session(job_dir, reason):
    """Start a new session: later strategies ignore unsealed work of earlier sessions."""
    sessions = [entry.get("session", 0) for entry in read_journal(job_dir) if entry.get("kind") == "session"]
    session = max(sessions, default=0) + 1
    _append(job_dir, {"kind": "session", "session": session, "reason": reason, "time": _now()})
    return session


def _process():
    """This process, for the start line of an operation it runs (None where the platform has no
    process identities)."""
    from ..execution_backends import process_identity
    identity = process_identity(os.getpid())
    return identity and {"host": socket.gethostname(), **{key: identity[key] for key in ("pid", "start", "uid")}}


def _unfinished(op, process, session):
    """The operation a start line began, while it has no op line. It is running while the worker
    session that started it lasts and interrupted once that ended: a later session began (a
    launch, or the fork this journal was copied into), or its process is gone. A process this host
    cannot check (another host's, or none recorded) counts as running until a later session."""
    from ..execution_backends import process_matches
    ended = op.get("session") != session or (
        process is not None and process.get("host") == socket.gethostname() and not process_matches(process))
    status = "interrupted" if ended else "running"
    return {**op, "id": operation_id(op), "status": status, "outcome": status,
            "result": {"reason": INTERRUPTED} if ended else {}}


def _operations(entries, session):
    """The journal's operations, each once and in journal order: its op line, or the operation
    of its start line while it has none (with the artifacts its saved lines named), and the
    owner's writes that saved ledger artifacts."""
    ended = {operation_id(entry) for entry in entries if entry.get("kind") == "op"}
    saved = {}
    for entry in entries:
        if entry.get("kind") == "saved":
            saved.setdefault(entry["op"]["id"], []).extend(entry["op"]["artifacts"])
    operations = []
    for entry in entries:
        if entry.get("kind") in ("op", OWNER):
            operations.append(entry)
        elif entry.get("kind") == "start":
            op = {**entry["op"], "seq": entry["seq"]}
            if operation_id(op) not in ended:
                named = saved.get(operation_id(op))
                operations.append(_unfinished({**op, **({"artifacts": named} if named else {})},
                                              entry.get("process"), session))
    return tuple(operations)


def read_state(config):
    from .. import execution
    _load()  # neutral tools (see _sequencing) are known only once every tool module is registered
    job_dir = Path(config["job_dir"])
    checkpoint = execution._committed_checkpoint(job_dir)[0] if execution._has_checkpoint(job_dir) else None
    from . import ledger
    entries = read_journal(job_dir, strict=ledger.enabled(config))
    session = max((entry.get("session", 0) for entry in entries if entry.get("kind") == "session"), default=0)
    ops = _operations(entries, session)
    return JobState(config, checkpoint, execution._progress(config),
                    tuple(op for op in ops if op.get("session") == session), ops, session,
                    tuple(entry for entry in entries if entry.get("kind") == "decision"))


@dataclass
class Context:
    """What a tool receives: the job's config and state, and who called it."""
    config: dict
    state: JobState
    caller: str
    saved: list = field(default_factory=list)  # references of the ledger artifacts this call saved
    operation: str | None = None  # the operation's id once its start line is journaled
    # What a call that then raises keeps as its line's result: the part of its work it settled first
    # (a workspace batch whose author calls ended, some given back, before it stopped its job).
    settled: dict | None = None

    def save(self, kind, value):
        """Keep ``value`` as an artifact of the job's ledger (a fixed job's keeps it as an internal
        detail); returns its reference. The call's journal line names it, also when the call is
        stopped after saving it."""
        from . import ledger
        reference = ledger.put(self.job_dir, kind, value)
        self.saved.append(reference)
        return reference

    def name(self):
        """Have the journal name the artifacts saved so far now, in a "saved" line: a call does this
        before it seals a state head that names one, so a worker killed before the op line leaves
        that artifact on record (its interrupted operation has it, see _operations). A call that
        wrote no start line (a fixed job's) has only its op line."""
        if self.operation is not None and self.saved:
            _append(self.job_dir, {"kind": "saved", "op": {"id": self.operation, "artifacts": list(self.saved)}})

    def hint(self, others, controller):
        """Where a refusal or result sends its reader: ``controller`` for a call of the controller
        agent, which does not see the history tools ``others`` names (strategies.controller.
        HIDDEN_TOOLS) and reads the same in its round's context and workspace; else ``others``."""
        from ..strategies.controller import CALLER
        return controller if self.caller == CALLER else others

    @property
    def job_dir(self):
        return Path(self.config["job_dir"])

    @property
    def worktree(self):
        from ..execution import _job_worktree
        return _job_worktree(self.config)

    @property
    def checkpoint(self):
        return self.state.checkpoint

    def paths(self):
        """The placeholders owner checks may use (see execution._replace)."""
        return {"worktree": str(self.worktree), "job_dir": str(self.job_dir),
                "plan_path": str(self.job_dir / "plan.json"), "baseline_path": str(self.job_dir / "baseline.json")}

    def read(self, name):
        from .. import execution
        return execution._read(self.job_dir / name)


def _now():
    from .. import execution
    return execution._now()


def _stops(error):
    """Whether ``error``, raised by a tool, stopped its call rather than failing it (the line says "stopped"): one
    of the job worker's stops (execution.WORKER_STOPS: a cancellation or the deadline, its watchdog's, a hold, a
    terminal record) or a runner that pauses the job (RunnerOutputRejected)."""
    from .. import execution
    return isinstance(error, (*execution.WORKER_STOPS, execution.RunnerOutputRejected))


def _plain(value):
    """``value`` as the journal keeps it."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def recorded(state, name, params, request_id, *, shown="get_operation_status"):
    """What a call named ``request_id`` gets without running anything, or None when no operation
    has that id yet (the call then runs under it).

    The same tool and parameters are the same request: it returns the result the journal
    recorded, also when that was "blocked", or "running" while the operation is in progress.
    Anything else is a conflict (execution.IdempotencyConflict): another tool or other parameters
    under the id, or an operation that raised or was interrupted instead of returning (it has no
    result to return, and an id never runs a tool twice, so trying again takes a new id). ``shown``
    is what the conflict names as showing the recorded operation: a controller, which has no
    get_operation_status (strategies.controller.HIDDEN_TOOLS), reads its history.jsonl."""
    from .. import execution
    from . import ledger
    if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
        raise ValueError("A request id is 1 to 100 letters, digits, - or _ and does not start with op-")
    op = next((op for op in state.history if operation_id(op) == request_id), None)
    if op is None:
        return None
    if op["tool"] != name or op.get("params") != _plain(dict(params or {})):
        raise execution.IdempotencyConflict("Request id " + request_id + " already names another call (" + op["tool"]
                                            + " with its own parameters); use a new request id")
    result = op.get("result") or {}
    if op["status"] == "blocked":
        return {"outcome": "blocked", **result}
    if op["status"] == "running":
        return {"outcome": "running", "operation_id": request_id}
    if op["status"] != "ok":
        raise execution.IdempotencyConflict(
            "The operation of request id " + request_id + " ended without a result (" + op["status"] + (
                ": " + op["error"] if op.get("error") else "") + "); " + shown + " shows what was recorded. "
            "Use a new request id to call the tool again")
    if any(item["id"] == result.get("stored") for item in op.get("artifacts") or []):
        return ledger.get(state.job_dir, state.history, result["stored"])  # the whole page, as the first call got it
    return result


CONCURRENT = frozenset({"read_state", "stop_process"})  # effects of the calls that run beside an operation
DELIVERED = "The job was delivered; only an owner's authorization (job-authorize) reopens it"


def _blocked(spec, state, params=None):
    """Why ``spec`` cannot run on ``state``, or None. A delivered job's sealed state changes only by
    an owner's authorization, so only queries and cancel_operation run on it, also a call that was
    chosen or queued before the delivery ended. With the ``params`` of a call: None also where the
    tool's requirement blocks it and the tool waives that for this call (Tool.waived)."""
    from . import ledger
    if not set(spec.effects) <= CONCURRENT and ledger.head(state.progress)["delivered"]:
        return DELIVERED
    reason = spec.requires(state) if spec.requires else None
    if reason is not None and params is not None and spec.waived is not None and spec.waived(state, params):
        return None
    return reason


def starts(config, spec):
    """Whether a call of ``spec`` journals a start line before it runs: in a controller job every
    tool but a query, which only reads."""
    from . import ledger
    return ledger.enabled(config) and spec.effects != ("read_state",)


def invoke(config, name, params=None, *, caller="owner", ref=None, request_id=None, background=False):
    """Run one tool and journal it. A tool that cannot run now returns outcome "blocked";
    exceptions (stops, integrity errors and bugs) are journaled and raised unchanged.
    ``ref`` ties the operation to the strategy decision that chose it (round and call index).
    ``request_id`` names the operation; a request the journal already holds is answered from it
    and nothing runs or is journaled (see recorded).

    A job changes under one operation at a time: a call waits for the job's background operation
    to end, except a query and cancel_operation (their effects are CONCURRENT), which answer at
    once. ``background`` (controller jobs) returns {"outcome": "running", "operation_id"} once
    the operation has started, and its thread journals it when it ends (see job_tools.background);
    a call that runs at once anyway (a query) ignores it."""
    from . import background as operations, ledger
    from ..effort_runner import _validate
    spec = lookup(name)
    if spec is None:
        raise ValueError("Unknown job tool: " + str(name))
    params = dict(params or {})
    _validate(params, spec.params)
    job_dir = Path(config["job_dir"])
    if set(spec.effects) <= CONCURRENT:
        # Beside a running operation the progress on disk may be one it has not sealed yet: the
        # next call that changes the job checks it.
        return _call(config, spec, params, caller, ref, request_id, checked=not operations.busy(job_dir))
    if background and not ledger.enabled(config):
        raise ValueError("Only a controller job runs operations in the background")
    if request_id is not None:  # answered at once, also while its operation (or another) runs
        replay = recorded(read_state(config), name, params, request_id)
        if replay is not None:
            return replay
    if not background:
        with operations.lock(job_dir):
            return _call(config, spec, params, caller, ref, request_id)

    def body(started):
        with operations.lock(job_dir):
            try:
                return _call(config, spec, params, caller, ref, request_id, started=started)
            finally:
                operations.settle(config)
    operation_id, result = operations.start(job_dir, body)
    return result if operation_id is None else {"outcome": "running", "operation_id": operation_id}


def _call(config, spec, params, caller, ref, request_id, *, checked=True, started=None):
    """One call of ``spec`` on the job's state now (see invoke). ``started(id)`` is told the
    operation's id once its start line is written, before the tool runs."""
    from .. import execution
    from . import background as operations, ledger
    name = spec.name
    state = read_state(config)
    if checked:
        ledger.check_progress(state)  # changed progress is an integrity error: raised, with no line of its own
    if request_id is not None:
        replay = recorded(state, name, params, request_id)
        if replay is not None:
            return replay
    entry = {"kind": "op", "session": state.session, "tool": name,
             "caller": caller, "params": params, "started_at": _now(), **({"ref": ref} if ref else {}),
             **({"id": request_id} if request_id is not None else {})}
    entry["candidate"] = ledger.candidate(state)  # what the operation ran on
    from . import pair
    # What a job of a pair refuses, said before anything the tool itself needs: the rule is the reason, not
    # the state the job happens to be in.
    problem = pair.refusal(config, state, name, params, caller) or _blocked(spec, state, params)
    if problem:
        _append(state.job_dir, {**entry, "status": "blocked", "outcome": "blocked", "result": {"reason": problem}})
        return {"outcome": "blocked", "reason": problem}
    if starts(config, spec):
        # The start line: from here on the operation can be found, also if this process dies.
        # A background call's start line says so, for readers of unfinished operations (the run page).
        call = {**entry, **({"background": True} if started is not None else {})}
        seq = _append(state.job_dir, {"kind": "start", "op": call, "process": _process()})
        entry.setdefault("id", "op-" + str(seq))
        if started is not None:
            started(entry["id"])
    started_at = time.monotonic()
    ctx = Context(config, state, caller, operation=entry["id"] if starts(config, spec) else None)

    def named(artifacts):
        """The line's ledger fields: the artifacts the call saved and the binding they were observed under."""
        if not artifacts:
            return {}
        return {"artifacts": artifacts, "binding": ledger.binding(state)}
    try:
        from .. import check_executor
        # The job's checks run where its owner's setting says.
        with check_executor.active(config):
            result = spec.fn(ctx, **params) or {}
    except Refused as refusal:
        result = {"outcome": "blocked", "reason": str(refusal)}
    except BaseException as error:
        how = operations.stopping(state.job_dir, entry.get("id"))  # a background operation told to end
        try:
            _append(state.job_dir, {**entry, "status": "cancelled" if how == "cancelled" else "stopped"
                                    if how or _stops(error) else "error",
                                    "error": type(error).__name__, "duration_seconds": round(time.monotonic() - started_at, 3),
                                    "message": execution._hide_private(config, str(error))[:MAX_MESSAGE],
                                    **({"result": ctx.settled} if ctx.settled is not None else {}),
                                    **named(ctx.saved)})  # what it observed before it stopped stays on record
        except (OSError, ValueError):
            pass
        raise
    # A tool may also refuse its parameters in this state (Refused, or outcome "blocked") before changing anything.
    # Only a query's result (a page of history) can be too large for the journal; a stage's result stays whole.
    journaled, stored = ledger.journaled(state.job_dir, result) if spec.effects == ("read_state",) else (result, [])
    _append(state.job_dir, {**entry, "status": "blocked" if result.get("outcome") == "blocked" else "ok",
                            "outcome": result.get("outcome"), "result": journaled,
                            "duration_seconds": round(time.monotonic() - started_at, 3), **named([*ctx.saved, *stored])})
    _announce(config, name, result, entry.get("candidate"))
    return result


# The tools whose outcome a controller job's public events say (outcome_event), each with the phase of its
# event: the one its own events have, and for a save the author's, whose drafts it saves or refuses.
ANNOUNCED = {"save_candidate": "refactoring", "compare_behavior": "verifying", "check_installation": "installing",
             "compare_performance": "performance"}
# Why a comparison ran no check of a candidate whose preparation did not pass (verify.observe_behavior's
# ``not_built``), as its event says it.
NOT_BUILT = {"candidate_not_built": "the candidate's preparation did not pass, so the candidate was not built and "
                                    "every retained check counts as failed",
             "candidate_preparation_limit_reached": "the candidate's preparation was ended for a limit or could not "
                                                    "be started, so nothing is known of the candidate"}
_SAID_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")  # a candidate or capability id, as the pages show them
_SAID_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")  # an outcome or a reason code


def outcome_event(name, result, candidate=None):
    """How a call of the tool ``name`` ended, as the sentence of a public event and its codes, or
    None for a tool, or an outcome, that the events do not say: (message, codes).

    ``result`` is the tool's result and ``candidate`` the candidate the call ran on. Only enums,
    counts and ids are taken from them (an outcome, a reason code, a number, a candidate id, the
    ids of the failed capabilities, at most five): no check name, path, or text a session wrote.

    - save_candidate: the candidate the drafts were saved as, or that the save was refused, with its
      reason codes and, for drafts that repeat the original, the measured share and the limits.
    - compare_behavior: its scope (a targeted one is a screen), the candidate, how many checks
      failed and in which capabilities, how many were not run, and the outcome's code. Of a
      candidate whose preparation did not pass, for which no check ran (the result's
      ``not_built``): that it was not built and every check counts as failed, or that its
      preparation was ended for a limit and nothing is known of it; the code is among the event's.
    - check_installation: how many of its steps passed (nothing where none is configured).
    - compare_performance: how many criteria failed and how many of them ran slower than allowed,
      or the reason nothing was measured."""
    if name not in ANNOUNCED or not isinstance(result, dict):
        return None
    count = lambda key: result[key] if type(result.get(key)) is int and result[key] >= 0 else None
    code = lambda value: value if isinstance(value, str) and _SAID_CODE.fullmatch(value) else None
    ident = lambda value: value if isinstance(value, str) and _SAID_ID.fullmatch(value) else None
    outcome, on = code(result.get("outcome")), (" of " + ident(candidate) if ident(candidate) else "")
    if name == "save_candidate":
        if outcome == "done" and ident(result.get("candidate_id")):
            return ("The drafts are saved as " + result["candidate_id"] + "."
                    + (" Its files are those of an earlier candidate." if result.get("unchanged") is True else ""),
                    ["candidate_saved"])
        if outcome != "rejected":
            return None
        codes = [item for item in result.get("codes") or [] if code(item)][:5] or [code(result.get("reason")) or "rejected"]
        overlap = result.get("original_overlap") if isinstance(result.get("original_overlap"), dict) else {}
        numbers = {key: overlap.get(key) for key in ("percent", "compared_lines", "limit_percent", "functions",
                                                     "function_limit_percent")}
        measured = (f": {numbers['percent']}% of {numbers['compared_lines']} compared lines repeat the original, where "
                    f"the owner allows {numbers['limit_percent']}%, and {numbers['functions']} functions are over the "
                    f"limit of {numbers['function_limit_percent']}% for one function"
                    if all(type(value) in (int, float) and not isinstance(value, bool) for value in numbers.values()) else "")
        return ("The save of the drafts was refused (" + ", ".join(codes) + ")" + measured + ". No candidate was made.",
                ["save_refused", *codes])
    if name == "compare_behavior":
        if outcome is None or outcome in {"blocked", "not_run"}:
            return None
        scope = "targeted" if result.get("scope") == "targeted" else "full"
        unbuilt = result.get("not_built") if result.get("not_built") in NOT_BUILT else None
        if unbuilt is not None and result.get("unsafe") is not True:
            return ("The " + scope + " comparison" + on + " ran no check: " + NOT_BUILT[unbuilt] + " (" + outcome + ").",
                    ["comparison_" + outcome, unbuilt])
        failed = count("failed_checks_total") if count("failed_checks_total") is not None else count("failures")
        where = [item for item in result.get("failed_capabilities") or [] if ident(item)]
        skipped = count("unverified_checks")
        return ("The " + scope + " comparison" + on
                + (" saw frozen inputs change and is no evidence" if result.get("unsafe") is True
                   else " found no failed check" if not failed
                   else f" found {failed} failed check" + ("s" if failed != 1 else "")
                        + (", in " + ", ".join(where[:5]) + (" and others" if len(where) > 5 else "") if where else ""))
                + (f"; {skipped} check" + ("s were" if skipped != 1 else " was") + " not run" if skipped else "")
                + " (" + outcome + ").", ["comparison_" + outcome])
    if name == "check_installation":
        total, passed = count("checks_total"), count("checks_passed")
        if outcome is None or not total or passed is None:
            return None  # nothing is configured, or the call did not run its steps
        return (f"The installation check{on} ended {outcome}: {passed} of {total} steps passed.",
                ["installation_" + outcome])
    if outcome == "not_evaluated":
        reason = code(result.get("reason"))
        return ("The performance" + on + " was not compared with the original" + (" (" + reason + ")" if reason else "")
                + ".", ["performance_not_evaluated"])
    criteria, missed, slower = count("criteria"), count("failed_total"), count("slower")
    if outcome is None or criteria is None or missed is None:
        return None
    return (f"The performance comparison{on} ended {outcome}: {missed} of {criteria} criteria failed"
            + (f", {slower} of them slower than the owner allows" if slower else "") + ".", ["performance_" + outcome])


def _announce(config, name, result, candidate):
    """Say in a controller job's public events how a call of ``name`` ended (outcome_event). Before,
    the events said that a save, a comparison or an installation check began and never how it ended:
    whoever followed them (the run page's log, a watch) read "Controller round 3: choosing the next
    tool calls" after a save had been refused, and found the refusal in the journal alone. A fixed
    job's events stay plugin's, sentence by sentence."""
    from .. import execution
    from . import ledger
    if name not in ANNOUNCED or not ledger.enabled(config):
        return
    said = outcome_event(name, result, candidate)
    if said is None:
        return
    try:
        execution._event(config["job_dir"], ANNOUNCED[name], said[0], event_codes=said[1])
    except execution.JobAlreadyTerminal:
        pass  # the job's record ended meanwhile, and keeps its last word


INSTALLATION_WITHOUT_PYTHON = ("Build and check the current worktree with the owner's installation steps ({programs}) in "
                               "a fresh empty directory: no Python environment is made (not_configured without them).")


def summary_for(spec, state=None):
    """What the tool ``spec`` does, as a job with ``state`` is told it: its summary, but for the
    installation check of a job none of whose steps starts Python, which makes no Python
    environment (execution.installation_without_python). Without a job, and for every other
    tool and job, the summary as it is declared."""
    from .. import execution
    programs = execution.installation_without_python(state.config.get("installation_checks")) \
        if state is not None and spec.name == "check_installation" else None
    return INSTALLATION_WITHOUT_PYTHON.format(programs=" and ".join(programs)) if programs else spec.summary


def catalog(state=None):
    """The job tools with their stage and parameters and, for a job's ``state``, whether each can run
    now."""
    return [{"name": spec.name, "stage": spec.stage, "summary": summary_for(spec, state), "params": copy.deepcopy(spec.params),
             "effects": list(spec.effects), "neutral": spec.neutral,
             **({"blocked": _blocked(spec, state)} if state is not None else {})}
            for spec in tools()]


def operation_summary(op):
    """One journal operation without its parameters' private text (for pages and the controller)."""
    return {"id": operation_id(op), "candidate": op.get("candidate"),
            "artifacts": [item["id"] for item in op.get("artifacts") or []],
            **{key: op.get(key) for key in ("seq", "session", "tool", "caller", "status", "outcome",
                                            "duration_seconds", "started_at", "error", "ref")}}


def operation_id(op):
    """The request id its caller gave, else ``op-<seq>`` of its first journal line (an op line
    that followed a start line carries that id)."""
    return op.get("id") or "op-" + str(op["seq"])


def _load():
    # Registers the tools, in stage order; workspaces, manage, history and contract add the controller's own
    # tools, pair those that join the two jobs of a pair.
    from . import freeze, contract, authoring, workspaces, verify, decide, deliver, manage, history  # noqa: F401
    from . import pair  # noqa: F401
