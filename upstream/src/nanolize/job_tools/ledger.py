# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run ledger: immutable records ("artifacts") of what a job observed and did.

Each evidence tool and author call saves its record as
``artifacts/<kind>-<n>.json``; n counts the job's artifacts, so ids sort by time. The
operation's journal line names its artifacts with their sha256, the candidate the operation ran
on and that candidate's binding, so the journal is the ledger's index: history, the issue
handoff and owner diagnostics all read it. A stage's own record files (``attempts/<n>/...``,
which the run page reads) are written as before; an artifact is the same observation kept
unchangeable, also when the stage runs again on the same candidate.

A binding says what an observation was made on. An observation supports a decision about the
current candidate only while the binding still equals the job's current one (see latest); in a
controller job also when only the candidate's identity differs and its content is the same (see
same_code and current), unless its owner turned that reuse off (reuses).

The ledger also keeps the job's candidates. Each candidate's generated files are archived in
``candidates/<id>/`` and its record (how it was made, its commit, the archive's digests and
modes) is the artifact named by its id, ``candidate-<attempt>``. Which candidate is current,
which one was selected and whether the job was delivered is the state head: the ``run`` field
of the rewrite progress, so every checkpoint seals it and recovery restores it. The progress on
disk is the progress the last checkpoint sealed; check_progress refuses anything else.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from .. import execution as ex
from .. import records
from .. import rewrite_stages as stages

ROOT = "artifacts"
CANDIDATES = "candidates"
HEAD = "run"  # the state head's field in the rewrite progress
ID = re.compile(r"[a-z_]+-[1-9][0-9]*\Z")
STORED = 16000  # a larger tool result is kept as a "result" artifact instead of in the journal
REVISIONS = ("environment_revision", "original_environment_revision")
IDENTITY = ("candidate", "commit", "tree_sha256")  # the fields of a binding that name a candidate, not its code


def enabled(config):
    """Whether the job is a controller job, whose ledger its owner and agent work with: a strict
    journal with start lines, owner requests and background operations, and bindings that name the
    check environment. A fixed job keeps the ledger too, as an internal detail no deliverable or
    page reads, and plugin's records beside it (job_tools.pipeline)."""
    return config.get("strategy", {}).get("name") == "controller"


def put(job_dir, kind, value):
    """Save ``value`` as the job's next artifact; returns its reference for the journal. A
    candidate's record (kind "candidate") is named by the candidate's id instead of a number, so
    one id names the candidate, its archive and its record."""
    job_dir = Path(job_dir)
    root = job_dir / ROOT
    root.mkdir(mode=0o700, exist_ok=True)
    with ex._lock(job_dir / "artifacts.lock"):  # parallel author calls record receipts too
        number = 1 + max((int(path.stem.rsplit("-", 1)[1]) for path in root.glob("*-*.json")
                          if not path.name.startswith("candidate-")), default=0)
        path = root / ((value["id"] if kind == "candidate" else kind + "-" + str(number)) + ".json")
        ex._save(path, value)
    return {"id": path.stem, "kind": kind, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _indexed(op, reference):
    return {**reference, "seq": op["seq"], "time": op.get("started_at"), "tool": op["tool"],
            "candidate": op.get("candidate"), "binding": op.get("binding")}


def index(history):
    """Every artifact the journal names, oldest first, with what its operation ran on."""
    return [_indexed(op, reference) for op in history for reference in op.get("artifacts") or []]


def _content(job_dir, reference):
    path = Path(job_dir) / ROOT / (reference["id"] + ".json")
    try:
        data = path.read_bytes()
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ex.CheckpointInvalid("Saved evidence artifact changed: " + reference["id"])
    return json.loads(data)


def get(job_dir, history, artifact_id):
    """An artifact's content; changed bytes are an integrity error, an unknown id a KeyError."""
    reference = next((item for item in index(history) if item["id"] == artifact_id), None)
    if reference is None or not ID.fullmatch(str(artifact_id)):
        raise KeyError(artifact_id)
    return _content(job_dir, reference)


def latest(state, kind, candidate=None):
    """The newest artifact of ``kind`` observed under the job's current binding, as (its index
    entry, its content); (None, None) when there is none. Read from the journal backwards, so an
    observation of another candidate, contract, revision or environment never stands in for one
    of this state. Only an operation that returned keeps evidence: what one that stopped or
    failed saved before it raised is on record, never current.

    With ``candidate`` (an id), the newest such artifact of an operation that ran on that
    candidate, whatever its binding: what was last observed on a candidate the job has left."""
    current = binding(state) if candidate is None else None
    for op in reversed(state.history):
        if op["status"] == "ok" and (op.get("binding") == current if candidate is None
                                     else op.get("candidate") == candidate):
            for reference in reversed(op.get("artifacts") or []):
                if reference["kind"] == kind:
                    return _indexed(op, reference), _content(state.job_dir, reference)
    return None, None


def same_code(observed, now):
    """Whether an observation bound to ``observed`` is evidence for the binding ``now``: the same
    binding, or the same content with every other field equal. Only the candidate's identity (its
    id, commit and sealed tree, IDENTITY) may differ, and the content (``content_sha256``, which
    only a controller job binds) must be known: a candidate saved again with the same bytes (a
    restore, a selection of another candidate, a save of unchanged drafts) is the same code under
    the same contract, owner and environment revisions and check environment."""
    if observed == now:
        return True
    if not observed or not now or observed.get("content_sha256") in (None, "") \
            or observed.get("content_sha256") != now.get("content_sha256"):
        return False
    return ({key: value for key, value in observed.items() if key not in IDENTITY}
            == {key: value for key, value in now.items() if key not in IDENTITY})


def current(state, kind):
    """The newest artifact of ``kind`` that is evidence for the job's current code, as (its index
    entry, its content); (None, None) when there is none. The index entry's ``candidate`` is the
    candidate it was observed on.

    In a controller job it is the newest artifact of an operation that returned, bound to the same
    code (same_code: the current binding, or another candidate's with the same content and every
    other field equal; only the current binding when its owner turned evidence reuse off, see
    reuses), and for a comparison ("verification") only a full one, for a run of checks
    ("checks") only one that ran every owner delivery check (its ``all_passed`` is not None): a
    screen, a partial run or a timing run never stands in for them. In a fixed job it is exactly
    what latest(state, kind) returns."""
    if not enabled(state.config):
        return latest(state, kind)
    return _of_code(state, kind, binding(state))


def reuses(config):
    """Whether a controller job's evidence of the same code counts across candidates (same_code):
    its owner's strategy setting evidence_reuse, true unless set false (a job saved before the
    setting existed reuses). Without it an observation is evidence only for exactly the binding it
    was made under."""
    return (config.get("strategy") or {}).get("evidence_reuse", True) is not False


def _of_code(state, kind, now, through=None):
    """current()'s search for the code the binding ``now`` names, among the journal's lines up to
    ``through`` (a seq; all of them without): bound to the same code (same_code), or while evidence
    reuse is off (reuses) exactly to ``now``."""
    same = same_code if reuses(state.config) else (lambda observed, bound: observed == bound)
    for op in reversed(state.history):
        if (through is not None and op["seq"] > through) or op["status"] != "ok" or not same(op.get("binding"), now):
            continue
        for reference in reversed(op.get("artifacts") or []):
            if reference["kind"] != kind:
                continue
            content = _content(state.job_dir, reference)
            # A comparison without a scope is a full one, as acceptance and the advice read it.
            if kind == "verification" and content.get("verification_scope", "full") != "full":
                continue
            if kind == "checks" and content.get("all_passed") is None:
                continue
            return _indexed(op, reference), content
    return None, None


def of_candidate(state, kind, candidate):
    """The evidence of ``kind`` that a candidate the job has left was judged on, as (index entry,
    content). In a controller job it is what current() read while that candidate was current: the
    newest evidence of its code (the binding of the last operation that ran on it) observed before
    the job left it. Without such evidence, and in a fixed job, it is the newest artifact observed on
    the candidate itself (latest(state, kind, candidate)). The repair policy's replay reads it, so
    a round decided on evidence of the same files made on another candidate stays decided so."""
    if enabled(state.config):
        worked = [op for op in state.history if op.get("candidate") == candidate and op.get("binding")]
        found = _of_code(state, kind, worked[-1]["binding"], worked[-1]["seq"]) if worked else (None, None)
        if found[0] is not None:
            return found
    return latest(state, kind, candidate)


def of_base(state, kind, base):
    """The newest artifact of ``kind`` that is evidence now for the code of the saved candidate
    ``base``, as (its index entry, its content); (None, None) when there is none: what current()
    would return if the job restored that candidate now. An author call that starts from a
    candidate other than the job's current one is judged on it (authoring.role_mode: a parallel
    group's ``base``). For the current candidate, for None and in a fixed job it is current()'s.

    Another candidate's code is the code the last operation that ran on it was bound to. The
    contract, the owner and environment revisions and the check environment are the job's present
    ones: what was observed before one of them changed is no evidence now, and what was observed
    since on another candidate with the same files is (same_code). A candidate no operation ran on
    (a workspace's version that never was the job's candidate) has none."""
    if base is None or base == candidate(state) or not enabled(state.config):
        return current(state, kind)
    worked = [op for op in state.history if op.get("candidate") == base and op.get("binding")]
    if not worked:
        return None, None
    code = {key: worked[-1]["binding"].get(key) for key in (*IDENTITY, "content_sha256")}
    return _of_code(state, kind, {**binding(state), **code})


def compared(state):
    """The comparison the repair policy decides on, and the author's feedback describes, for the
    job's current code: current(state, "verification"), else the newest comparison bound to
    exactly the current binding (latest), which is then a screen. As in plugin's pipeline, a screen
    that found something to repair is what the repair is decided on, and one that cleared is
    followed by a full comparison. In a fixed job it is latest(state, "verification"), unchanged."""
    if not enabled(state.config):
        return latest(state, "verification")
    found = current(state, "verification")
    return found if found[0] is not None else latest(state, "verification")


def head(progress):
    """The state head in ``progress``: the current candidate's id, the selected candidate
    ({"id", "reason"}, and "by": "deliver" when a delivery selected it itself), whether the job was
    delivered, the contract in force and the one that
    carries the requirements (see contract), the owner revision (the latest authorization in
    force) and what the job awaits from its owner ({"kind": "authorization", "id"}, or None).
    Before a job's first candidate it is the default below."""
    return {"candidate": None, "selected": None, "delivered": False, "contract": "initial",
            "requirements_contract": "initial", "owner_revision": "initial", "awaiting": None,
            **(progress.get(HEAD) or {})}


def revisions(progress):
    """How often each environment was prepared, as the state head counts it: the candidate's
    (``environment_revision``) and the original's (``original_environment_revision``), 0 before any
    preparation. Only the controller's prepare_environment advances them (job_tools.freeze)."""
    run = head(progress)
    return {name: run.get(name, 0) for name in REVISIONS}


def set_head(progress, **changes):
    """Change the state head in ``progress``. The caller seals ``progress`` in its next
    checkpoint before it returns (see check_progress)."""
    progress[HEAD] = {**head(progress), **changes}


def candidate(state):
    """The id of the candidate the job's worktree holds, as its state head names it; None before
    the first candidate."""
    return head(state.progress)["candidate"]


def owner_revision(job_dir):
    """The job's current owner revision, which an owner's answer, diagnostics or authorization
    may name to show it was reviewed against the current state: the latest authorization in
    force ("initial" before any). The state head of the job's last checkpoint names it and the
    journal holds its chain (see contract.lineage); a fixed job has none."""
    from . import contract, read_journal
    job_dir = Path(job_dir)
    if not enabled(ex._read(job_dir / "config.json")) or not ex._has_checkpoint(job_dir):
        return contract.INITIAL
    revision = head(ex._committed_checkpoint(job_dir)[0]["progress"])["owner_revision"]
    return contract.owner_revision(contract.lineage(
        contract.authorizations(job_dir, read_journal(job_dir, strict=True)), revision))


def binding(state):
    """What an observation made now is bound to: the candidate and its sealed tree, the contract,
    the owner and environment revisions (in a controller job both: a comparison also observes the
    original) and, in a controller job, the environment its checks run in. Another candidate,
    contract, owner revision, prepared environment or check environment makes earlier evidence
    stale. The contract and the owner revision are the state head's (a fixed job's stay
    "initial").

    A controller job also binds ``original_environment_revision`` (a comparison observes the
    original too) and ``content_sha256``, the digest of the sealed tree's files without its commit:
    a candidate saved again with the same bytes (a restore) is a new candidate and commit with the
    same content, which is what the unstable rule compares (controller_memory.observed_code)."""
    tree, run = (state.checkpoint or {}).get("candidate_tree"), head(state.progress)
    bound = {"candidate": candidate(state), "commit": (tree or {}).get("head"),
             "tree_sha256": records.digest(tree) if tree else None,
             "contract": run["contract"], "owner_revision": run["owner_revision"],
             "environment_revision": revisions(state.progress)["environment_revision"]}
    if not enabled(state.config):
        return bound
    files = (tree or {}).get("files")
    return {**bound, "original_environment_revision": revisions(state.progress)["original_environment_revision"],
            "content_sha256": records.digest(files) if files is not None else None,
            "environment": environment(state)}


# While a reader asks what the job's own records hold (as_last_observed): the check environment of the
# job's newest observation, in place of this process's.
_OBSERVED = contextvars.ContextVar("nanolize_ledger_observed_environment", default=None)


@contextlib.contextmanager
def as_last_observed(state):
    """While the context lasts, evidence is judged under the check environment of the job's newest
    observation (the binding of the last operation that kept one), not under this process's.

    For a reader that asks what the job holds and is not the job's worker: its owner's resume, a
    status page. Such a process has another environment than the worker (another shell's PATH,
    another interpreter), so every observation the worker made would read as made elsewhere, and
    the answer to "has this job verified a candidate" would depend on who asks. Nothing is
    observed in this context: whatever runs checks binds them to the environment they run in.
    A job that has observed nothing yet is read under this process's environment, as before."""
    newest = next((op["binding"]["environment"] for op in reversed(state.history)
                   if isinstance(op.get("binding"), dict) and op["binding"].get("environment")), None)
    token = _OBSERVED.set(newest)
    try:
        yield
    finally:
        _OBSERVED.reset(token)


def environment(state):
    """A digest of where the job's checks run now: this interpreter and, for each check (the
    contract's, then the owner's delivery and installation checks), the fingerprint of its
    environment variables and the executable its argv names. A digest, because a binding is
    compared and shown whole (get_run_state gives it to the controller, which never sees check
    names or paths). The interpreter is named by its real path, however this process was started;
    checks that share their environment settings and argv[0] are fingerprinted once.

    Inside as_last_observed it is the digest of the job's newest observation instead."""
    observed = _OBSERVED.get()
    if observed is not None:
        return observed
    from .. import runtime_guard, verification
    from ..capability_verification import _all_checks
    plan, worktree = state.job_dir / "plan.json", ex._job_worktree(state.config)
    checks = [*(_all_checks(ex._read(plan)) if plan.is_file() else []),
              *(state.config.get("candidate_checks") or []), *(state.config.get("installation_checks") or [])]
    seen = {}
    # In a job whose own preparation builds its trees (builds): the programs it builds there that a check
    # starts, asked of Git once for all the first words (verification.built_programs; a file the sealed
    # candidate itself holds costs no question). Each is the tree's own, named by its place whatever the
    # candidate's build left there: a build that fails, or that takes a program away, changes no binding.
    from . import builds
    held = ex._project_files(state.config, ((state.checkpoint or {}).get("candidate_tree") or {}).get("files")) or ()
    programs = verification.built_programs(worktree, verification.first_words(checks), known=held, there=False) \
        if builds(state.config) else None

    def fingerprint(check):
        key = json.dumps([check.get("env_allowlist"), check.get("env"), check["argv"][0]], sort_keys=True)
        if key not in seen:
            seen[key] = {"environment": runtime_guard.environment_fingerprint(check, worktree)["sha256"], "executable":
                         verification._executable(worktree, check["argv"][0], runtime_guard.check_environment(check),
                                                  programs, there=False)}
        return seen[key]
    # Where they run when that is not here (a compute node: its kind, partition and what the node
    # is): what was observed in one place is no evidence of a candidate in another.
    from .. import check_executor
    place = check_executor.saved_identity(state.config)
    return records.digest({"python": os.path.realpath(sys.executable), "version": sys.version,
                           "checks": [fingerprint(check) for check in checks],
                           **({"check_executor": place} if place else {})})


def archive(job_dir, progress, attempt, made, commit, *, drafts=None):
    """Archive the drafts just integrated as ``commit`` as the job's candidate of ``attempt`` and
    make it the current one in ``progress``; returns the candidate's record.

    The generated files are copied to ``candidates/<id>/`` (rewrite_stages.snapshot). The record
    says how the candidate was made (``made``: "by" an author call, a restore, a merge or the
    drafts of workspaces, in which "mode", and from which candidates or workspaces) and keeps the
    digests and modes the archive is verified against. The caller seals ``progress`` in the
    candidate's checkpoint, so a record names only a candidate that a checkpoint holds (an
    interrupted attempt is rerun under the same number): the tools save the record before that
    checkpoint and the state head names it until a journal line does (see record).

    ``drafts`` is another authoring directory (an implementation workspace's): its generated
    files are archived under number ``attempt`` as a candidate that was never integrated
    (``commit`` None) and the job's current candidate stays what it was."""
    candidate_id = "candidate-" + str(attempt)
    saved = stages.snapshot(Path(job_dir), CANDIDATES, candidate_id, drafts)
    if drafts is None:
        set_head(progress, candidate=candidate_id)
    return {"id": candidate_id, "attempt": attempt, "made": made, "contract": head(progress)["contract"],
            "commit": commit, "archive": saved}


def record(job_dir, history, progress, candidate):
    """Save ``candidate``'s record (see archive) and have the state head in ``progress`` name it
    until a journal line does (``records``: candidate id -> sha256 of the record); returns the
    reference the call's journal line names. The caller then seals ``progress`` in the checkpoint
    that holds the candidate, so a worker killed between that checkpoint and the journal line, or
    a fork taken there, leaves no candidate without a record (see recorded)."""
    reference = put(job_dir, "candidate", candidate)
    named = {item["id"] for item in index(history)}
    pending = {key: value for key, value in (head(progress).get("records") or {}).items() if key not in named}
    set_head(progress, records={**pending, candidate["id"]: reference["sha256"]})
    return reference


def recorded(history, progress):
    """The reference of every candidate record, oldest first: those the journal names, and those
    only the state head names (see record)."""
    named = {item["id"]: item for item in index(history) if item["kind"] == "candidate"}
    sealed = {key: {"id": key, "kind": "candidate", "sha256": value}
              for key, value in (head(progress).get("records") or {}).items() if key not in named}
    return sorted([*named.values(), *sealed.values()], key=lambda item: int(item["id"].rsplit("-", 1)[1]))


def candidates(state):
    """The record of every candidate the job made, oldest first."""
    return [_content(state.job_dir, item) for item in recorded(state.history, state.progress)]


def archived(job_dir, history, candidate_id, progress=None):
    """A candidate's record and the directory of its archive, which still holds exactly the files,
    digests and modes the record names. An id without a record is a KeyError; a changed record
    or archive is an integrity error. ``progress`` finds a record only the state head names yet
    (see recorded)."""
    reference = next((item for item in recorded(history, progress or {}) if item["id"] == candidate_id), None)
    if reference is None:
        raise KeyError(candidate_id)
    record = _content(job_dir, reference)
    try:
        return record, stages.verified(Path(job_dir), CANDIDATES, record["archive"])
    except (OSError, ValueError) as error:
        raise ex.CheckpointInvalid("Candidate archive changed: " + candidate_id + " (" + str(error) + ")") from None


def restore(job_dir, history, progress, candidate_id):
    """Replace the job's drafts with an archived candidate's generated files (rewrite_stages.restore,
    which counts the restoration in ``progress``); returns the candidate's record. Raises as
    archived() does; drafts that cannot be replaced (links) are restore()'s ValueError."""
    record, _ = archived(job_dir, history, candidate_id, progress)
    stages.restore(Path(job_dir), progress, CANDIDATES, record["archive"])
    return record


def check_progress(state):
    """Raise unless a controller job's rewrite progress on disk is the progress its last
    checkpoint sealed.

    A tool seals the progress it changes before it returns, so between two steps the two are
    equal and a difference means the file was changed from outside: an integrity error, never a
    tool result. (A fixed job is not checked: plugin's pipeline leaves progress for a later step
    to seal after an author call counted after it ends, a refusal and an adopted decision.)

    Recovery returns the progress to the sealed one, so the error (execution.ProgressChanged)
    leaves a worker's job resumable."""
    sealed = (state.checkpoint or {}).get("progress")
    if not enabled(state.config) or sealed is None or state.progress == sealed:
        return
    raise ex.ProgressChanged("The job's rewrite progress differs from the progress its last checkpoint sealed")


def journaled(job_dir, result):
    """A query's ``result`` as the journal keeps it: a large one is stored as an artifact and
    replaced by its scalar fields and the reference, so history never embeds pages of history."""
    if len(json.dumps(result, default=str)) <= STORED:
        return result, []
    reference = put(job_dir, "result", result)
    small = {key: value for key, value in result.items() if value is None or type(value) in (str, int, float, bool)}
    return {**small, "stored": reference["id"]}, [reference]
