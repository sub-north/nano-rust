# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functionality-first scheduling and recovery of harness-owned generated files.

An accepted snapshot means the configured checks passed, not semantic
equivalence. Originals, verifier inputs and authoring contracts are never
copied into the recovery archive or restored into the authoring workspace.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import uuid

from . import prompts, rewrite
from .repair_policy import classify_verification_failures, criteria

STATE = "rewrite-progress.json"
EVIDENCE = ("verification.json", "installation.json", "candidate.json", "candidate-checks.json", "runner.json")


def initial_state():
    # verified_attempt/verified_phase: the latest verified candidate, from which a
    # later rejected attempt is decided. failed_optimizations: reverted or
    # rejected optimization attempts. Older saved states lack these fields.
    return {"schema_version": 1, "phase": "initial", "author_attempts": 0,
            "repair_attempts": 0, "optimization_attempts": 0, "restorations": 0,
            "accepted": None, "rejected_attempts": 0,
            "failed_optimizations": [], "verified_attempt": None, "verified_phase": None}


def checks_accepted(plan, report, candidate_passed, installation):
    """Behavior acceptance from the checks alone; the runner's exit status never decides it. An
    installation whose steps passed but those its owner excluded as unrunnable here (``not_run``)
    counts as the delivery checks so excluded do: it is no failure, and delivery's gap."""
    decision = classify_verification_failures(plan, report)
    # The criteria: retained checks the original passed, the same way twice (repair_policy.criteria).
    retained = criteria(plan, report, decision)
    return (candidate_passed and not decision["unsafe"]
            and not decision["failed_checks"] and not decision["unverified_checks"]
            and report.get("verification_scope", "full") == "full"
            and report.get("status") == "checks_passed" and bool(retained)
            and all(passed for _, passed in retained)
            and installation.get("status") in {"passed", "not_configured", "not_run"})


def _draft_entries(root):
    """Generated entries (files and links) and directories.

    Integration's classifier decides what is generated: everything outside Git,
    nanolize controls and runtime caches, including build output and unmeasured
    directories, so a rejected attempt's drafts are restored completely.
    """
    root = Path(root)
    entries, directories = [], []
    for directory, dirs, names in os.walk(root):
        parts = Path(directory).relative_to(root).parts
        kept = []
        for name in sorted(dirs):
            path = Path(directory, name)
            if rewrite._directory_kind(root, parts + (name,)) in {"private", "runtime"}:
                continue
            if path.is_symlink():
                entries.append(path)  # A linked directory is itself output; never follow it.
            else:
                kept.append(name)
        dirs[:] = kept
        directories.extend(Path(directory, name) for name in kept)
        entries.extend(Path(directory, name) for name in sorted(names) if not rewrite._private_name(name))
    return entries, directories


def generated_files(root):
    """Digests of the author's generated files, as integration and the drafts see them: a link, a
    file that cannot be read or a name that is not text (rewrite.text_name) is a ValueError or an
    OSError, as integration refuses each."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Rewrite authoring workspace is missing or redirected")
    files = {}
    for path in _draft_entries(root)[0]:
        if path.is_symlink():
            raise ValueError("Rewrite authoring workspace cannot contain symbolic links")
        if path.is_file():
            rewrite._ordinary(path)
            name = path.relative_to(root).as_posix()
            if not rewrite.text_name(name):
                raise ValueError("Rewrite authoring file names must be UTF-8 text")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def unreadable_drafts(root):
    """How many generated drafts in ``root`` are ordinary files that cannot be read (a mode of 000):
    save_drafts could not keep them before an author call."""
    return sum(1 for path in _draft_entries(Path(root))[0]
               if path.is_file() and not path.is_symlink() and not rewrite._readable(path))


def save_drafts(root, destination):
    """Copy the generated drafts before an author call, once per attempt and atomically.

    A copy left by an interrupted run of the same attempt is kept: it holds the
    drafts from before that attempt, not the interrupted output.
    """
    root, destination = Path(root), Path(destination)
    if destination.is_dir():
        return
    staging = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    for path in _draft_entries(root)[0]:
        if path.is_file() and not path.is_symlink():
            target = staging / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    os.replace(staging, destination)


def discard_drafts(root, saved, rejected):
    """Undo a rejected author call: its drafts move to ``rejected``, ``saved`` returns."""
    root, saved, rejected = Path(root), Path(saved), Path(rejected)
    shutil.rmtree(rejected, ignore_errors=True)
    entries, directories = _draft_entries(root)
    for path in entries:
        target = rejected / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, target)
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()
    for path in sorted(saved.rglob("*")):
        if path.is_file():
            target = root / path.relative_to(saved)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def ranked_size(size):
    """What two accepted candidates are compared by: the measured total less Python comments and
    docstrings (``comparison_tokens``), so a candidate is never the smaller one for having deleted
    its documentation; the total where a record has no such count. The size target is unaffected."""
    value = size.get("comparison_tokens")
    return value if type(value) is int else size.get("total_tokens", size.get("tokens"))


def replaces(previous, size, phase, attempt=None, performance=None, worse=False):
    """Whether a behavior-accepted candidate of ``size``, made in ``phase``, takes the place of the
    remembered one ``previous`` (None: there is none yet).

    The smaller one stays (by ranked_size), except that a behavior-accepted optimization
    replaces what was remembered: a later failed optimization then returns to the last
    accepted candidate, keeping what the earlier one improved.

    ``performance`` is the candidate's class in a job that holds candidates to the original's
    performance (performance_evidence.remembered; None in any other job, which then decides as it
    always did). Performance comes before size there: a candidate whose comparison passed replaces
    one whose comparison did not, whatever their sizes, and one whose comparison did not pass never
    replaces one whose comparison did, whatever made it. Between two of the same kind the rule
    above decides, and a behavior-accepted performance repair replaces what was remembered as an
    accepted optimization does: a later repair that breaks behavior then returns to the candidate
    before it, keeping what the earlier repair gained (a repair may grow the code, so the size
    would never choose it). ``worse``: the candidate does worse than the remembered one on a
    benchmark (performance_evidence.worse). An optimization that does never takes its place,
    since it is the candidate that is about to be undone. A performance repair that does is
    remembered like any other accepted repair: nothing undoes a repair for what it traded, so it
    stays the job's candidate, and it is what the next repair or optimization is made from,
    returns to and is compared with."""
    if previous is None:
        return True
    if previous["attempt"] == attempt:
        return False
    if performance is not None and (performance == "passed") != (previous.get("performance") == "passed"):
        return performance == "passed"
    if worse and phase == "task_optimization":
        return False
    return ranked_size(size) < ranked_size(previous) or phase in {"task_optimization", "performance_repair"}


def remember(directory, state, report, attempt, performance=None, slower=None, worse=False):
    """Keep the candidate a failed optimization (and, in a job with performance acceptance, a
    performance repair that broke behavior) is restored to: the one ``replaces`` chooses among the
    behavior-accepted candidates. With ``performance`` (see replaces) the record keeps that class
    and, with ``slower``, how much slower the candidate ran on each benchmark it failed
    (performance_evidence.slower_by), by which a later candidate is told from it."""
    size = report.get("actual_size", {})
    if size.get("complete") is not True or type(size.get("total_tokens")) is not int:
        return
    if not replaces(state.get("accepted"), size, state.get("phase"), attempt, performance, worse):
        return
    saved = snapshot(directory, "accepted", attempt)
    state["accepted"] = {**saved, "candidate_git_head": report["candidate_git_head"], "tokens": size["total_tokens"],
                         **({"comparison_tokens": size["comparison_tokens"]} if type(size.get("comparison_tokens")) is int else {}),
                         **({"performance": performance} if performance is not None else {}),
                         **({"slower": slower} if slower is not None else {})}


def snapshot(directory, kind, attempt, author=None):
    """Copy the author's generated files to ``directory/<kind>/<attempt>`` for restore().

    ``kind`` is a named slot ("accepted", "best") or the candidate archive ("candidates",
    where ``attempt`` is a candidate id). The snapshot is built beside its destination and
    renamed into place, so an interrupted copy never looks complete. A directory already
    at the destination is not referenced by the sealed state: it is left by a crash
    before the checkpoint that would have referenced it, so it is kept aside as evidence
    instead of being overwritten. Returns the attempt, files and modes restore() checks.
    ``author`` is another authoring directory to copy from (an implementation workspace's).
    """
    author, archive = directory / "authoring" if author is None else Path(author), directory / kind
    archive.mkdir(exist_ok=True)
    if archive.is_symlink():
        raise ValueError(_SNAPSHOT_NAMES[kind] + " snapshots cannot be stored through a symbolic link")
    destination = archive / str(attempt)
    staging = archive / (".staging-" + str(attempt) + "-" + uuid.uuid4().hex)
    staging.mkdir()
    files = generated_files(author)
    for name in files:
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(author / name, target)
    if destination.exists() or destination.is_symlink():
        os.replace(destination, archive / (".interrupted-" + str(attempt) + "-" + uuid.uuid4().hex))
    os.replace(staging, destination)
    return {"attempt": attempt, "files": files, "modes": {name: (author / name).stat().st_mode & 0o777 for name in files}}


def artifacts(directory, state):
    """Seal recovery bytes and immutable evidence in every later checkpoint.

    Progress itself is embedded in each checkpoint record rather than sealed as
    a file, because it changes before the next checkpoint is written.
    """
    paths = []
    saved = state.get("accepted")
    if saved:
        paths.extend(directory / "accepted" / str(saved["attempt"]) / name for name in saved["files"])
        paths.extend(directory / "attempts" / str(saved["attempt"]) / name for name in EVIDENCE)
    verified = state.get("verified_attempt")
    if verified:
        # Delivered as-is when a later attempt is rejected and no retry remains.
        attempt = directory / "attempts" / str(verified)
        paths.extend(attempt / name for name in EVIDENCE)
        if (attempt / "report-mapping.json").is_file():
            paths.append(attempt / "report-mapping.json")
    return paths


_SNAPSHOT_NAMES = {"accepted": "Accepted generated", "best": "Best repair", "candidates": "Candidate"}


def verified(directory, snapshot, saved):
    """The directory of the snapshot ``saved`` describes (what snapshot() returned), once it
    still holds exactly those files, digests and modes; anything else is a ValueError."""
    name_of = _SNAPSHOT_NAMES[snapshot]
    source = directory / snapshot / str(saved["attempt"])
    if generated_files(source) != saved["files"]:
        raise ValueError(name_of + " snapshot changed; refusing recovery")
    for name, mode in saved["modes"].items():
        if (source / name).stat().st_mode & 0o777 != mode:
            raise ValueError(name_of + " snapshot permissions changed")
    return source


def restore(directory, state, snapshot="accepted", saved=None):
    """Restore only generated files in this job's independent author repository.

    ``snapshot`` names the saved candidate: the behavior-accepted one, or the repair
    candidate with the fewest failures (``best``), each under ``directory/<snapshot>``
    and recorded in ``state``. ``saved`` (what snapshot() returned) restores any other
    snapshot under ``directory/<snapshot>``, such as one candidate of the archive.
    """
    saved = state[snapshot] if saved is None else saved
    source = verified(directory, snapshot, saved)
    author = directory / "authoring"
    clear_drafts(author)
    for name in saved["files"]:
        target = author / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    state["restorations"] += 1


def clear_drafts(author):
    """Remove the generated drafts of the authoring directory ``author`` and the generated
    directories they leave empty, retaining .git, controls and caches."""
    for name in generated_files(author):
        (author / name).unlink()
    for path in sorted(_draft_entries(author)[1], key=lambda item: len(item.parts), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()


def feedback(state, action, previous=None, performance=False):
    """The stage's part of an author's feedback (``repair_strategy``): what the call is for, what
    comes first, and what an optimization that was undone had failed. ``performance``: the job holds
    its candidates to the original's performance. Its authors then read the three-part priority, a
    performance repair's own instruction, and which benchmarks an undone optimization had slowed
    (``reverted_performance``, by id); for any other job the feedback is what it always was."""
    repairing = {"behavior_repair", "delivery_repair"} | ({"performance_repair"} if performance else set())
    return {"phase": action,
            "priority": ["retained_behavior", *(["performance"] if performance else []), "source_configuration_tokens"],
            "local_code_growth_allowed": action in repairing,
            "defer_unrelated_simplification": action in repairing,
            "accepted_candidate_available": state.get("accepted") is not None,
            "optimization_attempts": state["optimization_attempts"],
            "previous_optimization_reverted": state["phase"] == "restore",
            "instruction": prompts.text("author.feedback.task_optimization") if action == "task_optimization"
                           else prompts.text("author.feedback.performance_repair")
                           if performance and action == "performance_repair"
                           else prompts.text("author.feedback.behavior_repair"),
            "reverted_failures": previous or [],
            **({"reverted_performance": list(state.get("reverted_performance") or [])} if performance else {})}


def public_progress(state, *, accepted, budget_status, max_optimization_attempts, performance=None):
    """Enums/counts only; archive paths and generated filenames stay private. ``performance``: the
    three fields a job with performance acceptance adds (performance_evidence.progress_fields), None
    for any other job."""
    return {"priority": "functionality_first", "behavior_acceptance": "passed" if accepted else "not_established",
            "size_acceptance": budget_status if budget_status in {"met", "unmet", "unverified"} else "unverified",
            "author_attempts": state["author_attempts"], "repair_attempts": state["repair_attempts"],
            "optimization_attempts": state["optimization_attempts"], "restorations": state["restorations"],
            "rejected_attempts": state.get("rejected_attempts", 0),
            "failed_optimizations": len(state.get("failed_optimizations", [])),
            "stop_reason": state.get("stop_reason"),
            "max_optimization_attempts": max_optimization_attempts,
            "accepted_candidate_available": state.get("accepted") is not None, **(performance or {})}
