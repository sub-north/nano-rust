# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The stop rule: where repairing a rewritten capability has stopped paying, the job stops and says
which of the original's paths to keep next time.

A job cannot put an original file back once its contract is sealed (the plan, the scopes and the
size measurement are fixed by then). What it did instead, when an author's rewrite of a
capability would not build or would not hold the original's speed, was to go on spending: one
more author call for the build, the next candidate, the next comparison. On the recorded runs
that was nine candidates and an hour of GPU comparisons in one project and five whole-model
starts in another, and the delivery then carried the gap all the same.

Two moments say that it is time to stop, and the job has both:

- the owner's preparation recipes failed twice on a candidate, an author call for the scope that
  owns the build's files was told where they fail, and on the candidate that followed they failed
  twice again (build_stopped, from the freeze's second failure, by freeze.build_told: no further
  author call is made for it). A build that passes later takes the suggestion back: a delivery
  names it only while the candidate's preparation still fails and no preparation with every
  recipe has passed since the job stopped (_standing);
- a performance criterion is still failed in the comparison of the candidate that is delivered,
  and the owner's policy allows no further performance repair (performance: read when the
  delivery is made, which is where a job goes once those repairs are spent).

At each the job names the capability and the original's paths of it that an author rewrote, as
the text to add to ``carry=`` in a next run: an event (carry_suggested) and the delivery's
``result.carry_suggestions``. It asks nobody and pauses nothing, attended or not: the job goes
on to its delivery with the gap it has. No file is put back in this run.
"""
from __future__ import annotations

from pathlib import Path

from .. import execution as ex
from .. import performance_evidence

RECORD = "carry-suggestions.json"  # in the job directory: the suggestions the job made before its delivery
BUILD, SPEED = "preparation_failed_twice", "performance_still_failed"
MAX_PATHS = 50   # the paths one suggestion lists; ``more`` counts the rest
MAX_SAID = 12    # the paths an event names


def _carried(plan):
    """The files every candidate of ``plan`` holds as the original's (capabilities.carried_paths)."""
    from ..capabilities import carried_paths
    return set(carried_paths(plan))


def _typed(plan, paths):
    """``paths`` (original files) as they can be typed after ``carry=``: a folder in the place of its
    files where every production file of the original below it is among them and they are more
    than one (a layout of sixty files was sixty paths, cut in the event and in the result, so the
    text could not be typed whole), and without a file whose name reads as a test: the
    conversion refuses such a path under ``carry=``, and a run that types it ends at its first
    stage. ``(the paths, how many files were left out as tests)``."""
    from ..repository import classify
    listed = {name for name in paths if classify(name) != "test"}
    below = {}
    for name in plan.get("inventory") or {}:
        parts = name.split("/") if isinstance(name, str) else []
        for end in range(1, len(parts)):
            below.setdefault("/".join(parts[:end]), set()).add(name)
    chosen, covered = [], set()
    for folder in sorted((folder for folder, names in below.items() if len(names) > 1 and names <= listed), key=len):
        if not any(folder.startswith(other + "/") for other in chosen):
            chosen.append(folder)
            covered |= below[folder]
    return sorted([*chosen, *(listed - covered)]), len(set(paths)) - len(listed)


def _entry(plan, capability, paths, why, **more):
    paths, tests = _typed(plan, paths)
    return {"capability": capability, "paths": paths[:MAX_PATHS], "why": why,
            **({"more": len(paths) - MAX_PATHS} if len(paths) > MAX_PATHS else {}),
            **({"test_named_files": tests} if tests else {}), **more}


def _kept(job_dir):
    """The job's record (RECORD) as it is kept, oldest first: each suggestion with ``attempt``, the
    number of the candidate the job stopped on; [] where it made none."""
    try:
        found = ex._read(Path(job_dir) / RECORD).get("suggestions")
    except (OSError, ValueError):
        return []
    return [item for item in found or [] if isinstance(item, dict) and isinstance(item.get("paths"), list)]


def recorded(job_dir):
    """The suggestions the job made before its delivery (RECORD), oldest first, as a result says
    them (without the record's own ``attempt``); [] where it made none."""
    return [{key: value for key, value in item.items() if key != "attempt"} for item in _kept(job_dir)]


def _standing(state, kept):
    """The build suggestions ``kept`` (_kept) that hold of the candidate a delivery is made of, as a
    result says them: its preparation does not pass (freeze.preparation_failed, which is what
    the gap candidate_preparation_not_passed reads), and no preparation with every recipe has
    passed on a candidate after the one the job stopped on (freeze.passed_after of the
    suggestion's ``attempt``).

    Before, the first alone decided for all of them: a build the job gave up, that a later call
    repaired and that then failed for another reason was delivered as "keep next time" again,
    of a failure no author had been told twice. A suggestion kept without an attempt (a record
    made before) goes by the preparation alone."""
    from . import freeze
    if not kept or not freeze.preparation_failed(state):
        return []
    return [{key: value for key, value in item.items() if key != "attempt"} for item in kept
            if not freeze.passed_after(state, item.get("attempt"))]


def _said(entries):
    """The paths of ``entries`` as the text to type: ``carry=a,b,c``, the first MAX_SAID."""
    paths = sorted({path for item in entries for path in item["paths"]})
    return "carry=" + ",".join(paths[:MAX_SAID]) + (" (and %d more, in the job's result)" % (len(paths) - MAX_SAID)
                                                    if len(paths) > MAX_SAID else "")


def build_stopped(ctx, scope, paths):
    """The stop rule's first moment, for the scope ``scope`` whose author was already called for a
    failed build of the declared paths ``paths``: say which original files of the scope the
    recipes build from and an author rewrote, by capability, as what to keep next time. One
    event (carry_suggested) and the job's record (RECORD), once: a later candidate whose build
    fails the same way adds nothing. The entries; [] where the scope owns no such file or the
    plan cannot be read (nothing is said then)."""
    from .. import scopes
    try:
        plan = ex._read(Path(ctx.job_dir) / "plan.json")
        found = next(item for item in scopes._scopes(plan) if item["id"] == scope)
    except (OSError, ValueError, KeyError, StopIteration):
        return []
    kept, selected = _carried(plan), set(plan["selection"]["kept"])
    among = {name for name in found.get("files") or []
             if name not in kept and any(name == path or name.startswith(path + "/") for path in paths)}
    owned = {}
    for node in plan["capabilities"]:
        if node["id"] in selected:
            for name in among & set(node.get("files") or ()):
                owned.setdefault(node["id"], set()).add(name)
    entries = [entry for entry in (_entry(plan, name, owned[name], BUILD, scope=scope) for name in sorted(owned))
               if entry["paths"]]
    from . import freeze
    earlier = _kept(ctx.job_dir)
    # Said already, of a build that has not passed since: a later candidate's failure says it once. One that
    # passed since and stops again is said again, under the candidate it stops on now.
    said = [{key: value for key, value in item.items() if key != "attempt"} for item in earlier
            if not freeze.passed_after(ctx.state, item.get("attempt"))]
    if not entries or all(entry in said for entry in entries):
        return entries
    earlier = [item for item in earlier if (item.get("capability"), item.get("why")) not in
               {(entry["capability"], BUILD) for entry in entries}]
    attempt = (ctx.checkpoint or {}).get("attempt")
    ex._save(Path(ctx.job_dir) / RECORD, {"schema_version": 1, "suggestions": [
        *earlier, *({**entry, **({"attempt": attempt} if type(attempt) is int else {})} for entry in entries)]})
    ex._event(ctx.job_dir, "preparing", "The job makes no further call for the build of " + ", ".join(sorted(owned))
              + " alone: the owner's preparation recipes failed twice on a candidate, an author call for " + scope
              + " was told where, and on the candidate that followed they failed twice again. The job goes on (the "
              "comparison of a candidate that was not built has regressed, and its repairs are told where the build "
              "fails, within the owner's limits), and "
              "a delivery of a candidate whose preparation did not pass says so as a gap. To keep the original's "
              "files of it in a next run, add to the entry line: " + _said(entries) + ".",
              event_codes=["carry_suggested"])
    return entries


def performance(config, plan, record, judged):
    """The stop rule's second moment, read when a delivery is made: the capabilities whose
    performance criteria the comparison ``record`` of the delivered candidate still fails, while
    the owner's policy allows no further performance repair (``judged``: the delivery's public
    performance, whose ``repairs`` say how many were used and allowed; None for a job that does
    not judge performance). Each with the original's files of the capability that an author
    rewrote, and the ids of its failed criteria. A failed criterion that names no capability
    (a number of the project's own benchmark command, which runs the project as a whole) gives
    one entry without a capability and without paths: nothing says which code it is slow in."""
    if judged is None or not performance_evidence.missed(config, record):
        return []
    detail = performance_evidence.gap_detail(config, record, judged["repairs"]["used"])
    if detail["status"] != "failed" or detail["repairs"]["used"] < detail["repairs"]["max"]:
        return []
    kept, selected = _carried(plan), set(plan["selection"]["kept"])
    files = {node["id"]: [name for name in node.get("files") or [] if name not in kept]
             for node in plan["capabilities"] if node["id"] in selected}
    named, unnamed = {}, []
    for item in performance_evidence.failed(record):
        # A designed benchmark's leaf, or the leaves a command claim says do the work its number times
        # (performance_evidence.attributed: declared, not verified); a number of a claim that names none stays unnamed.
        for capability in performance_evidence.attributed(item, selected)[0] or [item.get("capability")]:
            if files.get(capability):
                named.setdefault(capability, []).append(item.get("id"))
            elif capability not in files:  # one whose every file is kept already has nothing more to keep
                unnamed.append(item.get("id"))
    return [*(_entry(plan, name, files[name], SPEED, criteria=[item for item in named[name] if isinstance(item, str)])
              for name in sorted(named)),
            *([_entry(plan, None, [], SPEED, criteria=[item for item in unnamed if isinstance(item, str)])] if unnamed else [])]


def delivered(config, job_dir, plan, result, record, judged, state):
    """Say in a delivery's result what the stop rule suggests to keep next time
    (``carry_suggestions``: each ``{"capability", "paths", "why"}``, with ``scope`` for a build
    that stopped and ``criteria`` for performance; ``more`` where the paths were cut and
    ``test_named_files`` where files were left out because ``carry=`` refuses a path that reads
    as a test; the paths are folders where a whole folder is meant, _typed): what the
    job recorded when a build stopped (build_stopped), as far as it holds of the delivered
    candidate (_standing: its preparation still does not pass, and the build has not passed
    since the job stopped; a build that a later call repaired is no reason to keep its files),
    and what the delivered candidate's performance comparison says now (performance), for which
    one event is made here. Absent where there is none."""
    slow = performance(config, plan, record, judged)
    entries = [*_standing(state, _kept(job_dir)), *slow]
    if not entries:
        return
    result["carry_suggestions"] = entries
    named = [item for item in slow if item["capability"] is not None]
    if slow:
        count = sum(len(item.get("criteria") or []) for item in slow)
        ex._event(job_dir, "verifying", str(count) + " performance " + ("criterion is" if count == 1 else "criteria are")
                  + " still failed and the owner's policy allows no further performance repair: the job stops "
                  "repairing and delivers with the gap."
                  + (" The capabilities they measure: " + ", ".join(item["capability"] for item in named)
                     + ". To keep the original's files of them in a next run, add to the entry line: " + _said(named) + "."
                     if named else "")
                  + (" Of them, " + str(len(slow[-1]["criteria"])) + " name no capability (numbers of the project's "
                     "own benchmark commands, which run the project as a whole): nothing says which code they are "
                     "slow in, so no path is named for them." if slow[-1]["capability"] is None else ""),
                  event_codes=["carry_suggested"])
