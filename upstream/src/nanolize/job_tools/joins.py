# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The joins between the files a job keeps as the original's and the code its authors wrote, as a
job reads, repairs and reports them (carried_joins has the reading; nothing here runs anything).

A kept file is never edited, so a name it imports from rewritten code and that is gone can only
come back from the author of the rewritten file. Four places take part, each with a function
here:

- every author call that starts from the candidate is told the missing names of the files its
  capabilities own (told: feedback.json ``carried_joins``), and the call leaves on record that
  it was (noted: the names in the job's private record RECORD, and for a call that names a
  scope the digest of that scope's missing names in the job's progress);
- a controller job's mainline makes one author call for the scope that owns the rewritten file,
  before anything else observes the candidate, at most JOIN_CALLS for a scope and never twice
  for the same missing names (standing, called: strategies.advice._joins_call);
- what is still missing at the delivery is a gap of it (gap: acceptance's GAP), and the
  delivery's result and one event say what was checked, what is missing and what was repaired
  (delivered: ``result.carried_joins``, the event carried_joins_checked).

While a first implementation is still written scope by scope, a name is missing only because
the scope that owns its file is not written yet. Such a miss is none here: it is neither
recorded, nor told, nor repaired (written).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import carried_joins
from .. import execution as ex
from . import ledger

RECORD = "carried-joins.json"  # in the job directory: every missing name an author call of this job was told
CALLS = "carried_join_calls"   # in the job's progress: {scope: the digests of the missing names its author calls were told}
GAP = "carried_joins_broken"   # the delivery gap: a kept file imports a name the delivered candidate does not provide
JOIN_CALLS = 2                 # the author calls a job's mainline makes for the missing names of one scope, at most
MAX_SEEN = 2000                # the missing names the record keeps, at most
LISTED = 50                    # the missing names a delivery's result lists; it counts them all


def _plan(job_dir):
    try:
        return ex._read(Path(job_dir) / "plan.json")
    except (OSError, ValueError):
        return None


def found(config, job_dir, plan=None):
    """carried_joins.check for the candidate the job's worktree holds, held against the original
    the job was made from (the configuration's ``root``, where it is still there); None where the
    manifest keeps no file the check reads or names (carried_joins.reads), the plan cannot be read,
    or the trees cannot.

    Whatever the reading raises is None too, but the worker's own stop: the mainline asks before
    every decision of a job that keeps a Python file (standing), and a file of the candidate or
    of the original that the reader cannot take (a literal nested too deep for it, a name that
    is no text) must cost that job a reading, not every step."""
    try:
        plan = _plan(job_dir) if plan is None else plan
        if not plan or not carried_joins.reads(carried_joins.kept(plan)):
            return None
        original = Path(str(config.get("root") or ""))
        worktree = ex._project_path(config, Path(job_dir) / "worktree")
        return carried_joins.check(plan, worktree, original if original.is_dir() else None,
                                   recipes=bool(config.get("prepare_checks")))
    except Exception as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise
        return None


def _owners(plan):
    """An original file -> the scope of the plan's partition that owns it; {} where the plan has none."""
    from .. import scopes
    try:
        return {name: scope["id"] for scope in scopes._scopes(plan) for name in scope.get("files") or []}
    except (KeyError, ValueError, TypeError):
        return {}


def written(state, plan, report):
    """The missing names of ``report`` that are the rewrite's doing now, by the scope that owns the
    rewritten file (None: no scope of the selection owns it, as a file of a capability that was
    left out): ``{scope or None: [entries]}``. Without the names whose scope the job has not
    written yet while it writes its first implementation scope by scope
    (strategies.advice.unwritten): their module is not there because its turn has not come."""
    from ..strategies import advice
    owners, grouped = _owners(plan), {}
    for item in (report or {}).get("missing") or []:
        grouped.setdefault(owners.get(item["imports_from"]), []).append(item)
    waiting = set(advice.unwritten(state, [name for name in grouped if name is not None]))
    return {name: items for name, items in grouped.items() if name not in waiting}


def _digest(items):
    """The missing names ``items`` as one short digest: the same names missing are the same digest."""
    text = json.dumps(sorted((item["carried_file"], item["module"], item["name"] or "") for item in items))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def standing(state):
    """{scope: the digest of its missing names} for the candidate the job holds: the scopes whose
    rewritten files lack a name that a kept file imports (written); {} where nothing is missing,
    before the first candidate and in a job that keeps no Python file."""
    if state.checkpoint is None or ledger.candidate(state) is None:
        return {}
    plan = _plan(state.job_dir)
    report = found(state.config, state.job_dir, plan)
    if not report or not report["missing"]:
        return {}
    return {name: _digest(items) for name, items in sorted(written(state, plan, report).items(), key=lambda item: str(item[0]))
            if name is not None}


def called(state, scope):
    """The digests of the missing names that the job's author calls for ``scope`` were told (noted):
    standing's digest of the scope at each such call, as the job's progress keeps them."""
    kept = (state.progress.get(CALLS) or {}).get(scope)
    return {item for item in kept if isinstance(item, str)} if isinstance(kept, list) else set()


def noted(ctx, progress, scope=None):
    """Leave on record that the author call that is about to start was told missing names (told):
    the names that are the rewrite's doing now go into the job's private record (RECORD), so
    that a delivery can say what was repaired, and for a call that names ``scope`` the digest of
    that scope's missing names (standing) goes into ``progress`` (CALLS), which the call's
    checkpoint seals: the mainline makes no second call for the same names (called)."""
    plan = _plan(ctx.job_dir)
    report = found(ctx.config, ctx.job_dir, plan)
    if not report or not report["missing"]:
        return
    grouped = written(ctx.state, plan, report)
    seen = {(item["carried_file"], item["module"], item["name"] or "") for items in grouped.values() for item in items}
    if seen - _seen(ctx.job_dir):
        ex._save(Path(ctx.job_dir) / RECORD,
                 {"schema_version": 1, "seen": [list(item) for item in sorted(seen | _seen(ctx.job_dir))[:MAX_SEEN]]})
    if scope is not None and grouped.get(scope):
        calls = {name: list(digests) for name, digests in (progress.get(CALLS) or {}).items()}
        calls[scope] = sorted({*calls.get(scope, ()), _digest(grouped[scope])})
        progress[CALLS] = calls


def _seen(job_dir):
    try:
        listed = ex._read(Path(job_dir) / RECORD).get("seen")
    except (OSError, ValueError):
        return set()
    return {tuple(item) for item in listed or [] if isinstance(item, list) and len(item) == 3
            and all(isinstance(part, str) for part in item)}


def told(ctx, capabilities):
    """What an author call for ``capabilities`` (None: the whole selection) that starts from the
    job's candidate is told of its joins: carried_joins.for_author's entries for the rewritten
    files those capabilities own, of the names that are the rewrite's doing now (written); []
    where there is none."""
    plan = _plan(ctx.job_dir)
    report = found(ctx.config, ctx.job_dir, plan)
    if not report or not report["missing"]:
        return []
    missing = [item for items in written(ctx.state, plan, report).values() for item in items]
    return carried_joins.for_author(plan, {"missing": missing}, capabilities)


def gap(state):
    """The detail of the gap GAP for the candidate the job holds, or None where no kept file lacks a
    name: how many names are missing, in how many kept files, the scopes whose rewritten files
    lack them and the mainline's author calls made for them; ``left_out`` counts, where there are
    any, the ones among them that are the selection's doing (the module is of a capability the
    selection leaves out: no author is asked for it)."""
    plan = _plan(state.job_dir)
    report = found(state.config, state.job_dir, plan)
    if not report or not report["missing"]:
        return None
    grouped = written(state, plan, report)
    missing = [item for items in grouped.values() for item in items]
    if not missing:
        return None
    scopes, outside = sorted(name for name in grouped if name is not None), sum(1 for item in missing if item.get("left_out"))
    return {"missing": len(missing), "carried_files": len({item["carried_file"] for item in missing}), "scopes": scopes,
            "calls": {"used": sum(len(called(state, name)) for name in scopes), "max": JOIN_CALLS},
            **({"left_out": outside} if outside else {})}


def gap_words(config, job_dir, plan):
    """The gap GAP in the words of a fixed job's summary, or None where the candidate its worktree
    holds lacks no name that a kept file imports. A fixed job decides its status from what its
    pipeline observed, not from an acceptance report: it reads the joins here, so that a join
    that stays broken is the same gap as in a controller job (the delivery ends with gaps and is
    not pushed). Before, its event said "the delivery says so as a gap" and the job succeeded."""
    report = found(config, job_dir, plan)
    if not report or not report["missing"]:
        return None
    count, files = len(report["missing"]) + report["omitted"], len({item["carried_file"] for item in report["missing"]})
    return ("names that kept files import from rewritten code are missing in the delivered code: %d (in %d kept file%s)"
            % (count, files, "" if files == 1 else "s"))


def delivered(config, job_dir, plan, result):
    """Say in a delivery's result what the static check of names between the kept files and the
    delivered candidate found (``carried_joins``), and in one event (carried_joins_checked):
    ``checked_files`` (the kept files read: Python, TypeScript and JavaScript), ``imports`` (the names they take from
    rewritten modules of which the reader could say whether they are there), ``undecided`` (the
    ones it could not: neither missing nor found), ``missing`` (each ``{"carried_file",
    "imports_from", "name"}``, with ``"left_out": true`` where the module is of a capability the
    selection leaves out; the first LISTED; ``missing_total`` counts them), ``repaired`` (the
    names an author call of this job was told were missing that the delivered candidate
    provides), ``status`` (carried_joins.check's: failed, undecided where nothing is missing and
    a name could not be decided, passed, not_checked) and ``guards`` (what the check does not see).
    For a job that keeps a source a compiler reads, ``compile_options`` holds the comparison of
    the build definitions' option marks with the original's (carried_joins.compile_options), and
    the event says where they differ; such a job that keeps no Python file has the same keys,
    with nothing read (``status`` not_checked). Absent for a job that keeps neither. A job that
    keeps TypeScript or JavaScript files has them read too (``by_ecosystem``, a missing name of a
    type position marked ``type_only``), and kept source of a language neither reader knows is
    counted and named (``not_compared``): the event says it was not compared, but in a Python
    project that keeps no TypeScript or JavaScript file (carried_joins.python_project), whose
    event says what it said before. Nothing here keeps
    a delivery from being made."""
    report = found(config, job_dir, plan)
    original = Path(str(config.get("root") or ""))
    try:
        worktree = ex._project_path(config, Path(job_dir) / "worktree")
        options = carried_joins.compile_options(plan, worktree, original if original.is_dir() else None)
    except (OSError, ValueError, KeyError, TypeError):
        options = None
    if report is None and options is None:
        return
    # A job that keeps compiled sources and no Python file read no name: the same shape, and it says so.
    said = {"checked_files": 0, "imports": 0, "undecided": 0, "missing": [], "missing_total": 0, "repaired": 0,
            "status": "not_checked", "guards": carried_joins.GUARDS}
    if report is not None:
        now = {(item["carried_file"], item["module"], item["name"] or "") for item in report["missing"]}
        said = {"checked_files": report["checked_files"], "imports": report["imports"], "undecided": report["undecided"],
                "missing": [{**{key: item[key] for key in ("carried_file", "imports_from", "name")},
                             **({"type_only": True} if item.get("type_only") else {}),
                             **({"left_out": True} if item.get("left_out") else {})} for item in report["missing"][:LISTED]],
                "missing_total": len(report["missing"]) + report["omitted"],
                "repaired": len(_seen(job_dir) - now), "status": report["status"], "guards": report["guards"],
                **({"not_read": report["not_read"]} if report["not_read"] else {}),
                **{key: report[key] for key in ("by_ecosystem", "not_compared", "type_only_absent") if key in report}}
    if options is not None:
        said["compile_options"] = options
    result["carried_joins"] = said
    words = []
    if report is not None and "by_ecosystem" in report:
        words.append(_mixed_words(report, said))
    elif report is not None and (report["checked_files"] or report["not_read"] or not report.get("not_compared")):
        count, open_ones = said["missing_total"], report["undecided"]
        outside = sum(1 for item in report["missing"] if item.get("left_out"))
        words.append("The names that " + str(report["checked_files"]) + " kept Python file"
                     + ("" if report["checked_files"] == 1 else "s") + " import from rewritten modules were read in the "
                     "delivered candidate's source (nothing was imported or run). Of the " + str(report["imports"])
                     + " that could be decided, "
                     + ("none is missing" if not count else str(count) + (" is" if count == 1 else " are") + " missing, so "
                        "the kept code that imports " + ("it" if count == 1 else "them") + " fails where it is imported, "
                        "and the delivery says so as a gap")
                     + (" (" + str(outside) + " of them from a capability the selection leaves out, which no author "
                        "writes)" if outside else "")
                     + (", " + str(said["repaired"]) + " that an earlier candidate lacked "
                        + ("was" if said["repaired"] == 1 else "were") + " repaired" if said["repaired"] else "") + "."
                     + (" " + str(open_ones) + (" name is" if open_ones == 1 else " names are") + " of modules that may bind "
                        "a name in a way the reader does not follow: neither missing nor found." if open_ones else ""))
    if report is not None and report.get("type_only_absent"):
        absent = report["type_only_absent"]
        words.append("The edition's kept files name " + str(absent["imports"]) + " type"
                     + ("" if absent["imports"] == 1 else "s") + " of " + str(absent["files"]) + " file"
                     + (" that is" if absent["files"] == 1 else "s that are") + " not in this edition (their capabilities "
                     "are left out), by type-only imports: nothing needs them at run time and they are no gap, but the "
                     "edition does not type-check as a whole.")
    if report is not None and report.get("not_compared") and ("by_ecosystem" in report
                                                              or not carried_joins.python_project(plan)):
        other = report["not_compared"]
        words.append(("No name was compared: the " if not report["checked_files"] else "Not compared: ")
                     + str(other["files"]) + " kept file" + ("" if other["files"] == 1 else "s") + " of a language neither "
                     "reader knows (" + ", ".join(other["listed"]) + (", ..." if other["files"] > len(other["listed"]) else "")
                     + ") " + ("was" if other["files"] == 1 else "were") + " not read for the names " + ("it imports"
                     if other["files"] == 1 else "they import") + " from rewritten code.")
    if options is not None and options["status"] == "differ":
        words.append("The compile options in the build definitions differ from the original's ("
                     + str(len(options["only_in_original"])) + " only in the original, "
                     + str(len(options["only_in_delivery"])) + " only in the delivery): the kept sources may be built "
                     "another way than the original builds them. " + options["note"])  # which says: a hint, no gap
    if words:
        ex._event(job_dir, "verifying", " ".join(words), event_codes=["carried_joins_checked"])


def _mixed_words(report, said):
    """The event's sentence of a record that read kept TypeScript or JavaScript files (by_ecosystem)."""
    parts = report["by_ecosystem"]
    count, open_ones = said["missing_total"], report["undecided"]
    read = [str(part["checked_files"]) + " kept " + label + (" file" if part["checked_files"] == 1 else " files")
            for name, label in (("python", "Python"), ("node", "TypeScript or JavaScript")) if name in parts
            for part in [parts[name]]]
    node, outside = parts["node"], sum(1 for item in report["missing"] if item.get("left_out"))
    return ("The names that " + " and ".join(read) + " import from rewritten files were read in the delivered "
            "candidate's source (nothing was imported or run). Of the " + str(report["imports"]) + " that could be decided ("
            + str(node["type_only"]) + " of them type-only imports of TypeScript), "
            + ("none is missing" if not count else str(count) + (" is" if count == 1 else " are") + " missing, so the "
               "kept code that imports " + ("it" if count == 1 else "them") + " fails where it is imported, and the "
               "delivery says so as a gap")
            + (" (" + str(outside) + " of them from a capability the selection leaves out, which no author writes)"
               if outside else "")
            + (", " + str(said["repaired"]) + " that an earlier candidate lacked " + ("was" if said["repaired"] == 1 else "were")
               + " repaired" if said["repaired"] else "") + "."
            + (" " + str(open_ones) + (" name is" if open_ones == 1 else " names are") + " undecided: neither missing nor "
               "found." if open_ones else "")
            + (" " + str(node["incomplete"]) + " kept TypeScript or JavaScript file" + (" was" if node["incomplete"] == 1
               else "s were") + " not read to the end or has an import of a form the reader does not know: it may import "
               "more than was compared." if node["incomplete"] else "")
            + (" " + str(report["not_read"]) + " kept file" + (" was" if report["not_read"] == 1 else "s were")
               + " not read at all." if report["not_read"] else ""))
