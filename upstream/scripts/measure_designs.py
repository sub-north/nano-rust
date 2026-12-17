# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the design of tests refused and cost in finished jobs, counted from their job directories.

    python scripts/measure_designs.py JOB_OR_FOLDER [JOB_OR_FOLDER ...]
    python scripts/measure_designs.py runs/ --calls runs/model-calls --json

A job directory is one that holds designed-tests.json or design/, or whose public record (public.json)
says that a design step asked nobody (a folder is searched for them).
Nothing is run and no model is called: the script reads what a job wrote, and writes nothing.

What it prints, over all the jobs and then for each:

- the refused files by stage and reason code (the first of a refusal's ``reasons``), and how many
  of them no designer was asked to correct (``unrevised``);
- the designer and reviewer sessions by phase: how many, the minutes they ran, the minutes that
  passed from the first start to the last end, and the dollars where the runner recorded them;
  round 2 is a row of that table, and the loop after a veto (the round that follows the first
  review, to the end of the second review) has a line of its own;
- the vetoes of both reviews, by the ground the reviewer named where a verdict names one of the
  words of its list (an older record names none; anything else a verdict holds there is counted
  as not of the list and never printed), and what became of each file the first review vetoed;
- which ecosystem's files the design wrote, and the leaves that got no designer, by cause (a leaf
  once for a cause, however many calls of the design recorded it);
- the design steps that asked nobody at all, by cause (a job once for a cause): such a step ends
  before it has a design, so no leaf has a record of it, and the job's event is what says it.

A session's minutes are in its own record (runner/run.json). When it started, and what it cost,
is in the record the Claude runner keeps of each call: beside the session (runner/claude-session)
or under the directory the owner's settings name (record_dir), given here with --calls or found as
``model-calls`` in a folder above the job. Without such a record a start is read from the dates of
the session's files, and dollars are reported as not recorded, never as zero.

By default nothing is printed that names a job or quotes a reviewer: a job is "job 1", and a
veto is counted. --names prints each job's directory, --reasons the reviewers' sentences. A job
whose record holds something this script cannot read is counted as one that says nothing, and
said to be so: the numbers of the other jobs stand.
"""

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD, DESIGN = "designed-tests.json", "design"
MAX_DEPTH = 8  # folders below a given one that are searched for job directories
SKIPPED = frozenset({".git", "node_modules", "site-packages", "__pycache__", "model-calls"})
ROUNDS = 2  # the rounds before the first review where the code beside this script cannot say (default_rounds)
# A session's place under design/, as leaf_test_design.design_tests names it.
ROUND = re.compile(r"round-([1-9][0-9]{0,3})\Z")
REVIEWS = {"review": "review", "review-2": "review 2", "review-exclusions": "review of exclusions"}
# What stands in a record where a code is expected is printed only when it is one: a record is data
# an agent or a project may have written, and the second reason of a veto is a reviewer's sentence.
CODE = re.compile(r"[a-z][a-z0-9_]{0,59}\Z")
STAGE = re.compile(r"[a-z][a-z0-9_-]{0,29}\Z")
NO_CODE = "(no code)"
NO_GROUND = "(none named)"
OTHER_GROUND = "(not of the reviewer's list)"  # a verdict holds something there that is no word of the list
# The states of a leaf's runner failure that mean nobody was asked for the leaf, with what each says.
NO_DESIGNER = {"other_ecosystem": "its source is of an ecosystem the design did not write for",
               "not_collected": "no designed file would have been collected",
               "no_export_in_contract": "its contract fixes no export that a designed file could import"}
# The codes of the event by which a design step says that it asked nobody, for every leaf at once, with
# what each says. Such a step writes no record and makes no design/ (execution._freeze_designed_tests).
NO_DESIGN = {"test_runner_not_installed": "the test runner the command for one designed file starts is not installed",
             "designed_form_not_available": "no test file is designed for the test runner the command starts"}
PUBLIC = "public.json"  # a job's public record: its events, each with the codes it was given
VETO, FILE_KINDS = "reviewer_veto", ("tests", "scenarios", "performance")
MAX_REASON = 2000  # characters of a reviewer's sentence that --reasons prints


def read(path):
    """The JSON object in ``path``, or {} for a file that is missing or holds something else."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def number(value):
    """``value`` as a finite number that is not negative, else None (a boolean is no number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (
            float("inf"), float("-inf")) or value < 0:
        return None
    return float(value)


def items(value):
    """The objects of a list in a record; nothing for anything else."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def code(value):
    return value if isinstance(value, str) and CODE.fullmatch(value) else NO_CODE


def place(item):
    """The path an entry of a record names, where it names one as a text; None for anything else."""
    value = item.get("path")
    return value if isinstance(value, str) else None


def stage_name(value, rounds):
    """How a refusal's ``round`` is printed: a designers' round by its number, any other stage by the
    word the design gives it (review, scope, scope-2, final)."""
    if type(value) is int:
        return "round %d" % value + (" (after the review)" if value > rounds else "")
    return value if isinstance(value, str) and STAGE.fullmatch(value) else NO_CODE


def asked_nobody(job):
    """The causes for which a design step of ``job`` asked nobody (NO_DESIGN), each once, sorted: the
    codes of the events of the job's public record. [] for a job without such a record or event."""
    events = read(os.path.join(job, PUBLIC)).get("events")
    return sorted({name for event in items(events) for name in (event.get("codes") if isinstance(event.get("codes"), list) else ())
                   if isinstance(name, str) and name in NO_DESIGN})


def job_directories(paths):
    """The job directories among ``paths`` and below them, each once, in the order found."""
    found = []
    for given in paths:
        start = os.path.abspath(given)
        for base, directories, files in os.walk(start):
            if RECORD in files or DESIGN in directories or PUBLIC in files and asked_nobody(base):
                directories[:] = []  # a job directory holds no other job's
                if base not in found:
                    found.append(base)
            elif base[len(start):].count(os.sep) >= MAX_DEPTH:
                directories[:] = []
            else:  # never into what an environment or a repository keeps for itself: no job is there
                directories[:] = sorted(item for item in directories if item not in SKIPPED)
    return found


def default_rounds():
    """The rounds a design asks before its first review, as the code beside this script has them
    (the round after a review is numbered one more); ROUNDS where that code cannot be read."""
    try:
        import inspect

        value = inspect.signature(_nanolize("leaf_test_design").design_tests).parameters["rounds"].default
    except Exception:  # whatever keeps the code from being read: the script still counts
        return ROUNDS
    return value if type(value) is int and value > 0 else ROUNDS


def reviewer_grounds():
    """The words a reviewer may name as the ground of a veto, as the code beside this script has
    them; none where that code cannot be read (every ground is then counted as not of the list)."""
    try:
        value = _nanolize("leaf_test_design").GROUNDS
    except Exception:
        return ()
    return tuple(word for word in value if isinstance(word, str)) if isinstance(value, (tuple, list)) else ()


def ecosystem_of(path):
    """The ecosystem whose source the file ``path`` is, by nanolize's table; None for any other
    file and where the table cannot be read."""
    try:
        return _nanolize("ecosystems").of_path(path)
    except Exception:
        return None


def _nanolize(module):
    """A module of the nanolize beside this script (the one whose job directories it reads best)."""
    import importlib

    source = str(ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return importlib.import_module("nanolize." + module)


def call_records(directories):
    """The Claude runner's records under ``directories`` (one folder a call: metadata.json names the
    result path of the session it ran, result.json what the call took): [(result path, record)].
    A call is read once, however often its folder is reached: a directory that is given with --calls
    and also lies above the job is one directory. (Before, every session of such a job was counted
    with twice its dollars.)"""
    found, read_from = [], set()
    for directory in directories:
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in names:
            where = os.path.realpath(os.path.join(directory, name))
            if where in read_from:
                continue
            read_from.add(where)
            record = call_record(where)
            if record is not None:
                found.append(record)
    return found


def call_record(directory):
    described, result = read(os.path.join(directory, "metadata.json")), read(os.path.join(directory, "result.json"))
    path = described.get("result_path")
    if not isinstance(path, str):
        return None
    return path, {"started": number(described.get("started")), "seconds": number(result.get("seconds")),
                  "dollars": number(result.get("cost_usd")), "complete": result.get("cost_complete") is True}


def calls_above(job):
    """The folders named model-calls above a job directory: where a run's settings usually keep them."""
    found, current = [], os.path.dirname(job)
    for _ in range(MAX_DEPTH):
        candidate = os.path.join(current, "model-calls")
        if os.path.isdir(candidate):
            found.append(candidate)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return found


def sessions(job, records):
    """Every session under the job's design/: its phase, its minutes, when it ran, what it cost and
    its answer. ``records``: the call records that may be this job's ([(result path, record)]);
    one is a session's when its result path ends as the session's does from the job directory on,
    so a job that was moved still finds them."""
    design = os.path.join(job, DESIGN)
    name = os.path.basename(job)
    by_tail = collections.defaultdict(list)
    for path, record in records:
        marker = "/" + name + "/"
        if marker in path.replace(os.sep, "/"):
            by_tail[path.replace(os.sep, "/").rsplit(marker, 1)[1]].append(record)
    found = []
    for base, directories, _ in os.walk(design):
        directories[:] = sorted(item for item in directories if item not in ("tree", "tree.git", "workspace"))
        if os.path.basename(base) != "runner":
            continue
        directories[:] = []
        relative = os.path.relpath(os.path.dirname(base), design).replace(os.sep, "/")
        top = relative.split("/", 1)[0]
        match = ROUND.match(top)
        if match is None and top not in REVIEWS:
            continue
        ran = read(os.path.join(base, "run.json"))
        mine = by_tail.get(DESIGN + "/" + relative + "/runner/result.json", [])
        own = call_record(os.path.join(base, "claude-session"))
        if own is not None:
            mine = [*mine, own[1]]
        seconds = number(ran.get("duration_seconds"))
        if seconds is None and mine:
            seconds = sum(record["seconds"] or 0.0 for record in mine)
        starts = [record["started"] for record in mine if record["started"] is not None]
        ends = [record["started"] + record["seconds"] for record in mine
                if record["started"] is not None and record["seconds"] is not None]
        dated = False
        if not starts:  # no record of the call: the session's files say when it was asked and when it ended
            asked, ended = modified(os.path.join(base, "request.json")), modified(os.path.join(base, "run.json"))
            if asked is not None and ended is not None and ended >= asked:
                starts, ends, dated = [asked], [ended], True
        costs = [record["dollars"] for record in mine if record["dollars"] is not None]
        found.append({
            "place": relative, "round": int(match.group(1)) if match else None, "phase": None if match else REVIEWS[top],
            "unit": relative.split("/")[1] if match and "/" in relative else None,
            "seconds": seconds, "start": min(starts) if starts else None, "end": max(ends) if ends else None,
            "dated": dated, "dollars": sum(costs) if costs else None,
            "dollars_complete": bool(mine) and all(record["complete"] for record in mine),
            "answer": read(os.path.join(base, "result.json"))})
    return found


def modified(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def phase_name(session, rounds):
    return session["phase"] if session["round"] is None else stage_name(session["round"], rounds)


def phases(found, rounds):
    """{phase: its sessions' count, minutes, elapsed minutes, dollars}, and the same for the loop
    after a veto: the designers of the round after the first review and the second review."""
    def totals(group):
        timed = [item for item in group if item["start"] is not None and item["end"] is not None]
        costs = [item["dollars"] for item in group if item["dollars"] is not None]
        return {"sessions": len(group),
                "session_minutes": round(sum(item["seconds"] or 0.0 for item in group) / 60.0, 2),
                # From the first start to the last end, only where every session says when it ran.
                "elapsed_minutes": round((max(item["end"] for item in timed) - min(item["start"] for item in timed)) / 60.0, 2)
                if group and len(timed) == len(group) else None,
                "dollars": round(sum(costs), 2) if costs else None,
                "sessions_with_dollars": len(costs),
                "dollars_complete": bool(group) and all(item["dollars"] is not None and item["dollars_complete"]
                                                        for item in group),
                "times_from_file_dates": any(item["dated"] for item in group)}
    by_phase = collections.defaultdict(list)
    for item in found:
        by_phase[phase_name(item, rounds)].append(item)
    loop = [item for item in found if (item["round"] or 0) > rounds or item["phase"] == REVIEWS["review-2"]]
    return {name: totals(group) for name, group in by_phase.items()}, totals(loop) if loop else None


def measure(job, records=(), rounds=ROUNDS, known=()):
    """What one job directory says of its design; every part is there for a job that says nothing of
    it. ``records``: the directories of call records given by hand (--calls), read with the ones that
    lie above the job. ``known``: the words a reviewer may name as a ground (reviewer_grounds). A job whose record or
    sessions hold something that cannot be read as what a design writes is counted as one that says
    nothing (``unreadable``): a record is data, and one odd record must not cost the other jobs' numbers."""
    try:
        return _measured(job, read(os.path.join(job, RECORD)), sessions(job, call_records([*records, *calls_above(job)])),
                         rounds, known)
    except (TypeError, ValueError, KeyError, AttributeError, IndexError):
        return {**_measured(job, {}, [], rounds, known), "unreadable": True}


def _measured(job, record, found, rounds, known):
    rejected = items(record.get("rejected"))
    accepted = items(record.get("accepted"))
    # A file is known by its path: an entry that names none as a text is no file that can be followed.
    pinned = {place(item) for item in [*items(record.get("pinned")), *(item for item in accepted if item.get("pinned"))]} - {None}
    kept = {place(item) for item in accepted} - pinned - {None}
    refusals = collections.Counter()
    for item in rejected:
        reasons = item.get("reasons")
        refusals[stage_name(item.get("round"), rounds),
                 code(reasons[0] if isinstance(reasons, list) and reasons else None)] += 1
    by_phase, loop = phases(found, rounds)
    # The verdicts the reviewers gave, by review: a veto of the record is laid to the review that gave it,
    # and to the ground its verdict names. A record without sessions has its vetoes and nothing more of them.
    said = {1: {}, 2: {}}
    for item in found:
        if item["phase"] in (REVIEWS["review"], REVIEWS["review-2"]):
            for verdict in items(item["answer"].get("verdicts")):
                if verdict.get("accept") is False and isinstance(verdict.get("path"), str):
                    said[1 if item["phase"] == REVIEWS["review"] else 2][verdict["path"]] = verdict
    again = [item for item in found if (item["round"] or 0) > rounds]
    asked = {re.sub(r"-b[1-9][0-9]*\Z", "", item["unit"] or "") for item in again}
    returned = {place(entry) for item in again for kind in FILE_KINDS for entry in items(item["answer"].get(kind))}
    seen, vetoes = collections.Counter(), []
    for item in rejected:
        reasons = item.get("reasons")
        path = place(item)
        if item.get("round") != "review" or not isinstance(reasons, list) or not reasons or reasons[0] != VETO:
            continue
        second = path in said[2] and (path not in said[1] or seen[path] > 0)
        seen[path] += 1
        verdict = said[2 if second else 1].get(path, {})
        ground = verdict.get("ground")
        # Only a word of the reviewer's own list is printed: a review takes any value there, and a
        # reviewer's own words, written as one word or not, are a reviewer's sentence.
        veto = {"review": 2 if second else 1,
                "ground": NO_GROUND if ground is None or ground == "" else
                ground if isinstance(ground, str) and ground in known else OTHER_GROUND,
                "path": path, "reason": reasons[1] if len(reasons) > 1 and isinstance(reasons[1], str) else ""}
        if not second:
            later = [code((other.get("reasons") or [None])[0]) for other in rejected if place(other) == path
                     and (type(other.get("round")) is int and other["round"] > rounds
                          or other.get("round") in ("final", "scope-2"))]
            # The leaf's directory is the leaf's name as the design writes it, and so is its session's.
            leaf = os.path.basename(os.path.dirname(path)) if isinstance(path, str) else ""
            veto["end"] = ("accepted after its correction" if path in kept and path in returned
                           else "accepted" if path in kept
                           else "kept as a pinned check" if path in pinned
                           else "not known: the job holds no session of its design" if not found
                           else "lost: its leaf was not asked again" if leaf not in asked
                           else "lost: its designer did not return it" if path not in returned
                           else "lost: vetoed again" if path in said[2]
                           else "lost: refused after its correction (" + later[0] + ")" if later
                           else "lost: not accepted at the end")
        vetoes.append(veto)
    # A leaf that got no designer is counted once for a cause: a job that designs in several calls records
    # the leaf again with each call that found it so.
    failures, counted = collections.Counter(), set()
    for item in items(record.get("runner_failures")):
        status, leaf = code(item.get("status")), item.get("capability")
        if status in NO_DESIGNER and isinstance(leaf, str):
            if (status, leaf) in counted:
                continue
            counted.add((status, leaf))
        failures[status] += 1
    written = collections.Counter(filter(None, (ecosystem_of(item.get("path")) for item in [*accepted, *rejected]
                                                if isinstance(item.get("path"), str))))
    leaves = record.get("leaves")
    return {"directory": job, "record": bool(record), "unreadable": False, "sessions": len(found),
            "leaves": len(leaves) if isinstance(leaves, list) else None,
            "accepted": len(kept), "pinned": len(pinned),
            "refusals": [{"stage": stage, "code": name, "files": count} for (stage, name), count in sorted(refusals.items())],
            "refused": len(rejected), "unrevised": len(items(record.get("unrevised"))) if "unrevised" in record else None,
            "phases": by_phase, "loop": loop, "vetoes": vetoes,
            "ecosystems": sorted(written),
            "no_designer": {status: count for status, count in sorted(failures.items()) if status in NO_DESIGNER},
            "no_design": dict.fromkeys(asked_nobody(job), 1),
            "runner_failures": {status: count for status, count in sorted(failures.items()) if status not in NO_DESIGNER}}


def together(jobs):
    """The numbers of ``jobs`` added up. Minutes that passed are added job by job: jobs do not run
    in one another's time."""
    refusals, failures, missing, written, nobody = (collections.Counter() for _ in range(5))
    by_phase, loop = {}, None

    def add(total, part):
        if total is None:
            return dict(part)
        both = all(item is not None for item in (total["elapsed_minutes"], part["elapsed_minutes"]))
        costs = [item for item in (total["dollars"], part["dollars"]) if item is not None]
        return {"sessions": total["sessions"] + part["sessions"],
                "session_minutes": round(total["session_minutes"] + part["session_minutes"], 2),
                "elapsed_minutes": round(total["elapsed_minutes"] + part["elapsed_minutes"], 2) if both else None,
                "dollars": round(sum(costs), 2) if costs else None,
                "sessions_with_dollars": total["sessions_with_dollars"] + part["sessions_with_dollars"],
                "dollars_complete": total["dollars_complete"] and part["dollars_complete"],
                "times_from_file_dates": total["times_from_file_dates"] or part["times_from_file_dates"]}
    for job in jobs:
        for row in job["refusals"]:
            refusals[row["stage"], row["code"]] += row["files"]
        for name, part in job["phases"].items():
            by_phase[name] = add(by_phase.get(name), part)
        if job["loop"] is not None:
            loop = add(loop, job["loop"])
        failures.update(job["runner_failures"])
        missing.update(job["no_designer"])
        nobody.update(job["no_design"])
        written.update(job["ecosystems"])
    unrevised = [job["unrevised"] for job in jobs if job["unrevised"] is not None]
    return {"jobs": len(jobs), "with_record": sum(job["record"] for job in jobs),
            "unreadable": sum(job["unreadable"] for job in jobs),
            "sessions": sum(job["sessions"] for job in jobs),
            "accepted": sum(job["accepted"] for job in jobs), "pinned": sum(job["pinned"] for job in jobs),
            "refusals": [{"stage": stage, "code": name, "files": count} for (stage, name), count in sorted(refusals.items())],
            "refused": sum(job["refused"] for job in jobs), "unrevised": sum(unrevised) if unrevised else None,
            "phases": by_phase, "loop": loop, "vetoes": [veto for job in jobs for veto in job["vetoes"]],
            "ecosystems": dict(sorted(written.items())), "no_designer": dict(sorted(missing.items())),
            "no_design": dict(sorted(nobody.items())),
            "runner_failures": dict(sorted(failures.items()))}


def public(measured, names=False, reasons=False, label=None):
    """``measured`` as it may be printed: a job by its number unless ``names``, a veto without its
    file and its reviewer's sentence unless ``reasons``."""
    shown = {key: value for key, value in measured.items() if key not in ("directory", "vetoes")}
    if label is not None:
        shown = {"job": measured["directory"] if names else label, **shown}
    grounds, ends = collections.Counter(), collections.Counter()
    for veto in measured["vetoes"]:
        grounds[veto["ground"]] += 1
        if "end" in veto:
            ends[veto["end"]] += 1
    shown["vetoes"] = {"first_review": sum(veto["review"] == 1 for veto in measured["vetoes"]),
                       "second_review": sum(veto["review"] == 2 for veto in measured["vetoes"]),
                       "by_ground": dict(sorted(grounds.items())), "first_review_files": dict(sorted(ends.items()))}
    if reasons:
        shown["vetoes"]["reasons"] = [{"review": veto["review"], "ground": veto["ground"], "path": veto["path"],
                                       "reason": veto["reason"][:MAX_REASON]} for veto in measured["vetoes"]]
    return shown


def _order(name):
    """Phases in the order a design runs them: its rounds, the review, the round after it, the second review."""
    match = re.match(r"round (\d+)", name)
    if match:
        return (2 if name.endswith(")") else 0, int(match.group(1)))
    return ({REVIEWS["review"]: 1, REVIEWS["review-2"]: 3}.get(name, 4), 0)


def _sessions_line(name, part):
    cost = "not recorded" if part["dollars"] is None else "%.2f" % part["dollars"] + (
        "" if part["sessions_with_dollars"] == part["sessions"] else
        " (of %d of the sessions)" % part["sessions_with_dollars"]) + ("" if part["dollars_complete"] else ", a lower bound")
    passed = "not known" if part["elapsed_minutes"] is None else "%.1f" % part["elapsed_minutes"] + (
        " (from file dates)" if part["times_from_file_dates"] else "")
    return "  %-28s sessions: %3d, their minutes: %7.1f, minutes passed: %s, dollars: %s" % (
        name, part["sessions"], part["session_minutes"], passed, cost)


def text(shown, title):
    lines = [title]
    if "jobs" in shown:
        lines.append("  %d job directories, %d with a record of designed tests, %d sessions of designers and reviewers"
                     % (shown["jobs"], shown["with_record"], shown["sessions"]))
        if shown["unreadable"]:
            lines.append("  %d of them hold something that could not be read as a design's: nothing of them is counted"
                         % shown["unreadable"])
    elif shown["unreadable"]:
        lines.append("  its record or its sessions hold something that could not be read as a design's: nothing is counted")
    elif not shown["record"]:
        lines.append("  no record of designed tests (" + RECORD + ")")
    lines.append("  files accepted: %d, kept as pinned checks: %d, refused: %d%s" % (
        shown["accepted"], shown["pinned"], shown["refused"],
        "" if shown["unrevised"] is None else " (%d of them no designer was asked to correct)" % shown["unrevised"]))
    if shown["refusals"]:
        lines.append("  refused files by stage and reason code:")
        lines += ["    %-28s %-40s %d" % (row["stage"], row["code"], row["files"]) for row in shown["refusals"]]
    if shown["phases"]:
        lines.append("  sessions by phase:")
        lines += ["  " + _sessions_line(name, shown["phases"][name]) for name in sorted(shown["phases"], key=_order)]
    if shown["loop"] is not None:
        lines.append("  the loop after a veto (the round after the first review, to the end of the second review):")
        lines.append("  " + _sessions_line("", shown["loop"]))
    vetoes = shown["vetoes"]
    lines.append("  vetoes: %d in the first review, %d in the second" % (vetoes["first_review"], vetoes["second_review"]))
    if vetoes["by_ground"]:
        lines.append("    by the ground the reviewer named: " + ", ".join(
            "%s %d" % pair for pair in vetoes["by_ground"].items()))
    lines += ["    %-55s %d" % pair for pair in vetoes["first_review_files"].items()]
    for veto in vetoes.get("reasons", []):
        lines.append("    review %d, %s, %s: %s" % (veto["review"], veto["ground"], veto["path"], " ".join(veto["reason"].split())))
    written = shown["ecosystems"]
    lines.append("  ecosystem of the designed files: " + (
        "no file with a source suffix" if not written else ", ".join(written) if not isinstance(written, dict)
        else ", ".join("%s (%d jobs)" % pair for pair in written.items())))
    if shown["no_designer"]:
        lines.append("  leaves that got no designer:")
        lines += ["    %-28s %3d  %s" % (status, count, NO_DESIGNER[status]) for status, count in shown["no_designer"].items()]
    if shown["runner_failures"]:
        lines.append("  other runner failures of leaves: " + ", ".join("%s %d" % pair for pair in shown["runner_failures"].items()))
    if shown["no_design"]:
        lines.append("  design steps that asked nobody (jobs):" if "jobs" in shown else "  a design step of it asked nobody:")
        lines += ["    %-28s %3d  %s" % (name, count, NO_DESIGN[name]) for name, count in shown["no_design"].items()]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", metavar="JOB_OR_FOLDER", help="a job directory, or a folder that holds some")
    parser.add_argument("--calls", action="append", default=[], metavar="DIR",
                        help="a directory of the Claude runner's call records (its record_dir); may be given again")
    parser.add_argument("--rounds", type=int, default=None, metavar="N",
                        help="the rounds a design asks before its first review (default: the code's own)")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    parser.add_argument("--names", action="store_true", help="name each job by its directory, not by a number")
    parser.add_argument("--reasons", action="store_true", help="print the reviewers' sentences of the vetoes, with their files")
    options = parser.parse_args(argv)
    rounds = options.rounds if options.rounds and options.rounds > 0 else default_rounds()
    known = reviewer_grounds()
    jobs = [measure(job, options.calls, rounds, known) for job in job_directories(options.paths)]
    total = public(together(jobs), options.names, options.reasons)
    each = [public(job, options.names, options.reasons, "job %d" % index) for index, job in enumerate(jobs, 1)]
    if options.json:
        print(json.dumps({"schema_version": 1, "rounds": rounds, "total": total, "jobs": each}, indent=2))
        return 0
    print(text(total, "All jobs"))
    if len(each) > 1:
        for shown in each:
            print()
            print(text(shown, shown["job"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
