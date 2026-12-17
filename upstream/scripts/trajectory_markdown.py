#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A nanolize trajectory (the JSON that ``nanolize trajectory record`` writes) rebuilt from a trajectory that was
written as Markdown.

    python scripts/trajectory_markdown.py build RUN.md RUN.json [--label TEXT]

``nanolize trajectory record`` reads a run's state. Of some runs only a trajectory written as Markdown is left
(their state stayed on the machine that ran them): its tables of events, operations, model sessions, author calls
and comparisons. This script turns such a document into a trajectory, so that the trajectory page shows the run
beside recorded ones: ``nanolize trajectory site RUN.json OTHER.json --output page.html``.

It reads the Markdown as the run page's replay does (run_page_trajectory.read) and puts the journal it rebuilds
through the recorder's own reading of a journal (trajectory._steps, _visits, _totals), so a step of a rebuilt
trajectory has the shape of a recorded one. What a Markdown trajectory does not say stays out, and the document
says so in its ``limitations`` and its ``recorder`` (``rebuilt``):

- a call has no parameters, result or records; a round has the tools it chose and no reason;
- a session has its role, its time and its tokens; a candidate how it was saved and which comparisons ran on it;
- the function graph has the leaves the document names, under one root, and the checks its comparisons name as
  failing (``truncated``): the capabilities' tree, and the checks that never failed, are not in the document;
- nothing was sampled while the run went.

The job shown is the newest main job of the run and, with it, the draft job of its pair.
"""
import argparse
import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_page_trajectory as markdown  # noqa: E402
from nanolize import trajectory  # noqa: E402

# What the documents call who ran a session, and the role a trajectory names for it. A trial call (the job's
# runners are tried with one small call each before anything is prepared) is no work of the job's.
ROLES = (("试调", "runner_trial"), ("测试设计者", "test_designer"), ("测试评审者", "test_reviewer"), ("作者", "author"),
         ("controller", "controller"))
REBUILT = ("Rebuilt from a trajectory written as Markdown, not recorded from the run's state: calls have no parameters or "
           "records, and the function graph holds the leaves and the failing checks the document names.")


def _role(named):
    return next((role for word, role in ROLES if word in named), "other")


def _part(run, job, t, empty, graphed):
    """The parts of a trajectory that are one job's, at ``t`` seconds after the run's origin."""
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    course = run["courses"][job["label"]]
    ops, _ = course
    journal, ids = markdown._journal(run, job, course, t)
    record = markdown._public(run, job, course, t)
    partner = next((other for other in run["jobs"].values() if other["pair"] == job["pair"] and other["role"] != job["role"]), None)
    config = {"job_id": job["id"], "mode": "rewrite", "branch": record["branch"],
              "strategy": {"name": "controller", "owner_attends": False,
                           **({"parallel": {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True}} if run["parallel"] else {})},
              **({"pair": {"role": job["role"], "partner_job_id": partner["id"]}} if partner else {})}
    status = record["status"]
    steps = trajectory._steps(empty, config, journal, status, "owner")
    catalog = trajectory._catalog()
    calls = [step for step in steps if step["kind"] == "call"]
    begun = {step.get("started_at"): step for step in calls}
    # Model sessions: who ran when and what it used. A controller's belongs to its round, another's to the call
    # that ran for the longest part of its time (trajectory._call_of, as for a recorded run).
    sessions = []
    designed = {(entry["start"], entry["end"]): entry for op in ops if op["tool"] == "design_leaf_tests" for entry in op["sessions"]}
    authors = {row["start"]: row for row in run["authors"] if row["job"] == job["label"]}
    leaves = {leaf["id"] for leaf in run["leaves"]}
    for row in run["sessions"]:
        if row["job"] != job["label"] and not (row["job"] == "–" and job["role"] == "main"):
            continue
        if row["start"] > t:
            continue
        role, ended = _role(row["role"]), row["end"] if row["end"] is not None and row["end"] <= t else None
        item = {"id": "s%d" % (len(sessions) + 1), "role": role, "started_at": iso(row["start"]),
                "seconds": float(ended - row["start"]) if ended is not None else None, "ended_at": iso(ended) if ended is not None else None,
                "status": "completed" if ended is not None else "running", "exit_code": None,
                "tokens": {"total": row["tokens"]} if isinstance(row.get("tokens"), (int, float)) else {},
                "turns": None, "model": None, "effort": None, "sandbox": None, "cost_usd": None, "where": row["place"], "step": None}
        if role == "controller" and row["place"].startswith("controller/"):
            number = row["place"].split("/")[1].lstrip("0")
            item["step"] = "round-" + number if any(step["id"] == "round-" + number for step in steps) else None
        elif role != "runner_trial":
            item["step"] = trajectory._call_of([step for step in calls if step.get("started_at")], item)  # a call that waits its turn has no time
        leaf = designed.get((row["start"], row["end"]))
        named = [value.strip() for value in str((authors.get(row["start"]) or {}).get("about") or "").split("、")]
        if role == "test_designer" and leaf and leaf["leaf"] in leaves:
            item.update(capabilities=[leaf["leaf"]], round=leaf["round"], **({"batch": leaf["batch"]} if leaf.get("batch", 1) > 1 else {}))
        elif role == "author" and named and all(value in leaves for value in named):
            item["capabilities"] = named
        sessions.append(item)
    by_step = {}
    for item in sessions:
        if item["step"]:
            by_step.setdefault(item["step"], []).append(item["id"])
    for step in steps:
        if step["id"] in by_step:
            step["sessions"] = by_step[step["id"]]
    # Candidates, each saved by a call, and the comparisons the document lists for this job.
    compared = [row for row in run["compares"] if row["job"] == job["label"] and row["end"] is not None and row["end"] <= t]
    delivered = status in {"succeeded", "completed_with_gaps", "delivered_with_failures"}
    candidates = []
    for step in calls:
        for reference in step.get("artifacts") or []:
            if reference.get("kind") == "candidate":
                candidates.append({"id": reference["id"], "step": step["id"], "saved_at": step.get("ended_at") or step.get("started_at"),
                                   "made": {"by": "author", "mode": None, "restored_from": None}, "current": False, "selected": False,
                                   "delivered": False, "comparisons": [], "accepted": None})
    # A candidate a comparison names and no call of this job saved (one the draft job wrote, taken over): it is listed
    # too, without the call that saved it.
    for row in compared:
        if row["candidate"] and row["candidate"] not in {item["id"] for item in candidates}:
            candidates.append({"id": row["candidate"], "step": None, "saved_at": None, "made": {"by": None, "mode": None, "restored_from": None},
                               "current": False, "selected": False, "delivered": False, "comparisons": [], "accepted": None})
    number = lambda item: int(item["id"].rsplit("-", 1)[-1]) if item["id"].rsplit("-", 1)[-1].isdigit() else 0
    candidates.sort(key=number)
    by_id = {row["id"]: row for row in candidates}
    total = run["checks"] if isinstance(run.get("checks"), int) else None
    comparisons = []
    for row in compared:
        step = begun.get(iso(row["start"]))
        not_passed = (row.get("failed") or 0) + (row.get("unrun") or 0)
        whole = total if row["scope"] == "full" and total is not None else None
        failing = [{"name": item["check"], "status": "failed", "capabilities": [item["leaf"]] if item.get("leaf") else []}
                   for item in run["failures"].get((job["label"], row["record"]), []) if isinstance(item, dict) and item.get("check")]
        comparisons.append({"id": row["record"], "step": step["id"] if step else None, "at": iso(row["start"]),
                            "seconds": float(row["end"] - row["start"]), "candidate": row["candidate"], "outcome": row["result"],
                            "scope": row["scope"], "status": row["result"],
                            "checks": {"total": whole, "passed": whole - not_passed if whole is not None else None, "not_passed": not_passed},
                            **({"not_passed": failing} if failing else {})})
        if row["candidate"] in by_id:
            by_id[row["candidate"]]["comparisons"].append(row["record"])
            if row["scope"] == "full":
                by_id[row["candidate"]]["accepted"] = row["result"] == "checks_passed"
    if candidates:
        candidates[-1]["current"] = True
        chosen = next((row for row in reversed(candidates) if row["accepted"]), candidates[-1]) if delivered else None
        if chosen:
            chosen.update(selected=True, delivered=True)
    events = [{"time": event["time"], "phase": event["phase"], "message": event["message"], **({"codes": event["codes"]} if event.get("codes") else {})}
              for event in record["events"]]
    created = iso(job["items"][0]["t"])
    part_job = {"job_id": job["id"], "status": status, "phase": record["phase"], "strategy": "controller", "mode": "rewrite",
                "branch": record["branch"], "base_commit": None, "created_at": created,
                "ended_at": events[-1]["time"] if status in trajectory.ENDED and events else None,
                **({"pair": config["pair"]} if partner else {}),
                **{key: record[key] for key in ("error", "pause") if record.get(key)},
                "settings": trajectory._settings(config), "result": record.get("result"), "progress": {}}
    # The document's last row may be a call that was still running when it was written; a job that ended ended it.
    for step in calls:
        if step["status"] == "running" and part_job["ended_at"]:
            step.update(status="ok", outcome=status, ended_at=part_job["ended_at"], tone="good" if status == "succeeded" else "warn",
                        seconds=trajectory._between(step["started_at"], part_job["ended_at"]))
    part = {"job": part_job, "steps": steps, "visits": trajectory._visits(steps, catalog), "sessions": sessions, "candidates": candidates,
            "comparisons": comparisons, "events": events, "owner": {"questions": [], "flagged_checks": [], "unknowns": []},
            "totals": trajectory._totals(part_job, steps, sessions, candidates, comparisons, {}, {}), "samples": []}
    if graphed:
        shown = markdown.graph(run, record, markdown._progress(run, job, course, ids, t), job["label"], t)
        if shown and shown.get("nodes"):
            ended = lambda tool: [iso(op["end"]) for op in ops if op["tool"] == tool and op["status"] == "ok" and op["end"] is not None and op["end"] <= t]
            full = [row for row in compared if row["scope"] == "full"]
            rounds = [{**item, "at": iso(full[position]["end"]) if position < len(full) else None,
                       "candidate": full[position]["candidate"] if position < len(full) else None}
                      for position, item in enumerate(shown.get("rounds") or [])]
            captures, design = ended("capture_baseline"), (ended("design_leaf_tests") or [None])[-1]
            part["graph"] = {"nodes": shown["nodes"], "checks": [{**check, "designed": False} for check in shown.get("checks") or []],
                             "rounds": rounds, "truncated": True, "provisional": False,
                             "planned_at": next(iter(ended("create_workspace")), None) or created, "baselined_at": next(iter(captures), None),
                             "designed_at": design, "rebaselined_at": next((at for at in captures if design and at > design), None),
                             "sealed_at": next(iter(ended("seal_contract")), None), "history": [], "scopes": {}}
    return part


def document(path, label=None):
    """The trajectory of the run that the Markdown at ``path`` describes."""
    run = markdown.load(path)
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    t = run["last"]
    mains = [job for job in run["jobs"].values() if job["role"] == "main"]
    if not mains:
        raise ValueError("%s names no main job" % path)
    job = mains[-1]
    partner = next((other for other in run["jobs"].values() if other["role"] == "draft" and other["pair"] == job["pair"]), None)
    stages, hosted = markdown._hosted(run, t)
    if not run["hosted"]:  # a run that was given its graph and its selection: its first stages were done when its job began
        stages = {name: {"status": "done", "updated_at": iso(job["items"][0]["t"])} for name in stages}
    with tempfile.TemporaryDirectory() as empty:  # the recorder reads a call's records in the job's folder: there are none
        main = _part(run, job, t, Path(empty), True)
        draft = _part(run, partner, t, Path(empty), False) if partner and partner["items"][0]["t"] <= t else None
    said = lambda key: str(run["info"].get(key) or "").replace("`", "").strip()
    earlier = len(mains) - 1
    recorded = iso(t)
    return {
        "kind": trajectory.KIND, "schema_version": trajectory.SCHEMA_VERSION,
        "label": label if label is not None else run.get("title"), "project": run["project"],
        "recorder": {"nanolize": said("nanolize 代码") or None, "recorded_at": recorded, "first_recorded_at": recorded, "snapshots": 1,
                     "detail": "owner", "complete": main["job"]["status"] in trajectory.ENDED, "rebuilt": "markdown"},
        "run": {"run_id": None, "project": run["project"], "created_at": iso(0), "language": "en",
                "stages": {name: {key: value for key, value in stage.items() if key in ("status", "summary", "updated_at", "metrics", "steps")}
                           for name, stage in stages.items()},
                "events": [{key: event.get(key) for key in ("time", "stage", "status", "message")} for event in hosted]},
        **main, **({"draft": draft} if draft else {}),
        "catalog": trajectory._catalog(),
        "sources": {"trajectory written as Markdown": Path(path).name,
                    **({"earlier jobs of the run": "%d pair(s) before the one shown, not rebuilt" % earlier} if earlier else {})},
        "limitations": [*trajectory.LIMITATIONS, REBUILT],
    }


def build(source, output, label=None):
    """Write the trajectory rebuilt from ``source`` at ``output``; what was written, in a few numbers."""
    found = document(source, label)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(found, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    shown = found.get("graph") or {}
    return {"output": str(output), "project": found["project"], "job": found["job"]["job_id"], "status": found["job"]["status"],
            "steps": len(found["steps"]), "sessions": len(found["sessions"]), "candidates": len(found["candidates"]),
            "comparisons": len(found["comparisons"]), "capabilities": len(shown.get("nodes") or []), "checks": len(shown.get("checks") or []),
            "draft": bool(found.get("draft"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild a nanolize trajectory from a trajectory written as Markdown.")
    action = parser.add_subparsers(dest="action", required=True)
    made = action.add_parser("build", help="Write the trajectory (JSON) of the run a Markdown trajectory describes")
    made.add_argument("source")
    made.add_argument("output")
    made.add_argument("--label", help="A name for the run on the page (default: the document's title)")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output, args.label), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
