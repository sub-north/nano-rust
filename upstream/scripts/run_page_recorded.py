#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A run replayed from the views its live page really showed, added to a page of replayed runs.

    python scripts/run_page_recorded.py add PAGE.html --frames FRAMES --state-root STATE --id tqdm-3 \\
        --title "..." --title-zh "..." [--note "..."] [--note-zh "..."]

``FRAMES`` is a folder of frames saved while the run went: numbered folders, each with ``api_run.json`` (what the
page's ``/api/run`` answered then) and, where the graph was read, ``api_graph.json``. A browser that keeps the
run page open and saves both whenever they change makes such a folder; the frames of the run of 2026-11-24 on
tqdm were saved so.

The frames hold the views of the day the run went. A replay shows the run page of today, so each view's flow is
made again by today's model (run_flow.build) from the job's journal as it stood at the view's moment: the lines
of ``operations.jsonl`` up to that time. Everything else of a view (the job's public record, its progress, the
host agent's stages) is the recorded one: no file says what those were at an earlier moment. The check that
this changes nothing but what the model itself changed since is ``rebuilt`` (see its test).

What a view holds of the machine it ran on (the address of the review's own page) is taken out. The frames hold
no path: the run page shows none.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_page_demo as demo  # noqa: E402

ENDED = {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled", "draft_ready"}
ABOUT = [
    ["A run marked recorded is made of the views its live page received while it ran, saved by a browser that kept the page open. "
     "Each view's flow is made again by the page's model of today from the job's journal as it stood at that moment; the job's own record "
     "and its progress are the recorded ones.",
     "标着“录制”的运行，由它的实时页面在运行期间收到的视图组成，是一个一直开着页面的浏览器保存下来的。每个视图的流程由今天的页面模型"
     "按当时的作业日志重新生成；作业自己的记录和进度是当时录下的。"],
]


def _seconds(value):
    try:
        return datetime.fromisoformat(value).timestamp() if isinstance(value, str) and value else None
    except ValueError:
        return None


def journal_at(journal, moment):
    """The lines of a job's journal that were written by ``moment`` (seconds since the epoch), in their order.

    A call's start line is written when it begins and its own line when it ends (its start and how long it took
    say when); a round's line and a worker's launch carry their time. A start line names the process that ran the
    call, by which a reader tells a call that still runs from one whose worker died: that process is gone now, and
    at ``moment`` the call ran, so the name is left out, as in a journal read while the job goes."""
    kept = []
    for entry in journal:
        if entry.get("kind") == "start":
            at = _seconds((entry.get("op") or {}).get("started_at"))
        elif entry.get("kind") == "op" and entry.get("started_at"):
            at = (_seconds(entry["started_at"]) or 0) + (entry.get("duration_seconds") or 0)
        else:
            at = _seconds(entry.get("time"))
        if at is not None and at <= moment + 0.5:
            kept.append({**entry, "process": None} if entry.get("kind") == "start" else entry)
    return kept


def rebuilt(view, journal, config, unattended=False):
    """``view`` (what /api/run answered at a moment) with its flow made by today's model from the journal as it
    stood then, and without what it holds of the machine."""
    from nanolize import run_flow
    view = json.loads(json.dumps(view))
    if isinstance(view.get("review"), dict):
        view["review"]["url"] = "http://127.0.0.1:0"
        if unattended:
            view["review"]["unattended"] = True
    moment = _seconds(view.get("updated_at"))
    lines = journal_at(journal, moment) if view.get("job") and moment is not None else None
    view["flow"] = run_flow.build(view, lines, config if view.get("job") else None)
    return view


def frames(directory):
    """The saved frames under ``directory``, oldest first: [(view, graph or None)]."""
    found = []
    for folder in sorted(Path(directory).iterdir()):
        try:
            view = json.loads((folder / "api_run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            graph = json.loads((folder / "api_graph.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            graph = None
        found.append((view, graph))
    return found


def recording(saved, journal, config, unattended=False):
    """What the player takes of a run: its frames, each a view that shows something the one before did not, and
    the function graph where it changed. Two seconds of the replay are a minute of the run."""
    kept, graphs, seen, version, first = [], [], None, None, None
    for view, graph in saved:
        job = view.get("job") or {}
        shown = json.dumps([view.get("stages"), job.get("status"), job.get("phase"), job.get("step_progress"),
                            len((view.get("flow") or {}).get("steps") or []), (view.get("flow") or {}).get("focus")], sort_keys=True)
        if shown != seen:
            seen = shown
            moment = _seconds(view.get("updated_at")) or 0.0
            first = moment if first is None else first
            kept.append({"at": round((moment - first) / 30, 1), "view": rebuilt(view, journal, config, unattended)})
        # The graph is read apart from the view and may change under a view that stays (its last state comes a
        # moment after the job's end): the newest graph of a frame is the one the frame shows.
        if graph and graph.get("version") != version and kept:
            version = graph.get("version")
            if graphs and graphs[-1]["frame"] == len(kept):
                graphs.pop()
            graphs.append({"frame": len(kept), "graph": graph})
    return {"frames": kept, "graphs": graphs}


def add(page, scenario):
    """Put ``scenario`` into the page of replayed runs at ``page`` (in the place of one with its id, else last),
    written again with the assets as they are now."""
    page = Path(page)
    held = json.loads(demo.DATA.search(page.read_text(encoding="utf-8")).group(1))
    others = [item for item in held["scenarios"] if item["id"] != scenario["id"]]
    position = next((index for index, item in enumerate(held["scenarios"]) if item["id"] == scenario["id"]), len(others))
    scenarios = [*others[:position], scenario, *others[position:]]
    about = [*(held.get("about") or []), *[pair for pair in ABOUT if pair not in (held.get("about") or [])]]
    title = (held.get("title") or "").replace(", rebuilt from their trajectories", "") or None
    html = demo.render(scenarios, held["catalog"], title, about)
    page.write_text(html, encoding="utf-8")
    return {"output": str(page), "bytes": len(html.encode()), "scenarios": [item["id"] for item in scenarios]}


def scenario(identifier, title, title_zh, note, note_zh, data):
    """A recorded run for the player; ``recorded`` tells it from a run rebuilt from a trajectory's tables."""
    return {"id": identifier, "title": title, "title_zh": title_zh, "note": note, "note_zh": note_zh, "recorded": True,
            "data": demo.pack(data)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_subparsers(dest="action", required=True)
    added = action.add_parser("add", help="Add a run's saved frames to a page of replayed runs")
    added.add_argument("page")
    added.add_argument("--frames", required=True, help="The folder of saved frames")
    added.add_argument("--state-root", required=True, help="The run's state directory (its job's journal is read; nothing is written)")
    added.add_argument("--id", required=True)
    added.add_argument("--title", required=True)
    added.add_argument("--title-zh", required=True)
    added.add_argument("--note", default="")
    added.add_argument("--note-zh", default="")
    args = parser.parse_args(argv)
    saved = frames(args.frames)
    jobs = [view["job"]["job_id"] for view, _ in saved if view.get("job")]
    if not jobs:
        raise SystemExit("No frame of %s holds a job" % args.frames)
    state = Path(args.state_root)
    job_dir = state / "jobs" / "jobs" / jobs[-1]
    journal = [json.loads(line) for line in (job_dir / "operations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    config = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    review = next((view["review"]["review_id"] for view, _ in reversed(saved) if isinstance(view.get("review"), dict)), None)
    try:
        receipt = json.loads((state / "reviews" / str(review) / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        receipt = {}
    data = recording(saved, journal, config, receipt.get("unattended") is True)
    # The page reads the graph only while a stage that shows it is open, and a run ends on the stage that shows
    # none: the frames' last graph is from before the end. The graph the run ended with is read from its records.
    last = saved[-1][0]
    if (last.get("job") or {}).get("status") in ENDED and last.get("run_id"):
        from nanolize import run_dashboard
        final = run_dashboard.function_graph(state, last["run_id"])
        if final and final.get("available") and (not data["graphs"] or data["graphs"][-1]["graph"].get("version") != final.get("version")):
            if data["graphs"] and data["graphs"][-1]["frame"] == len(data["frames"]):
                data["graphs"].pop()
            data["graphs"].append({"frame": len(data["frames"]), "graph": final})
    count = len(data["frames"])
    note = (args.note + " " if args.note else "") + "Recorded: %d views its live page received while it ran." % count
    note_zh = (args.note_zh if args.note_zh else "") + "录制：运行期间它的实时页面收到的 %d 个视图。" % count
    print(json.dumps({**add(args.page, scenario(args.id, args.title, args.title_zh, note, note_zh, data)), "frames": count,
                      "graphs": len(data["graphs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
