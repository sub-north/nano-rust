# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize trajectory``: record what a run did as one structured file, and make a page of it.

    nanolize trajectory record --state-root STATE [--run-id ID | --job-id ID] --output RUN.json [--follow]
    nanolize trajectory record --job-dir JOB_DIR --output RUN.json
    nanolize trajectory site RUN.json [OTHER.json ...] --output RUN.html
    nanolize trajectory show RUN.json

``record`` reads a run's saved records and writes nothing but its output file; it starts no agent
and runs no check. ``site`` reads trajectories and writes one HTML file. Neither needs the job to
have ended.
"""
from __future__ import annotations

import json
import sys


def add_parser(sub):
    from .trajectory import DETAILS

    parser = sub.add_parser("trajectory", help="Record what a run did as one structured file, or make a page of such files; "
                                               "reads saved records only")
    action = parser.add_subparsers(dest="trajectory_action", required=True)
    record = action.add_parser("record", help="Write a run's trajectory: its steps, rounds, calls, model sessions, "
                                              "candidates, comparisons and events, from its saved records")
    record.add_argument("--state-root", help="The run's state directory; with no --run-id or --job-id, its newest run")
    record.add_argument("--run-id", help="A run page's run in the state directory")
    record.add_argument("--job-id", help="A job in the state directory")
    record.add_argument("--job-dir", help="A job directory (also a fork's), instead of --state-root")
    record.add_argument("--output", required=True, help="The trajectory file (JSON). An earlier trajectory of the same "
                                                        "run in it is continued: its events are kept")
    record.add_argument("--site", help="Also write the page of this trajectory at this path (HTML)")
    record.add_argument("--follow", action="store_true",
                        help="Record again every --interval seconds until the job has ended, so that no event is lost "
                             "(a job's public record keeps its newest hundred)")
    record.add_argument("--interval", type=float, default=5.0, help="Seconds between two recordings with --follow (default 5)")
    record.add_argument("--max-seconds", type=float, help="With --follow: stop after this long whatever the job does "
                                                           "(a job that waits for its owner has not ended)")
    record.add_argument("--call-records", action="append", default=[], metavar="DIR",
                        help="A directory with the Claude Code adapters' records of the job's calls (their record_dir), "
                             "for what each session cost; those the job's runner settings name are read without it")
    record.add_argument("--label", help="A name for this run in the trajectory and its page")
    record.add_argument("--detail", choices=DETAILS, default="owner",
                        help="owner (default): with the text agents wrote and the names of files and checks; "
                             "public: of the owner's records ids, enums, counts and times, and the words of the "
                             "run's public records as written (among them the job's events and what the host agent "
                             "reported), which can name files of the project: read a public trajectory before you share it")
    record.add_argument("--json", action="store_true")
    site = action.add_parser("site", help="Write one HTML page for one or more trajectories; it needs no server")
    site.add_argument("trajectories", nargs="*", help="Trajectory files, in the order the page lists them. None: a page "
                      "that holds no run and opens a trajectory file chosen in the browser")
    site.add_argument("--output", required=True, help="The page (HTML)")
    site.add_argument("--title", help="The page's title (default: the projects' names)")
    language = site.add_mutually_exclusive_group()
    language.add_argument("--cn", action="store_const", const="zh-CN", dest="language", help="A Chinese page (zh-CN)")
    language.add_argument("--en", action="store_const", const="en", dest="language",
                          help="An English page (default: the language of the run page)")
    site.add_argument("--json", action="store_true")
    show = action.add_parser("show", help="Print a saved trajectory in a few lines")
    show.add_argument("trajectory")
    show.add_argument("--json", action="store_true", help="Print its totals and sources as JSON")


OWNER_PAGE = "It holds owner detail (what agents wrote, names of files and checks): look before publishing it."
PUBLIC_PAGE = ("It holds public detail: the words of the run's public records as they were written (among them the job's "
               "events and what the host agent reported), which can name files of the project or the scheduler's partitions. "
               "Read it before you share it.")


def _page_said(result, owner=True):
    """The one line to print after a page was written, or None. ``result``: what trajectory_site.build
    answered, {} where no page was written.

    A page that holds a trajectory of owner detail gets the warning of that (``owner``: ``site`` says
    it; ``record --site`` never did, since its owner asked for that detail a line before). A page
    whose trajectories are all of public detail is not free of words either: it holds those of the
    run's public records, which is said so that it is read before it is shared. A page of no
    trajectory holds nothing to say."""
    details = {item.get("detail") for item in result.get("trajectories") or []}
    if "owner" in details:
        return OWNER_PAGE if owner else None
    return PUBLIC_PAGE if "public" in details else None


def _answer(document, output, page=None):
    job = document.get("job") or {}
    return {"schema_version": 1, "operation": "trajectory_record", "output": str(output),
            "project": document.get("project"), "job_id": job.get("job_id"), "status": job.get("status"),
            "complete": document["recorder"]["complete"], "snapshots": document["recorder"]["snapshots"],
            "detail": document["recorder"]["detail"], "steps": len(document["steps"]),
            "sessions": len(document["sessions"]), "events": len(document["events"]),
            "sources": document["sources"], **({"site": page} if page else {})}


def run(args):
    """Do what was asked; the exit status."""
    from . import trajectory, trajectory_site

    if args.trajectory_action == "record":
        if args.job_dir is None and args.state_root is None:
            raise ValueError("Name the run: --state-root (with --run-id or --job-id) or --job-dir")
        if args.max_seconds is not None and (not args.follow or args.max_seconds <= 0):
            raise ValueError("--max-seconds is a positive number of seconds, and goes with --follow")
        page, last = {}, []

        def written(document):
            if args.site:
                page.update(trajectory_site.build([document], args.site))
            job = document.get("job") or {}
            now = (len(document["steps"]), len(document["events"]), job.get("status"))
            if args.follow and not args.json and [now] != last:  # one line for each recording that found something new
                last[:] = [now]
                print(str(now[0]) + " steps, " + str(now[1]) + " events, job " + str(now[2] or "not submitted"),
                      file=sys.stderr, flush=True)
        try:
            document = trajectory.record_to(
                args.output, follow=args.follow, interval=args.interval, limit=args.max_seconds, said=written, job_dir=args.job_dir,
                state_root=args.state_root, run_id=args.run_id, job_id=args.job_id, call_records=tuple(args.call_records),
                label=args.label, detail=args.detail)
        except KeyboardInterrupt:
            print("Stopped; the file holds the last recording.", file=sys.stderr)
            if _page_said(page, owner=False):  # a recording that was followed and stopped wrote its page too
                print(_page_said(page, owner=False), file=sys.stderr)
            return 130
        if args.json:
            print(json.dumps(_answer(document, args.output, page or None), ensure_ascii=False, indent=2))
        else:
            print(trajectory.summary(document))
            print("Written: " + str(args.output) + (" and " + str(args.site) if args.site else ""))
            if _page_said(page, owner=False):
                print(_page_said(page, owner=False))
        return 0
    if args.trajectory_action == "site":
        result = trajectory_site.build(args.trajectories, args.output, title=args.title, language=args.language)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print("Written: " + result["output"] + " (" + format(result["bytes"], ",") + " bytes, "
                  + str(len(result["trajectories"])) + " trajectories)")
            if _page_said(result):
                print(_page_said(result))
        return 0
    document = trajectory.load(args.trajectory)
    if args.json:
        print(json.dumps({"schema_version": 1, "operation": "trajectory_show", "project": document.get("project"),
                          "label": document.get("label"), "recorder": document["recorder"], "job": {
                              key: (document.get("job") or {}).get(key) for key in ("job_id", "status", "phase", "strategy")},
                          "totals": document.get("totals"), "sources": document.get("sources")}, ensure_ascii=False, indent=2))
    else:
        print(trajectory.summary(document))
    return 0
