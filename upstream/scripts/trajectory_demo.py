#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The page of example runs of the trajectory page (docs/trajectory-demo.html).

    python scripts/trajectory_demo.py build [--output PAGE] SOURCE[::LABEL] ...
    python scripts/trajectory_demo.py refresh [--check] [PAGE]

A SOURCE is a trajectory recorded by ``nanolize trajectory record`` (.json), or a trajectory written as Markdown
(.md), which is rebuilt first (trajectory_markdown.document: its page says "rebuilt from a Markdown trajectory").
``::LABEL`` names the run on the page. ``refresh`` writes the page again with the trajectory page's style and
scripts as they are now and the runs it holds: run it after changing an asset the trajectory page uses
(trajectory.*, run-graph.js, run-dashboard.js, the graph's styles in run-dashboard.css); a test fails until then.

The page is the trajectory page itself, unchanged: one file, nothing loaded and nothing sent. It holds the runs
with owner detail (what agents wrote, the names of checks and tests), so only runs of public projects belong in it.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nanolize import trajectory, trajectory_site  # noqa: E402

PAGE = ROOT / "docs" / "trajectory-demo.html"
TITLE = "nanolize trajectory · example runs"


def load(source):
    """The trajectory ``source`` names, with the label it gives after ``::``."""
    path, _, label = str(source).partition("::")
    if path.endswith(".md"):
        import trajectory_markdown
        return trajectory_markdown.document(path, label or None)
    document = trajectory.load(path)
    return {**document, "label": label} if label else document


def build(output, sources, title=TITLE, language="en"):
    documents = [load(source) for source in sources]
    result = trajectory_site.build(documents, output, title=title, language=language)
    return {"output": result["output"], "bytes": result["bytes"],
            "runs": [[item["project"], item["label"], item["status"], item["detail"]] for item in result["trajectories"]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_subparsers(dest="action", required=True)
    made = action.add_parser("build", help="Write the page of the runs named")
    made.add_argument("sources", nargs="+")
    made.add_argument("--output", default=str(PAGE))
    made.add_argument("--title", default=TITLE)
    again = action.add_parser("refresh", help="Write the page again with the assets as they are now")
    again.add_argument("page", nargs="?", default=str(PAGE))
    again.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "build":
        print(json.dumps(build(args.output, args.sources, args.title), ensure_ascii=False))
        return 0
    result = trajectory_site.refresh(args.page, args.check)
    print(json.dumps(result))
    return 1 if args.check and result["changed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
