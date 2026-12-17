# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A page for trajectories: one HTML file that shows what a run did, and needs no server.

``build`` writes the page from one or more trajectories (nanolize.trajectory): the page's own
markup, style and script (assets/trajectory.*) with the trajectories as data inside it. The file
opens from a disk, an archive or a static host, loads nothing from a network and sends nothing
anywhere. With several trajectories the page starts with a table that sets them side by side.

The page shows what the trajectories hold and adds nothing to them: a page built from ``owner``
trajectories shows the reasons and instructions an agent wrote and the names of files and checks,
so publish of those only what the owner chose to show. A page built from ``public`` trajectories
still holds the words of the run's public records as they were written (among them the job's
events and what the host agent reported), which can name files of the project: read it before it
is shared.
"""
from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

from . import trajectory

LANGUAGES = ("en", "zh-CN")
ASSETS = ("trajectory.html", "trajectory.css", "trajectory.js")
THEME = ("theme-assets.css", "theme.css")  # the fonts and the sky as data URLs, then the colors and type every page names
MARK_STYLE, MARK_DATA, MARK_SCRIPT = "/*__STYLE__*/", "/*__DATA__*/null", "/*__SCRIPT__*/"
# The function graph is drawn by the run page's own panel: its script, the script whose words it shares, and its
# styles, which stand in the run page's stylesheet between these two comments.
MARK_DASHBOARD, MARK_GRAPH = "/*__DASHBOARD__*/", "/*__GRAPH__*/"
GRAPH_STYLE = ("/* Function graph (run-graph.js)", "/* A table of the stage's detail")


def graph_style():
    """The function graph's styles, from the run page's stylesheet (they use the theme's colors, as both pages do)."""
    sheet = _asset("run-dashboard.css")
    start, end = (sheet.find(mark) for mark in GRAPH_STYLE)
    if start < 0 or end < start:
        raise ValueError("The run page's stylesheet no longer holds the function graph's styles where they were")
    return sheet[start:end]


def _asset(name):
    return resources.files("nanolize").joinpath("assets", name).read_text(encoding="utf-8")


def _json(value):
    """``value`` as JSON that may stand in a script element: no character that ends the element or
    starts a comment, and none a script reads as a line end."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render(documents, *, title=None, language=None):
    """The page as text, for the trajectories ``documents`` (in the order given)."""
    documents = list(documents)
    for document in documents:
        if not isinstance(document, dict) or document.get("kind") != trajectory.KIND:
            raise ValueError("Not a nanolize trajectory")
    if language is None:
        language = next((run["language"] for run in (document.get("run") for document in documents)
                         if isinstance(run, dict) and run.get("language") in LANGUAGES), "en")
    if language not in LANGUAGES:
        raise ValueError("language is one of: " + ", ".join(LANGUAGES))
    if title is not None and (not isinstance(title, str) or not title.strip() or len(title) > 200):
        raise ValueError("title is a text of at most 200 characters")
    page, style, script = (_asset(name) for name in ASSETS)
    data = {"schema_version": 1, "title": title, "language": language, "trajectories": documents}
    for mark in (MARK_STYLE, MARK_DATA, MARK_SCRIPT, MARK_DASHBOARD, MARK_GRAPH):
        if page.count(mark) != 1:
            raise ValueError("The page template does not hold " + mark + " exactly once")
    inline = lambda text: text.replace("</script", "<\\/script")
    style = "".join(_asset(name) for name in THEME) + style + "\n" + graph_style()
    shown = title or " · ".join(dict.fromkeys(str(document.get("project") or "run") for document in documents))
    page = page.replace("{{LANG}}", language).replace("{{TITLE}}", _escape((shown + " · " if shown else "") + "nanolize trajectory"))
    return (page.replace(MARK_STYLE, style.replace("</style", "<\\/style"))
            .replace(MARK_DATA, _json(data)).replace(MARK_DASHBOARD, inline(_asset("run-dashboard.js")))
            .replace(MARK_GRAPH, inline(_asset("run-graph.js"))).replace(MARK_SCRIPT, inline(script)))


def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


DATA = re.compile(r'<script type="application/json" id="trajectory-data">(.*?)</script>', re.S)


def held(page):
    """What a page made here holds: {"title", "language", "trajectories"}. ``page``: its text."""
    found = DATA.search(page)
    if not found:
        raise ValueError("No trajectory page: it holds no trajectory data")
    return json.loads(found.group(1))


def refresh(path, check=False):
    """Write the page at ``path`` again with the page's style and scripts as they are now and the trajectories
    it holds (a page kept beside the code goes stale when they change); with ``check``, only say whether it
    would change."""
    path = Path(path)
    current = path.read_text(encoding="utf-8")
    data = held(current)
    html = render(data["trajectories"], title=data.get("title"), language=data.get("language"))
    if html != current and not check:
        path.write_text(html, encoding="utf-8")
    return {"output": str(path), "changed": html != current, "trajectories": len(data["trajectories"])}


def build(sources, output, *, title=None, language=None):
    """Write the page for ``sources`` (trajectory documents, or paths of saved ones) at ``output``.
    Returns what was written: the path, its size, and each trajectory's project, job and status."""
    documents = [source if isinstance(source, dict) else trajectory.load(source) for source in sources]
    html = render(documents, title=title, language=language)
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(output)
    return {"schema_version": 1, "operation": "trajectory_site", "output": str(output), "bytes": len(html.encode("utf-8")),
            "trajectories": [{"project": document.get("project"), "label": document.get("label"),
                              "job_id": (document.get("job") or {}).get("job_id"),
                              "status": (document.get("job") or {}).get("status"),
                              "detail": document["recorder"]["detail"]} for document in documents]}
