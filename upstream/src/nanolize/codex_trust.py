# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remove the Codex trust entries that nanolize job runners leave behind.

``codex exec --cd DIR`` writes ``[projects."DIR"]`` with ``trust_level = "trusted"`` into
``$CODEX_HOME/config.toml`` (default ``~/.codex``) on every run, so each job's authoring
directory stays listed after its job ends and after ``nanolize reset`` deletes it. Only
such one-key tables for job authoring directories (``<state>/jobs/jobs/<job id>/authoring``, and each
implementation workspace's ``.../implementation-workspaces/<workspace id>/authoring``) and for
the temporary workspaces of a runner trial (``.../nanolize-runner-trial-<random>/<runner>/workspace``,
see runner_trial) are removed, together with the blank line Codex put before each; every other
byte stays.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import threading
import tomllib

from .records import write_bytes

AUTHORING = re.compile(r"/jobs/jobs/[0-9a-f]{32}/(implementation-workspaces/workspace-[0-9a-f]{12}/)?authoring\Z"
                       r"|/nanolize-runner-trial-[^/]+/(author|controller|check_validation)/workspace\Z")
_REWRITE = threading.Lock()  # parallel workspace authors clean up concurrently in one process


def _trusted(lines, index):
    """The directory of a ``[projects."DIR"]`` table at ``index`` whose only key is ``trust_level``."""
    if not lines[index].startswith("[projects.") or index + 1 == len(lines):
        return None
    following = next((line for line in lines[index + 2:] if line.strip()), "[")
    if not following.lstrip().startswith("["):
        return None  # the table holds more lines
    try:
        table = tomllib.loads(lines[index] + lines[index + 1])
    except tomllib.TOMLDecodeError:
        return None
    projects = table.get("projects")
    if len(table) != 1 or not isinstance(projects, dict) or len(projects) != 1:
        return None
    (directory, value), = projects.items()
    return directory if isinstance(value, dict) and list(value) == ["trust_level"] else None


def _strip(text, within):
    lines, kept, removed = text.splitlines(keepends=True), [], []
    index = 0
    while index < len(lines):
        directory = _trusted(lines, index)
        if (directory and AUTHORING.search(directory)
                and (within is None or any(Path(directory).is_relative_to(root) for root in within))):
            if kept and not kept[-1].strip():
                kept.pop()  # the blank line Codex wrote before the table
            removed.append(directory)
            index += 2
        else:
            kept.append(lines[index])
            index += 1
    return "".join(kept), removed


def forget_job_trust(within=None, *, dry_run=False):
    """Remove job authoring trust entries: all of them, or those inside the ``within`` paths.

    Returns the directories removed (or, with ``dry_run``, those that would be). A missing or
    unreadable config is left as it is.
    """
    if within is not None:  # Codex may record the path as given or resolved
        within = [path for root in within for path in (Path(root).absolute(), Path(root).resolve())]
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        with _REWRITE:  # one read-modify-write at a time, so no cleanup drops another's removals
            path = (home / "config.toml").resolve(strict=True)  # a linked config keeps its link
            text = path.read_bytes().decode("utf-8")
            cleaned, removed = _strip(text, within)
            if not removed or dry_run:
                return removed
            mode = stat.S_IMODE(path.stat().st_mode)
            write_bytes(path, cleaned.encode("utf-8"))
            os.chmod(path, mode)
    except (OSError, UnicodeError):
        return []
    return removed
