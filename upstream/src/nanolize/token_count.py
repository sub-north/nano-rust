# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize count-tokens``: what the files of a directory count, for whoever has only the directory.

A job measures a candidate against its original (code_size.measure_code_size): what the original
left out and the candidate still holds unchanged (its tests, documents, launcher settings) is
free, and every other file counts, whatever its name. An author's workspace holds only what its
author wrote, so there every file counts. ``count`` measures a directory that way, with the job's
own measurement and an original that leaves nothing out: the same pinned tokenizer, each file's
text on its own, the files summed. It reads the files and runs nothing of them, and it needs no
job, no saved state and no network (the tokenizer's vocabulary ships with nanolize).

Left out is what a job never takes from an authoring workspace or never measures in a candidate:
Git's and nanolize's own files (.git, .nanolize-rewrite, nanolize-report-mapping.json at the top),
caches and environments, the directories nanolize never inspects (repository.SKIP_DIRS: build,
dist, vendor, ...) and symbolic links, which a job refuses in generated output.

The measurement of the integrated candidate stays the one that decides. There the verifier's own
files stand at their paths (tests and their configuration, license notices, carried files: an
author's file at one of them is not used and does not count), which this command cannot know.
Those of the verifier's files that are source or configuration count in a candidate with the
author's (an unchanged .gitignore, a settings file a check reads), so the size target of a whole
candidate is not the target of a workspace: a job writes what they count into the workspace's
notice of the verifier's paths (rewrite.verifier_notice), and the target this command prints
beside a workspace's count is the candidate's less that number.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import prompts
from .code_size import TOKENIZER, measure_code_size
from .repository import MAX_FILES, MAX_TOTAL_BYTES, is_skipped_dir
from .rewrite import CONTROL, REPORT_MAPPING, VERIFIER_FILES

# The original of a candidate whose every file is new: nothing of it is left out, so nothing is free.
NOTHING_FREE = {"schema_version": 1, "metric": "tokens", "tokenizer": TOKENIZER, "inventory": {}, "excluded_files": {},
                "source_tokens": 0, "configuration_tokens": 0, "total_tokens": 0, "complete": True, "warnings": []}
LISTED = 40  # files a printed count names, largest first; --json has every one


def _notes():
    """What every count says beside its numbers: how it counted, and which measurement decides. From
    the prompt catalog, read when a count is made (an author reads these in its workspace)."""
    return [prompts.render("author.token_count.note.counted", library=TOKENIZER["library"],
                           version=TOKENIZER["version"], encoding=TOKENIZER["encoding"]),
            prompts.text("author.token_count.note.decides")]


def _files(root):
    """The files below ``root`` that count and what is left out (a directory ends in a slash), each
    sorted, and a warning for every directory that could not be listed."""
    names, left_out, warnings = [], [], []

    def unlisted(error):
        warnings.append("Cannot enumerate directory: " + str(error.filename) + ": " + type(error).__name__)

    for directory, directories, files in os.walk(root, onerror=unlisted):
        base = Path(directory)
        kept = []
        for name in directories:
            if is_skipped_dir(name) or (base / name).is_symlink():
                left_out.append((base / name).relative_to(root).as_posix() + "/")
            else:
                kept.append(name)
        directories[:] = kept
        for name in files:
            path = base / name
            relative = path.relative_to(root).as_posix()
            # A snapshot skips a file named like a directory it skips too (repository.collect_snapshot).
            if is_skipped_dir(name) or relative == REPORT_MAPPING or path.is_symlink() or not path.is_file():
                left_out.append(relative)
            else:
                names.append(relative)
    return sorted(names), sorted(left_out), warnings


def _target(root):
    """The size target the contract of an authoring workspace at ``root`` names, or None: {"tokens",
    "percent", "original_tokens"}. It is advisory there, and nothing here depends on it.

    That target is the whole candidate's. Where the workspace's notice of the verifier's paths says
    what the verifier's own files count in every candidate (rewrite.verifier_notice: ``size``), the
    target also has ``verifier_tokens``, that number, and ``workspace_tokens``, what is left of the
    target for the files of this workspace: the number a count of the workspace is compared with.
    Where those files count as much as the target or more, nothing is left, and there is no
    ``workspace_tokens``: no size of the workspace meets the target."""
    try:
        budget = json.loads((root / CONTROL / "contract.json").read_text(encoding="utf-8"))["source_budget"]
        found = {"tokens": budget["target_tokens"], "percent": budget["target_percent"],
                 "original_tokens": budget["baseline_tokens"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    whole = all(type(found[key]) is int and found[key] >= 0 for key in ("tokens", "original_tokens"))
    if not whole or type(found["percent"]) not in (int, float):
        return None
    try:
        held = json.loads((root / CONTROL / VERIFIER_FILES).read_text(encoding="utf-8"))["size"]["tokens"]
    except (OSError, ValueError, KeyError, TypeError):
        held = None
    if type(held) is int and held > 0:
        # Nothing is left for a workspace where the verifier's files count as much as the whole target:
        # then no workspace target is named, least of all one of 0.
        found.update(verifier_tokens=held, **({"workspace_tokens": found["tokens"] - held} if held < found["tokens"] else {}))
    return found


def count(path):
    """Count the source and configuration tokens of the directory or the one file at ``path``.

    ``files`` holds every counted file with its category (source by its suffix, else configuration),
    tokens, lines and bytes; ``unmeasured`` the files that are no text or changed while they were
    read (a candidate holding a file that is no text has no complete size, and neither has this
    count: ``complete`` is false, ``warnings`` say why and the totals are what could be counted);
    ``left_out`` what was not looked at (see the module). In an authoring workspace ``target`` is
    the contract's size target, with what is left of it for the workspace where the verifier's own
    files count in a candidate (_target). Nothing is written and nothing is run."""
    given = Path(path).expanduser()
    if not given.is_dir() and not given.is_file():
        raise ValueError("No file or directory to count: " + str(path))
    given = given.resolve(strict=True)
    root = given if given.is_dir() else given.parent
    names, left_out, warnings = _files(root) if given.is_dir() else ([given.name], [], [])
    if len(names) > MAX_FILES or sum((root / name).stat().st_size for name in names) > MAX_TOTAL_BYTES:
        raise ValueError("%s holds more than a job measures (%d files, %d bytes); name a directory inside it"
                         % (given, MAX_FILES, MAX_TOTAL_BYTES))
    files = {}
    for name in names:
        data = (root / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    measured = measure_code_size(root, original=NOTHING_FREE, snapshot={
        "root": str(root), "files": files, "warnings": warnings, "complete": not warnings})
    target = _target(root) if given.is_dir() else None
    return {"schema_version": 1, "operation": "count_tokens", "path": str(given),
            "total_tokens": measured["total_tokens"], "source_tokens": measured["source_tokens"],
            "configuration_tokens": measured["configuration_tokens"], "complete": measured["complete"],
            **({"target": target} if target else {}),
            "files": {name: {key: entry[key] for key in ("category", "tokens", "lines", "bytes")}
                      for name, entry in measured["inventory"].items()},
            "unmeasured": sorted(measured["excluded_files"]), "left_out": left_out, "warnings": measured["warnings"],
            "tokenizer": measured["tokenizer"], "notes": _notes()}


def render(result):
    """A count as lines of plain text: the totals, the target where a contract names one, the files
    by size, then what was left out and why a count is not complete."""
    files = sorted(result["files"].items(), key=lambda item: (-item[1]["tokens"], item[0]))
    lines = ["%d tokens in %d file%s of %s: source %d, configuration %d%s" % (
        result["total_tokens"], len(files), "" if len(files) == 1 else "s", result["path"], result["source_tokens"],
        result["configuration_tokens"], "" if result["complete"] else " " + prompts.text("author.token_count.subtotal"))]
    target = result.get("target")
    if target:
        # Compared on one basis: the workspace's count with what the target leaves for the workspace.
        over = result["total_tokens"] - target.get("workspace_tokens", target["tokens"])
        apart = "%d above it" % over if over > 0 else "%d below it" % -over if over else "at it"
        whole = {"tokens": "%d" % target["tokens"], "percent": format(target["percent"], "g"),
                 "original_tokens": "%d" % target["original_tokens"]}
        held = prompts.render("author.token_count.target.candidate", verifier_tokens="%d" % target["verifier_tokens"],
                              **whole) if "verifier_tokens" in target else None
        lines.append(
            held + prompts.render("author.token_count.target.workspace",
                                  workspace_tokens="%d" % target["workspace_tokens"], apart=apart)
            if "workspace_tokens" in target else
            held + prompts.text("author.token_count.target.unmeetable") if held else
            prompts.render("author.token_count.target", apart=apart, **whole))
    width = len(str(files[0][1]["tokens"])) if files else 1
    lines += ["%*d  %s%s" % (width, entry["tokens"], name, "" if entry["category"] == "source" else "  (configuration)")
              for name, entry in files[:LISTED]]
    if len(files) > LISTED:
        lines.append("%*s  %d more files with %d tokens (--json lists them)" % (
            width, "...", len(files) - LISTED, sum(entry["tokens"] for _, entry in files[LISTED:])))
    if result["left_out"]:
        lines.append(prompts.text("author.token_count.left_out") + " " + ", ".join(result["left_out"][:LISTED])
                     + (" and %d more" % (len(result["left_out"]) - LISTED) if len(result["left_out"]) > LISTED else ""))
    return "\n".join(lines + ["Warning: " + text for text in result["warnings"]] + ["Note: " + note for note in result["notes"]])
