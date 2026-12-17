# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reviewer's report: the one file a reviewer writes, taken by the job and handed on checked.

A controller job may call the owner's author as a reviewer (run_agent and run_workspace_agents
with role reviewer): the session reads the drafts against the contract and the knowledge and
changes no generated file. What it found used to reach nobody. A file among the drafts gets the
call rejected, the session's last message goes to the owner's private runner log, and the
call's result held a status and the counts of changed files, so the controller's next round
could not tell a reviewer that found three defects from one that found none.

The report has one place: ``.nanolize-rewrite/review.json`` in the reviewer's workspace. That
directory is private for the handling of drafts (rewrite._private_name), so the file is no
generated file and does not make the reviewer one that changed files; and it is none of the
workspace's frozen inputs (rewrite.is_control_input). Its form is one JSON object:

    {"summary": text,
     "findings": [{"capabilities": [ids of the contract], "path": a file of the drafts or null,
                   "statement": text}]}

The job removes what stands in that place before a reviewer starts (clear), so that a report is
always this call's, and takes the file when the reviewer has ended (take): the file is read
and removed in one step, whatever becomes of the call.

A reviewer is an author's session, and what a controller reads reaches the next author through
its instructions. So the report is checked where it enters the job:

- The file is opened as what it is, never through a link, in a control directory that is opened
  the same way; it is an ordinary file of at most MAX_BYTES and strict JSON (records.loads_strict).
- Every text becomes one line without control characters or terminal escapes, the job's
  directory and the original checkout are named ``<private>`` and any other absolute path
  ``<path>`` (execution._owner_text), and it is cut to its limit (SUMMARY, STATEMENT). Two
  things that function leaves, since an owner's own record needs neither, are done before it
  (_text): the control characters above U+007F go (U+009B opens an escape as ``ESC [`` does)
  and so do the characters of the format category (Cf: no width, another direction); other
  characters without width, a variation selector for one, stay. And a path that leads into
  the job's directory or the original is named ``<private>`` however it is spelled and
  whatever stands before it (_hide).
- A finding names only capabilities the job selected and only a file that is among the
  drafts; other ids are dropped and another path becomes null. A draft's path is handed on
  as it is, unless its name is no valid text or holds a control character (_named).
- A text with a code fence makes the whole report invalid. A reviewer may quote the drafts,
  and a controller never reads code: it works from contracts and results. The fence
  is looked for in the text as it was written and as it is handed on: taking an escape or
  an unseen character out can put three marks together that did not stand together.

The result of the call says which of three things happened (``status``): ``reported`` with the
summary and at most FINDINGS findings (``findings_total`` counts all of them; the artifact the
result names holds every one for the owner, since no tool of a controller reads an artifact,
and the reviewer's prompt says how many are handed on), ``missing`` when the reviewer left no
file, which is what a controller could not tell before, and ``invalid`` with a short reason
when the file is not a report in this form. An invalid or missing report does not change what
the call counts as.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import unicodedata

from . import execution as ex
from . import records, rewrite

NAME = "review.json"  # in a workspace's control directory
PLACE = rewrite.CONTROL + "/" + NAME  # as a prompt names it
MAX_BYTES = 64 * 1024
SUMMARY, STATEMENT, FINDINGS = 1000, 500, 30  # characters of the summary and of a statement; findings in a result
_FENCES = ("```", "~~~")
_SLASHED = re.compile(r"/[^\s'\"<>|,;:()\[\]{}]*")  # from a slash on, what a path may hold (execution._ABSOLUTE_PATH)


def _control(authoring):
    """The control directory of the workspace ``authoring``, opened as itself: a link in its place
    is refused (OSError), so nothing is read or removed outside the workspace."""
    root = os.open(authoring, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return os.open(rewrite.CONTROL, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
    finally:
        os.close(root)


def _remove(control):
    """Remove what has the report's name in the opened control directory: a file or a link as
    itself, a directory with what it holds (no link in it is followed)."""
    try:
        os.unlink(NAME, dir_fd=control)
    except FileNotFoundError:
        pass
    except OSError:  # a directory
        shutil.rmtree(NAME, dir_fd=control, ignore_errors=True)


def clear(authoring):
    """Before a reviewer starts: remove what an earlier call left in the report's place."""
    try:
        control = _control(authoring)
    except OSError:
        return  # no control directory to look in: take says so
    try:
        _remove(control)
    finally:
        os.close(control)


def _read(control):
    """``(bytes, None)`` for the report file in the opened control directory, ``(None, None)`` when
    there is none and ``(None, reason)`` for anything else that has its name."""
    try:
        opened = os.open(NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=control)
    except FileNotFoundError:
        return None, None
    except OSError:
        return None, "the file is a link or cannot be opened"
    try:
        status = os.fstat(opened)
        if not stat.S_ISREG(status.st_mode):
            return None, "it is not an ordinary file"
        data = b""
        while len(data) <= MAX_BYTES:
            more = os.read(opened, MAX_BYTES + 1 - len(data))
            if not more:
                break
            data += more
    except OSError:
        return None, "the file cannot be read"
    finally:
        os.close(opened)
    if len(data) > MAX_BYTES:
        return None, "the file is larger than " + str(MAX_BYTES // 1024) + " KiB"
    return data, None


def _hide(config, text):
    """``text`` with every path that leads into the job's directory or the original checkout named
    ``<private>``. execution._hide_private replaces the two paths as the job writes them; here a
    path counts by where it leads: with ``/./``, ``//`` or ``..`` in it, under the real place
    behind a link in the job's own path, and also right behind a dash or a word character,
    where no rule takes a slash for the start of a path. Read as text: no path is looked up."""
    private = {spelled for path in (config["job_dir"], config["root"])
               for spelled in (os.path.normpath(str(path)), os.path.realpath(str(path)))}
    # By its text alone and the longest first, as execution._hide_private replaces the plain spelling:
    # a mark right behind the directory (the end of a sentence) does not keep it from being named.
    private = sorted(private, key=len, reverse=True)

    def named(match):
        normal = os.path.normpath("/" + match.group(0).lstrip("/"))
        for root in private:
            if normal.startswith(root):
                return "<private>" + normal[len(root):]
        return match.group(0)

    return _SLASHED.sub(named, text)


def _text(config, value):
    """``value`` as one line the controller may read ("" for none), not yet cut to its limit."""
    # A lone surrogate (JSON can escape one) is no text any record can hold.
    text = value.encode("utf-8", "replace").decode("utf-8")
    # U+009B is ESC [ in one character: written out, the sequence it opens goes as any escape does.
    text = "".join(" " if "\x80" <= char <= "\x9f" else "" if unicodedata.category(char) == "Cf" else char
                   for char in text.replace("\x9b", "\x1b["))
    return ex._owner_text(config, _hide(config, text), limit=None) or ""


def _fenced(*texts):
    return any(fence in text for text in texts for fence in _FENCES)


def _named(path, drafts):
    """``path`` when it is the relative path of one of the drafts, as the job lists them, and a name
    a record can hold as it is: valid text (a lone surrogate stands for bytes that are no UTF-8)
    without a control character. Else None. Nothing else is done to a name: that the file is
    among the drafts is the check, and a name is no prose (cleaned as a text is, ``[slug]/page.tsx``
    and ``c++/main.cpp`` were taken for paths of the machine and their findings lost the file)."""
    if path in drafts and not any(unicodedata.category(char) in ("Cc", "Cs") for char in path):
        return path
    return None


def _checked(config, value, selected, drafts):
    """The report ``value`` in its checked form, or the reason it is none (a string)."""
    if not isinstance(value, dict):
        return "it is not one JSON object"
    summary, findings = value.get("summary"), value.get("findings")
    if not isinstance(summary, str):
        return "summary is not a text"
    if not isinstance(findings, list):
        return "findings is not a list"
    checked = []
    for number, finding in enumerate(findings, 1):
        where = "finding " + str(number)
        if not isinstance(finding, dict) or not isinstance(finding.get("statement"), str):
            return where + " is not an object with a statement"
        named, path = finding.get("capabilities"), finding.get("path")
        if named is not None and not (isinstance(named, list) and all(isinstance(item, str) for item in named)):
            return where + ": capabilities is not a list of ids"
        if path is not None and not isinstance(path, str):
            return where + ": path is not a text or null"
        statement = _text(config, finding["statement"])
        if _fenced(finding["statement"], statement):
            return where + " holds a code block; a statement is a sentence, not code"
        if statement:
            checked.append({"capabilities": [item for item in dict.fromkeys(named or []) if item in selected],
                            "path": _named(path, drafts), "statement": statement[:STATEMENT]})
    cleaned = _text(config, summary)
    if _fenced(summary, cleaned):
        return "summary holds a code block; a summary is sentences, not code"
    return {"summary": cleaned[:SUMMARY], "findings": checked}


def take(config, authoring, selected, drafts):
    """Take the report a reviewer left in the workspace ``authoring``: ``(result, record)``.

    ``result`` is what the call's result says of it (``status`` reported, missing or invalid; see
    the module docstring) and ``record`` the whole checked report for the job's ledger, None unless
    one was reported. ``selected`` holds the ids of the job's selected capabilities and ``drafts``
    the relative paths of the generated files the call leaves. The file is removed."""
    try:
        control = _control(authoring)
    except OSError:
        return {"status": "invalid", "reason": "the workspace's control directory cannot be opened"}, None
    try:
        data, problem = _read(control)
        _remove(control)
    finally:
        os.close(control)
    if data is None:
        return ({"status": "invalid", "reason": problem} if problem else {"status": "missing"}), None
    try:
        report = _checked(config, records.loads_strict(data), set(selected), set(drafts))
    except ValueError:
        report = "the file is not JSON"
    if isinstance(report, str):
        return {"status": "invalid", "reason": report}, None
    record = {"status": "reported", **report}
    return {**record, "findings": report["findings"][:FINDINGS], "findings_total": len(report["findings"])}, record
