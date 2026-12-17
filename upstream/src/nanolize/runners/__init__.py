# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runner adapters that ship with nanolize, each for one coding agent's command line.

A job calls its author, its controller and the roles that answer with one JSON object through
commands the owner names (runner_argv). The modules here are such commands for Claude Code
(``claude_author``, ``claude_controller``, ``claude_role``), for Antigravity CLI
(``agy_author``, ``agy_controller``, ``agy_role``) and for Pi (``pi_author``,
``pi_controller``, ``pi_role``), each run as
``python -P -m nanolize.runners.<name> --settings FILE ...``. nanolize never chooses one by itself.

This module holds only what the rest of nanolize needs to know about such a command without
running it: which module a Python command starts (started_module) and that an adapter must be
started so that it does not import from its working directory (require_safe_start); and what an
author's adapter and the harness read the same way: which of the original files a call was lent
its session's commands and reading tools named (named_references).
"""
from __future__ import annotations

from pathlib import PurePath
import re

REFERENCE = ".nanolize-rewrite/reference"  # in an author's workspace: the original files its call is lent (source_reference)
REFERENCE_OPENED = "nanolize.reference"    # the event in which an author's adapter says how many of them its session opened
_PATH_GOES_ON = re.compile(r"[\w.~-]")      # after a path: a character that makes it the path of another file


def lent_references(workspace):
    """The files an author's call was lent, by their paths in the original, as the index beside them
    in ``workspace`` names them (REFERENCE + ".json"); [] for a call that was lent none."""
    from pathlib import Path
    from .. import records
    files = records.read_object(Path(workspace) / (REFERENCE + ".json"), {}).get("files")
    return [name for name in files if isinstance(name, str)] if isinstance(files, list) else []


# What a session's shell command says of the lent files (named_references).
_CONTROL = tuple(REFERENCE.split("/"))       # the parts of the lent directory's path in the workspace
_ENDS = re.compile(r"&&|\|\||;|(?<![>&|])&(?![>&\d])")   # where a pipeline of one line ends (2>&1 ends none)
_WORD = re.compile(r"[^\s'\"`()<>;|&:]+")    # a word of a command or of a script's line: quotes and brackets end it
_SHELL = re.compile(r"\s*(?:\S*/)?(?:ba|z|da|k)?sh\s+-[a-z]*c\s+")   # a shell that is handed the command line (codex's events)
_HERE = re.compile(r"(?<!<)<<-?\s*[\"'\\]?([A-Za-z_]\w*)")          # a here-document and the word that ends it
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
_PATTERN = re.compile(r"[*?\[]")
_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")
_BEFORE = frozenset(("if", "elif", "then", "else", "do", "!", "{", "time", "command", "exec", "builtin", "nohup", "sudo"))
# Commands that say which files there are, how large they are or where one is, and show nothing of what a
# file holds. A cd is one of them: it reads nothing, and moves where the names after it are looked up.
LISTING = frozenset(("ls", "ll", "dir", "tree", "find", "wc", "du", "stat", "test", "[", "[[", "cd", "pushd", "echo",
                     "printf", "realpath", "readlink", "basename", "dirname"))
_FIND_RUNS = ("-exec", "-execdir", "-ok", "-okdir")   # after these a find runs a command on each file
_HANDS_ON = frozenset(("xargs", "parallel"))          # gives the names it reads to the command it is told
_HANDS_ON_VALUE = frozenset(("-I", "-n", "-P", "-L", "-d", "-s", "-E", "-a", "-j"))
_MOVES = frozenset(("cd", "pushd"))


def _parts(base, path):
    """``path`` followed from ``base`` (a tuple of names), "." and ".." taken as a shell takes them;
    None where it leaves the top ``base`` is counted from."""
    parts = list(base)
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(part)
    return tuple(parts)


def _place(word, directory):
    """Where in the lent directory ``word`` points, as the names from its top (() is the directory
    itself), or None for a word that points nowhere in it. A word that spells the directory
    (REFERENCE, whatever stands before it) points there from any working directory; another one is
    a path from ``directory``: the session's working directory as the parts of its path in the
    workspace, None where that is not known."""
    at = word.find(REFERENCE)
    while at >= 0:
        after, before = word[at + len(REFERENCE):at + len(REFERENCE) + 1], word[at - 1:at] if at else ""
        if after in ("", "/") and not (before and _PATH_GOES_ON.match(before)):
            return _parts((), word[at + len(REFERENCE):])
        at = word.find(REFERENCE, at + 1)
    if directory is None or word[:1] in ("/", "~", "$", ""):
        return None
    parts = _parts(directory, word)
    return parts[len(_CONTROL):] if parts is not None and parts[:len(_CONTROL)] == _CONTROL else None


def _moved(directory, target):
    """The working directory after ``cd target`` from ``directory``, as _place takes it. An absolute
    path that names the workspace's control directory is followed from there; any other absolute
    path is taken for the workspace: no name is looked up in the lent directory from either unless
    it spells that directory. Home, a variable and "-" are not known."""
    if target is None or target[:1] in ("~", "$", "-"):
        return None
    place = _place(target, None)
    if place is not None:
        return _CONTROL + place
    if target.startswith("/"):
        names = [part for part in target.split("/") if part]
        if _CONTROL[0] in names:
            return _parts((), "/".join(names[len(names) - 1 - names[::-1].index(_CONTROL[0]):]))
        return ()
    return _parts(directory, target) if directory is not None else None


def _command(words):
    """The index of the command's name among the ``words`` of a simple command: after its
    assignments and the shell's words that stand before a command; None where there is none."""
    for index, word in enumerate(words):
        if word not in _BEFORE and not _ASSIGNMENT.match(word):
            return index
    return None


def _lists(words):
    """Whether the simple command of ``words`` only lists or sizes files (LISTING). A find that runs
    a command on each file, and a command that hands names on (xargs), is what that command is."""
    at = _command(words)
    if at is None:
        return False  # assignments alone: a name kept for a use to come
    name, rest = PurePath(words[at]).name, words[at + 1:]
    if name == "find":
        runs = [index for index, word in enumerate(rest) if word in _FIND_RUNS]
        return _lists(rest[runs[0] + 1:]) if runs else True
    if name in _HANDS_ON:
        index = 0
        while index < len(rest) and rest[index].startswith("-"):
            index += 2 if rest[index] in _HANDS_ON_VALUE else 1
        return _lists(rest[index:]) if index < len(rest) else True
    return name in LISTING


def _takes_names(words):
    """Whether a later command of a pipeline reads the files whose names an earlier one printed."""
    at = _command(words)
    return bool(words) and (words[0] == "while" or at is not None and PurePath(words[at]).name in _HANDS_ON
                            and not _lists(words))


def _written_out(word):
    """``word`` with its braces written out as a shell does ({a,b}.py: a.py and b.py), at most 64 words."""
    done, left = [], [word]
    while left and len(done) + len(left) <= 64:
        item = left.pop()
        braces = _BRACES.search(item)
        if braces is None:
            done.append(item)
        else:
            left.extend(item[:braces.start()] + choice + item[braces.end():] for choice in braces.group(1).split(","))
    return done + left


def _add(place, files, found):
    """Add to ``found`` the lent ``files`` at ``place`` (_place) or under it; a name of ``place``
    may be a pattern, which matches within one name as a shell's does, and from ``**`` on every
    file counts."""
    if "**" in place:
        place = place[:place.index("**")]
    from fnmatch import fnmatchcase
    for name in files:
        parts = name.split("/")
        if name not in found and len(place) <= len(parts) and all(
                fnmatchcase(part, wanted) if _PATTERN.search(wanted) else part == wanted
                for part, wanted in zip(parts, place)):
            found.add(name)


def _words(text):
    return [word.rstrip(",") for word in _WORD.findall(text) if word.rstrip(",")]


def _line(line, directory, files, found):
    """Add to ``found`` what one line of a command names, read from the working directory
    ``directory`` (_place); returns the working directory after it."""
    for pipeline in _ENDS.split(line):
        stages = [_words(stage) for stage in pipeline.split("|")]
        for index, words in enumerate(stages):
            handed = any(_takes_names(later) for later in stages[index + 1:])
            # A command substitution is a command of its own inside the one it is written into.
            commands = [[]]
            for word in words:
                if word == "$":
                    commands.append([])
                else:
                    commands[-1].append(word)
            outer = _lists(commands[0])
            for number, inner in enumerate(commands):
                reads = handed or not _lists(inner) or number > 0 and not outer
                for word in inner if reads else ():
                    for spelled in _written_out(word):
                        place = _place(spelled, directory)
                        if place is not None:
                            _add(place, files, found)
            at = _command(commands[0])
            if at is not None and PurePath(commands[0][at]).name in _MOVES:
                targets = [word for word in commands[0][at + 1:] if not word.startswith("-") or word == "-"]
                directory = _moved(directory, targets[0] if targets else None)
            elif at is not None and commands[0][at] == "popd":
                directory = None
    return directory


def named_references(text, files, found, where=None, *, command=True):
    """Add to ``found`` the lent files (``files``: their paths in the original) that ``text`` names
    to something that shows what they hold. ``text`` is a shell command a session ran, or with
    ``command`` false the one path a reading tool was given.

    What names a lent file:
    - its path in the lent directory (REFERENCE/<path>, whatever stands before it); a longer path
      that starts the same names another file;
    - a pattern there that its path matches (``REFERENCE/pkg/*.py``, braces written out);
    - a directory there that holds it, or the lent directory itself: every file under it counts
      (``grep -r``, ``cp -r``, a script that walks it);
    - after a ``cd`` into the lent directory or towards it, a path from that working directory
      (``cd REFERENCE/pkg && cat core.py``; ``cd .nanolize-rewrite && cat reference/pkg/core.py``).
      ``where`` keeps the working directory between the commands of one session whose shell keeps
      it (a dict the caller holds for that session; Claude's shell tool does). Without it every
      command starts in the workspace.
    A command that only lists or sizes (LISTING: ls, find without -exec, wc, du, stat, cd, echo
    ...) names nothing, unless a later command of its pipeline is handed the names and reads them
    (``find REFERENCE -name '*.py' | xargs cat``); a command inside ``$(...)`` counts as itself and
    as the command it is written into. The lines of a here-document are a script's and are read
    the same way, each as a command; where they move the working directory, that ends with them.

    So the count is what a session's commands named, not a measurement of what it read. It is too
    high where a command names a directory and reads little of it (a script that walks it to count
    lines), and too low where a file is read by a way that names nothing here: a script a writing
    tool wrote, a path put together from variables or with a blank in it, a working directory
    changed in a way this reader does not follow (a subshell, ``cd -``)."""
    if not isinstance(text, str):
        return found
    where = {} if where is None else where
    directory = where.get("directory", ())
    if not command:
        place = _place(text.strip(), ())
        if place is not None:
            _add(place, files, found)
        return found
    shell = _SHELL.match(text)
    ends, script = [], directory  # the words that end the here-documents which have begun; where their lines stand
    for line in (text[shell.end():] if shell else text).split("\n"):
        if ends:
            if line.strip() == ends[0]:
                ends.pop(0)
            else:
                script = _line(line, script, files, found)
            continue
        ends.extend(_HERE.findall(line))
        directory = script = _line(line, directory, files, found)
    where["directory"] = directory
    return found


_INTERPRETER = re.compile(r"(?:python|pypy)[\d.]*(?:\.exe)?\Z")
_TAKES_A_VALUE = "XW"  # interpreter options whose value is the rest of the item or the next one
UNSAFE_START = ("Start a nanolize.runners adapter with python -P (python -P -m nanolize.runners.<name> ...): a runner "
                "starts in the session's workspace, and without -P Python imports modules from there")


def started_module(argv):
    """What a Python interpreter in ``argv`` is told to run with ``-m``, or None when it runs no module.

    The interpreter is the first item named python or pypy (with a version, as python3.11), at any
    place: ``uv run python -m package.module`` and ``env X=1 python3 -m package.module`` start a module as
    ``python -m package.module`` does. Its options are read as it reads them, bundled ones too
    (``-Pm package.module``), up to ``-m``, ``-c`` or its script. Returned: ``index`` of the item
    that holds ``-m``, ``module``, ``plain`` (the item is exactly ``-m``, so the module is the next
    item) and ``safe`` (``-P`` or ``-I`` comes before it: the working directory is not on the
    module path)."""
    for start, item in enumerate(argv):
        if not _INTERPRETER.match(PurePath(item).name):
            continue
        safe, index = False, start + 1
        while index < len(argv) and argv[index].startswith("-") and argv[index] not in {"-", "--"}:
            option = argv[index]
            if option.startswith("--"):
                index += 2 if option == "--check-hash-based-pycs" else 1
                continue
            for at, letter in enumerate(option[1:], 1):
                if letter == "m":
                    module = option[at + 1:] or (argv[index + 1] if index + 1 < len(argv) else "")
                    return {"index": index, "module": module, "plain": option == "-m", "safe": safe}
                if letter == "c":
                    return None
                if letter in "PI":
                    safe = True
                if letter in _TAKES_A_VALUE:
                    index += 0 if option[at + 1:] else 1
                    break
            index += 1
        return None
    return None


def require_safe_start(argv):
    """Refuse (ValueError) a runner command that starts one of this package's adapters without ``-P``.

    The harness starts a runner in the session's workspace. ``python -m`` puts that directory
    first on the module path, so a module a session left there (or one of the project that has a
    standard library module's name) would be imported outside the sandbox, before any line of the
    adapter runs. So the command is refused where it is accepted, before a job exists; the
    adapters check the same once more when they start (_claude_session.started_safely)."""
    found = started_module(argv)
    if found and found["module"].startswith("nanolize.runners.") and not found["safe"]:
        raise ValueError(UNSAFE_START)
