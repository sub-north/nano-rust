# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task-effort study: what an agent spends on the same tasks on several copies of a code base.

A study is a directory of its own, outside every repository it measures. Its tasks are frozen
when it has them (a suite the user gives, or one an examiner designs on the first copy), and the
settings that make runs comparable (effort_schema.study_settings) with its first run that has a
verdict; each later measurement is held to both. Every copy that is measured is a side: a label, a frozen snapshot, and numbered runs of each
task, each run a new solver session on a new copy of the snapshot (effort.measure_run). How many
runs, how many at once, the token budget and the weights of the report can change at any time: a
later measurement runs only what is missing.

    study.json                      the frozen settings and their digest, the suite's digest, the weights
    suite.json                      the frozen tasks
    design/                         the examiner's call, when it designed the tasks
    sides/<label>/side.json         where the copy came from, its snapshot's digest, when it was measured
    sides/<label>/snapshot.json     the snapshot's inventory
    sides/<label>/source/           the snapshot
    sides/<label>/runs/<task>/<n>/  one run: record.json, the calls' records, what the solver changed
    usage.json                      every call's tokens by category
    report.json                     the latest report

Only the owner's configured agent command runs. Nothing a study measures is fed back to anyone
who writes code, so its tasks need no held-out variant.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import uuid

from . import __version__, codex_boundary, effort, effort_stats as stats
from .effort_schema import (MAX_TASKS, OPTIONS, STUDY_SETTINGS, TASK_ID, TASK_TYPES, _task_types, design_schema,
                            study_settings, task_suite)
from .records import digest as _digest
from .runners import started_module

RUNS, CONCURRENCY, MAX_TOTAL_TOKENS = 10, 2, 6_000_000
PRIMARY_METRIC = "weighted_tokens"
# What a run's solver session is measured in: the primary figure, the count every other part of
# nanolize reports (input with cached input, plus output), each category, and the time.
METRICS = (PRIMARY_METRIC, "total_tokens", *stats.CATEGORIES, "duration_seconds")
# Completion rates this far apart are said beside a comparison: the tokens of either side are those
# of its completed runs only. A fraction, so that 10 of 10 against 8 of 10 is this far apart.
RATE_GAP = Fraction(1, 5)
# So many runs in a row without a verdict stop a command: something other than the task is wrong
# (the grading, the environment), and each further run would only cost.
NO_VERDICTS = 3
LIMITATIONS = [
    "The figures hold for these tasks, this model and this version of the agent command line; they are no general "
    "measure of how hard a code base is to work in.",
    "Tokens are compared over completed runs only; a run that was not completed counts in the completion rate.",
    "An interval says how far the runs measured so far pin the ratio down: it does not cover a difference in the "
    "tasks, in the model's behavior over time or in how each side was set up.",
    "Weighted tokens are a convention for relative cost (the weights are in the report), not a price list.",
    "Workspaces, prompts and sessions are kept apart and a session is denied the study's files, but this is not a "
    "security sandbox against a hostile agent.",
    "The token budget stops further calls once reported usage reaches it; calls that run at the same time can "
    "pass it before they report.",
]


class _Cancelled(RuntimeError):
    """The measurement was interrupted: no new call starts and a running one is stopped."""


def _now():
    """Now, fine enough that two sides of a study are never frozen at the same moment: the side
    that was frozen first is the one the others are compared with."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _number(value, label, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(label + " must be a whole number from " + str(lower) + " to " + str(upper))
    return value


def _label(value):
    if not isinstance(value, str) or not TASK_ID.match(value):
        raise ValueError("A label is a short name of letters, digits, dot, dash and underscore: give one with --label")
    return value


@contextmanager
def _locked(directory, made=()):
    """One measurement of a study at a time: two would write one usage record. ``made``: the
    directories this command made, the study's first (_withdraw). A command that does not get the
    lock removes nothing: another command holds the directory, whoever made it."""
    from .execution_backends import FileLocksUnsupported, file_lock
    try:
        with file_lock(directory / ".lock", timeout=0):
            yield
    except TimeoutError:
        raise ValueError("Another measurement of this study is running; wait for it to end, then run this "
                         "command again") from None
    except FileLocksUnsupported:
        if made:
            _withdraw(made)  # no command can hold a directory of a file system without locks
        raise ValueError("The file system of " + str(directory) + " has no file locks, which keep two measurements "
                         "from writing one study at once; choose another --study directory") from None


def _withdraw(made):
    """Take back a study directory that this command made and started no study in (a refusal),
    while it holds the study's lock: what it wrote there, then the lock file, then the directory
    if it is empty then. A command that comes at that moment either finds the lock held and is
    refused, or makes a lock file of its own in the directory, which then stays as it is: nothing
    that another command made or holds is removed.

    ``made``: the study directory, then the directories above it that this command made too, the
    nearest first. Once the study directory is gone they go as well, each only while it is
    empty, up to the first that is not or that was there before: a mistyped long path leaves no
    row of empty directories, and no directory that someone else made or uses is touched."""
    directory, above = made[0], made[1:]
    for item in list(directory.iterdir()):
        if item.name == ".lock":
            continue
        if item.is_dir() and not item.is_symlink():
            effort._remove_tree(item)
        else:
            item.unlink(missing_ok=True)
    try:
        (directory / ".lock").unlink(missing_ok=True)
        directory.rmdir()
        for parent in above:
            parent.rmdir()
    except OSError:
        pass


def _study(directory):
    """The study's frozen record, or None before its first measurement."""
    path = directory / "study.json"
    return effort._read_sealed(path) if path.is_file() else None


def _frozen_suite(directory, study):
    """The frozen tasks; changed tasks are changed evidence."""
    suite = effort._read(directory / "suite.json")
    if _digest(suite) != study["suite_sha256"] or task_suite(suite) != suite:
        raise effort.BenchmarkIntegrityError("The study's frozen task suite changed")
    return suite


def _sides(directory):
    """The study's sides in the order they were first measured."""
    found = []
    for path in sorted((directory / "sides").glob("*/side.json")):
        side = effort._read_sealed(path)
        if side.get("label") != path.parent.name:
            raise effort.BenchmarkIntegrityError("A side's record lies under another label")
        found.append(side)
    return sorted(found, key=lambda side: (side["created"], side["label"]))


# What a person changed, for each setting a command can differ in: the option that sets it, or what it is.
_CALLED = {**OPTIONS, "runner_executable": "the runner's executable",
           "runner_settings_sha256": "the content of the settings file the runner's command names",
           "grading": "the grading", "max_output_bytes": "the output limit", "synthetic": "the mark of a stand-in agent"}


def _measured(directory):
    """Whether any run of the study has a verdict. From then on its comparability settings stand."""
    for path in (directory / "sides").glob("*/runs/*/*/record.json"):
        if path.parent.name.isdecimal():
            record = effort._read_sealed(path)
            if record.get("complete") and outcome(record) != "no_verdict":
                return True
    return False


def _settings(study, given, frozen):
    """The comparability settings a command measures under, and which of the study's it replaces.

    A study's first command sets them. They are frozen by the first run that has a verdict
    (``frozen``): from then on a command may leave them out or name them again, and one that
    differs is refused. Until then nothing was measured under them, so a command that names
    others replaces them (a mistyped model, a runner that could not start); what it leaves out
    stays. Refused at any time, before a session is paid for: no model, and a runner program
    that is not found.
    """
    given = {key: value for key, value in given.items() if value is not None}
    earlier = {} if study is None else {key: study["settings"][key] for key in STUDY_SETTINGS}
    now = study_settings({**earlier, **given})
    if not now["model"]:
        raise ValueError("No model is pinned for the agent sessions, so their runs could not be compared: name "
                         "it with --model (the built-in codex runner otherwise takes the model of your Codex "
                         "configuration; a runner of your own names it in its command or needs --model)")
    if now["runner_executable"] is None:
        raise ValueError("The runner's program is not found on PATH: " + (now["runner_argv"] or ["codex"])[0]
                         + ". Install it, or name another runner with --runner-argv")
    if study is None:
        return now, []
    changed = [key for key in (*STUDY_SETTINGS, "runner_executable", "runner_settings_sha256")
               if now[key] != study["settings"].get(key)]
    if changed and frozen:
        earlier_tool = "runner_settings_sha256" in changed and "runner_settings_sha256" not in study["settings"]
        what = {("runner_executable",): "the runner's executable was replaced since (an upgrade of the agent "
                                        "command line?)",
                ("runner_settings_sha256",): "the settings file of the runner's adapter changed since (its model, "
                                             "its effort or its sandbox?)"}.get(
            tuple(changed), "this command differs in " + ", ".join(_CALLED.get(key, key) for key in changed))
        if earlier_tool:
            # The study was made before the tool kept a digest of the file: nothing says that it changed.
            what = ("this study was made by an earlier version of the tool, which kept no digest of the settings file "
                    "of the runner's adapter: whether the file still has the content its runs were made under cannot "
                    "be told" + ("" if changed == ["runner_settings_sha256"] else ", and this command differs in "
                                 + ", ".join(_CALLED.get(key, key) for key in changed if key != "runner_settings_sha256")))
        checks = ""
        if "check_runner_argv" in changed:
            # The word may be the very one the study was made with: what it names is looked up anew.
            kept = (study["settings"].get("check_runner_argv") or [None])[0]
            checks = (" The study " + ("runs its checks with " + kept if kept else "has its runs graded by a judging agent")
                      + ", and this command's --check-python names " + str((now["check_runner_argv"] or [None])[0])
                      + " (a bare name is looked up on PATH and a path that is not absolute from the directory the "
                      "command runs in; another path to the same program differs too). Leave --check-python out to go "
                      "on with the study's " + ("interpreter, or name it by that path." if kept else "judging agent."))
        raise ValueError("The settings that make this study's runs comparable were frozen by its first run with a "
                         "verdict, and " + what + "." + checks + " Runs under other settings cannot be compared with "
                         "the saved ones: measure under them in a new study (another --study directory)")
    return (now, changed) if changed else (study["settings"], [])


def _git_head(source):
    """The commit a measured copy stands at, where it is a Git repository's top level."""
    from .repository import run_git
    if not (source / ".git").exists():
        return None
    try:
        found = run_git(source, "rev-parse", "--verify", "HEAD", contained=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.decode("ascii", "replace").strip() if found.returncode == 0 else None


def _runner_version(settings):
    """What the built-in runner's command says of its version, for the side's record; None for an
    owner's own runner, whose command line nanolize does not know how to ask."""
    if settings["runner_argv"] is not None or not settings["runner_executable"]:
        return None
    try:
        found = subprocess.run([settings["runner_executable"][0], "--version"], capture_output=True, timeout=20,
                               stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    line = found.stdout.decode("utf-8", "replace").strip().splitlines()[:1]
    return line[0][:200] if found.returncode == 0 and line else None


def _side(directory, label, source):
    """The side ``label`` and its snapshot's inventory: saved, or frozen now from ``source``.

    A label names one copy for good: the same directory, unchanged since its snapshot. The runs
    measure the snapshot, so a tree that changed since is another copy and takes another label.
    """
    place = directory / "sides" / label
    if (place / "side.json").is_file():
        side, manifest = effort._read_sealed(place / "side.json"), effort._read(place / "snapshot.json")
        if _digest(manifest["files"]) != side["snapshot_sha256"] or manifest.get("sha256") != side["snapshot_sha256"]:
            raise effort.BenchmarkIntegrityError("The snapshot record of side " + label + " changed")
        if side["source"] != str(source):
            raise ValueError("Label " + label + " names " + side["source"] + " in this study; measure "
                             + str(source) + " under another --label")
        if effort._files(source) != manifest["files"]:
            raise ValueError(str(source) + " changed since it was frozen as " + label + ", and the saved runs measured "
                             "that snapshot: restore the tree to add runs to " + label + ", or measure the changed "
                             "tree under another --label")
        return side, manifest
    if place.exists() and not effort._remove_tree(place):  # a copy that was interrupted before its record
        raise OSError("An interrupted snapshot of side " + label + " could not be removed: " + str(place))
    place.mkdir(parents=True, mode=0o700)
    manifest = effort._snapshot(source, place / "source")
    effort._save(place / "snapshot.json", manifest)
    side = effort._seal({"schema_version": 1, "label": label, "source": str(source), "git_head": _git_head(source),
                         "snapshot_sha256": manifest["sha256"], "created": _now(), "sessions": []})
    effort._save(place / "side.json", side)
    return side, manifest


def _private(directory):
    """What no session of the study may read: the study with its suite, its hidden checks and every
    run; each side's source and its snapshot; the files the tasks and the scope note were given
    in (the tasks file holds the hidden checks a second time, and the study works from its own
    copy); and where the runs work, which holds the workspaces of the other runs (a session's own
    workspace stays its own: effort_runner.run_agent)."""
    paths = [str(directory)]
    for side in _sides(directory):
        paths += [side["source"], str(directory / "sides" / side["label"] / "source")]
    return paths + list(_study(directory).get("private_files", [])) + [str(effort._workspace_base())]


def _design_request(tasks, design, types, scope_note):
    """What the study's tasks come from, as the study records it: the user's own suite, or the
    request to the examiner (how many tasks, which types, the scope note)."""
    if tasks is not None:
        if design is not None or types is not None or scope_note is not None:
            raise ValueError("--tasks gives the tasks: --design, --types and --scope-note are for a design by the agent")
        return {"source": "supplied"}
    kinds = _task_types(list(types) if types is not None else ["modify"])
    count = _number(len(kinds) if design is None else design, "--design", 1, MAX_TASKS)
    if count < len(kinds):
        raise ValueError("--design " + str(count) + " is fewer than the " + str(len(kinds)) + " types named: every "
                         "type gets at least one task")
    if scope_note is not None and (not isinstance(scope_note, str) or not scope_note.strip() or len(scope_note) > 16000
                                   or "\x00" in scope_note):
        raise ValueError("A scope note is a text of at most 16000 characters")
    return {"source": "designed", "tasks": count, "task_types": kinds,
            "scope_note": scope_note.strip() if scope_note is not None else None}


def _designed(directory, request, side, manifest, config, ledger):
    """The suite an examiner designs on a copy of the first side's snapshot.

    Its call is one of the study's: metered, denied the study's files, and run again once when the
    agent could not run. A design that breaks the task rules is refused with the rule; that call is
    set aside, so asking again designs anew."""
    place, call = directory / "design", directory / "design" / "examiner"
    place.mkdir(mode=0o700, exist_ok=True)
    saved = call / "run.json"
    if call.exists() and not effort._settle_interrupted(place, ledger, ("examiner",)):
        raise effort.TaskProcessesRunning("The examiner's processes of an interrupted measurement still run")
    receipt = effort._read(saved) if saved.is_file() else None
    for _ in range(2):
        if receipt is not None and receipt.get("status") == "completed":
            break
        if call.exists():
            call.rename(place / ("examiner-interrupted-" + uuid.uuid4().hex))
        base = effort._workspace_base()
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        root = Path(tempfile.mkdtemp(dir=base))
        try:
            effort._copy_snapshot(directory / "sides" / side["label"] / "source", root / "workspace", manifest)
            receipt = effort._call("examiner", root / "workspace",
                                   effort._design_prompt(request["task_types"], request["tasks"], request["scope_note"]),
                                   design_schema(request["task_types"], request["tasks"]), call, config, ledger,
                                   _private(directory))
        finally:
            released = not call.exists() or (saved.is_file() and effort._read(saved).get("cleanup", {}).get("state") == "released")
            if released and not config["keep_workspaces"]:
                effort._remove_tree(root)
        if not effort._down(receipt):
            break
    if receipt.get("status") != "completed" or receipt.get("cleanup", {}).get("state") != "released":
        return None, {"reason": "examiner_unavailable", "detail": "The examiner's session ended " + str(
            receipt.get("status")) + " (its record: " + str(call) + "). Run the command again to design the tasks, "
            "with another runner or model if this one cannot run, or give your own tasks with --tasks."}
    # A design is taken from a session that could read the copy. Its record says whether it could:
    # a command or a tool call that succeeded is the evidence (_attempts).
    made, done = _attempts(receipt, effort.tool_calls(call))
    if made and not done:
        first = _first_failure(call)
        call.rename(place / ("examiner-refused-" + uuid.uuid4().hex))
        return None, {"reason": "environment", "detail": "Not one of the commands and tool calls of the examiner's "
                      "session succeeded (" + str(made) + " on its record), so it designed the tasks without reading "
                      "the copy: the design is not taken, and the environment is at fault, not the copy. " + first
                      + "What its commands returned is in " + str(place) + " (examiner-refused-*/stdout.ndjson). "
                      + _REFUSED + " Put it right and run the command again."}
    if not made and _records_work(config):
        call.rename(place / ("examiner-refused-" + uuid.uuid4().hex))
        return None, {"reason": "design_without_reading", "detail": "The examiner's session ran no command and made "
                      "no tool call, so it designed the tasks without reading the copy: the design is not taken (its "
                      "record: " + str(place) + ", examiner-refused-*). Run the command again for a new design, or "
                      "give your own tasks with --tasks."}
    try:
        suite = task_suite(receipt.get("result"), designed=True)
        kinds = {task["type"] for task in suite["tasks"]}
        if len(suite["tasks"]) != request["tasks"] or kinds != set(request["task_types"]):
            raise ValueError("The design does not have the tasks and types that were asked for")
    except ValueError as error:
        call.rename(place / ("examiner-refused-" + uuid.uuid4().hex))
        return None, {"reason": "invalid_task_design", "detail": str(error)[:600] + ". Run the command again for a new "
                      "design, or give your own tasks with --tasks."}
    return suite, None


def _attempts(receipt, tools=None):
    """What a session's record shows of its work: how many commands and tool calls it made, and
    how many of them succeeded. The commands are those its runner reported (a Codex session: every
    shell command, which is also how it reads a file; an adapter of nanolize's or a runner of
    one's own: its nanolize.command events). ``tools``: the calls of tools that are no shell
    command, where the runner names them (effort.tool_calls: nanolize's Claude role adapter does,
    whose sessions read and write with file tools)."""
    evidence, tools = receipt.get("command_evidence") or {}, tools or {}
    made = evidence["command_count"] if type(evidence.get("command_count")) is int else len(evidence.get("commands") or [])
    done = evidence["successful_commands"] if type(evidence.get("successful_commands")) is int else 0
    return max(made, done) + tools.get("calls", 0), done + tools.get("succeeded", 0)


def _refused(receipt, tools=None, least=2):
    """Whether a session's record shows that it could not work at all: it made ``least`` or more
    commands and tool calls and not one of them succeeded. A sandbox that refuses every command
    (a program it needs lies under a denied path) reads like this, and no task does. By itself
    one command that failed is no sign of it (a session may try a tool that is not installed), so
    two are asked for; where the session itself says that it was blocked, one is enough."""
    made, done = _attempts(receipt, tools)
    return made >= least and done == 0


def _records_work(settings):
    """Whether the runner's record names what a session did, so that a session with no command and
    no tool call on record did nothing: the built-in runner and a Codex command (a Codex session
    reads, searches and runs through shell commands, and each is recorded), and nanolize's own
    adapters (their commands and tool calls are). A runner of one's own reports what it likes: a
    record without commands says nothing there."""
    argv = settings.get("runner_argv")
    if argv is None or Path(argv[0]).name == "codex":
        return True
    started = started_module(list(argv))
    return bool(started) and started["module"].startswith("nanolize.runners.")


# What a Codex permission profile cannot name in a path it is to deny: it reads the path as a pattern.
_UNDENIABLE = {"[": "an opening bracket", "]": "a closing bracket", "*": "a star", "?": "a question mark",
               "\t": "a tab", "\n": "a line break", "\r": "a carriage return"}


def _deniable(settings, named):
    """Refuse, before any session, a path that a Codex permission profile is handed to deny and
    cannot deny, where nanolize confines the sessions with such a profile: the built-in runner and
    a ``codex exec`` command that names a sandbox mode nanolize confines. The profile reads a
    path as a pattern, so one that holds a bracket, a star, a question mark, a tab, a line break
    or a carriage return is not denied (or no command of a session starts), and nothing would
    say so: the tool makes no proof of its own.

    ``named``: the study's own paths, each with what it is. Held to the same rule is what every
    profile denies beside them (codex_boundary.withheld): where the coding agents keep their
    saved sessions, where the account keeps its logins and keys, and the temporary directories
    its sessions share. A path is looked at as it is named and where its links lead: the
    profile names the real place. A runner of one's own is not confined by nanolize, and
    nanolize's adapters hide such a path in their sandbox."""
    argv = settings.get("runner_argv")
    try:
        profiled = argv is None or codex_boundary.mode(list(argv)) is not None
    except ValueError:
        profiled = False
    if not profiled:
        return
    named = [*named,
             *((path, "where the coding agents keep their saved sessions, in the home directory, CODEX_HOME or "
                "CLAUDE_CONFIG_DIR") for path in codex_boundary.session_stores()),
             *((path, "where the account keeps its logins and keys, in the home directory or CODEX_HOME")
               for path in codex_boundary.logins()),
             *((path, "a temporary directory the account's sessions share, TMPDIR")
               for path in codex_boundary.shared_temporary())]
    for path, what in named:
        for place in dict.fromkeys((str(path), os.path.realpath(path))):
            found = [name for mark, name in _UNDENIABLE.items() if mark in place]
            if found:
                raise ValueError("The path " + _plain(place) + " (" + what + ("" if place == str(path) else
                                 "; where its links lead") + ") holds " + ", ".join(found) + ": the permission "
                                 "profile that keeps a Codex session from a path reads it as a pattern and cannot "
                                 "deny such a path, so every session could read it. Move or rename it, or have "
                                 "what names it point elsewhere while you measure (HOME, CODEX_HOME, "
                                 "CLAUDE_CONFIG_DIR, TMPDIR, XDG_CACHE_HOME); or measure with a runner whose "
                                 "sandbox hides it")


def _plain(text):
    """Text of a session for a line of the terminal: a control character (an escape sequence in
    a summary or in a command's output) is printed as a space."""
    return "".join(character if character.isprintable() else " " for character in str(text))


def _first_failure(call):
    """What the first command that failed in a session returned, as the session's record holds it,
    in a sentence for a stop; "" where the record holds no such output. A sandbox that cannot
    start a command says why right there, and that line is what a person needs to find the cause."""
    try:
        lines = (Path(call) / "stdout.ndjson").open(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    with lines:
        for line in lines:
            if '"exit_code"' not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item") if isinstance(event, dict) and isinstance(event.get("item"), dict) else event
            if not isinstance(item, dict) or type(item.get("exit_code")) is not int or item["exit_code"] == 0:
                continue
            output = item.get("aggregated_output") or item.get("output")
            if isinstance(output, str) and output.strip():
                return "Its first command that failed returned: " + _plain(" ".join(output.split())[:240]) + ". "
    return ""


# What to look for when every command of a session is refused: said in each stop of that kind.
_REFUSED = ("Where every command is refused before it runs, the session's sandbox keeps it from a program it needs "
            "(the document's section \"What the built-in runner needs\" names the usual case).")


def _hindered(record):
    """Why a run says nothing of its task because of where it ran, or None: the record of its
    solver's session shows that the session could not work at all (_refused), and the run did not
    pass. Where the solver itself answered that it was blocked, one command or tool call that
    did not succeed, and none that did, is enough; else two are asked for. A solver that answers
    blocked after a session that could work has given the task up, which is a verdict."""
    solver = record.get("solver") or {}
    tools = (record.get("tools") or {}).get("solver")
    if record.get("status") == "blocked" and "judge" not in record:
        blocker = (solver.get("result") or {}).get("blocker")
        return "solver_blocked_" + str(blocker or "unknown") if _refused(solver, tools, least=1) else None
    if record.get("status") != "passed" and _refused(solver, tools):
        return "solver_commands_refused"
    return None


def outcome(record):
    """What a sealed run says of its task: ``completed``, ``not_completed`` or ``no_verdict``.

    The verdict is taken from evidence wherever there is evidence. ``completed``: the hidden
    checks passed through the launcher. ``not_completed``: a check ran and did not pass, whatever
    ended it; the grader failed the result; the solver ran into its time or output limit or
    returned no usable answer; or the solver gave the task up (it answered blocked, whatever
    blocker it named, after a session that could work). ``no_verdict``: such a run is no
    measurement and counts nowhere. It is left only where nothing says whether the task can be
    done on this copy: an agent that could not run, a solver's session that could not work at
    all (_hindered), a grader that reached no decision and left no run of a check that decides,
    a check that could not be started, a grader that changed the solution."""
    status, solver = record.get("status"), record.get("solver") or {}
    if _hindered(record):
        return "no_verdict"
    if status == "passed":
        return "completed"
    if status == "failed":
        return "not_completed"
    if status == "blocked" and "judge" not in record:
        return "not_completed"  # the solver's own word: it had its session and did not do the task
    if record.get("reason") == "solver_execution_unavailable" and solver.get("status") in {"timeout", "output_limit", "invalid_result"}:
        return "not_completed"
    return "no_verdict"


def reason(record):
    """The run's reason as the report says it. The record's own word is one for several things: a
    solver that ran into its limits and an agent that could not run (solver_execution_unavailable),
    a solver that was blocked and a judge that was (task_environment_unavailable)."""
    hindered, solver = _hindered(record), record.get("solver") or {}
    if hindered:
        return hindered
    if record.get("reason") == "solver_execution_unavailable":
        limit = {"timeout": "solver_timeout", "output_limit": "solver_output_limit", "invalid_result": "solver_answer_unusable"}
        return limit.get(solver.get("status"), record["reason"])
    if record.get("status") == "blocked":
        if "judge" not in record:
            # The solver's own word: the code cannot do what the task asks, or it gave the task up.
            return "task_unsupported" if (solver.get("result") or {}).get("blocker") == "unsupported" else "solver_gave_up"
        return "grader_blocked_" + str(((record.get("judge") or {}).get("result") or {}).get("blocker") or "unknown")
    return record.get("reason")


def _said(record):
    """What a run's record shows of why it ended as it did, in a sentence for the person who has to
    act on it: the detail the run recorded, else the solver's or the grader's own words, bounded."""
    if record.get("detail"):
        return _plain(str(record["detail"])[:400])
    judge, solver = (record.get("judge") or {}).get("result") or {}, (record.get("solver") or {}).get("result") or {}
    if record.get("status") in {"blocked", "failed"} and "judge" in record:
        failed = next((item for item in judge.get("checks") or [] if item.get("passed") is not True), None)
        said = " ".join(str(part) for part in (judge.get("reason"), failed and failed.get("name"),
                                                failed and failed.get("evidence")) if part)
        return _plain(("The grader said: " + said)[:400]) if said else ""
    if _hindered(record) or record.get("status") == "blocked":
        return _plain(("The solver said: " + str(solver.get("summary")))[:400]) if solver.get("summary") else ""
    return ""


def _records(directory, label, task, binding):
    """The sealed runs of ``task`` on a side by their number, and the numbers of its open runs
    (begun and not sealed complete: an interruption, or an agent that could not run)."""
    base, sealed, opened = directory / "sides" / label / "runs" / task["id"], {}, []
    for path in sorted(base.iterdir(), key=lambda item: item.name) if base.is_dir() else []:
        if not path.name.isdecimal() or not path.is_dir():
            continue
        record = effort._read_sealed(path / "record.json") if (path / "record.json").is_file() else None
        if record is not None and binding is not None and any(
                record.get("binding", {}).get(key) != value for key, value in binding.items()):
            raise effort.BenchmarkIntegrityError("A saved run of side " + label + " belongs to other inputs")
        if record is not None and record.get("complete"):
            sealed[int(path.name)] = record
        else:
            opened.append(int(path.name))
    return dict(sorted(sealed.items())), sorted(opened)


def _first_stop(sealed):
    """Why a task goes no further on a side, or None: its first measurement was not completed.
    Either the task cannot be done on this copy or its design is at fault, and more runs of it
    would only cost."""
    first = next((record for record in sealed.values() if outcome(record) != "no_verdict"), None)
    return reason(first) if first is not None and outcome(first) == "not_completed" else None


def _run_cost(sealed):
    """What one more run of a task is counted as before it starts: the dearest of its measured
    runs so far, solver and judge together; None while no run reported its usage. Runs of one
    task differ by a factor of two and more, so the mean of a few would often be too little."""
    costs = []
    for record in sealed.values():
        tokens = [(record.get(role) or {}).get("usage", {}).get("total_tokens") for role in ("solver", "judge")]
        if outcome(record) != "no_verdict" and type(tokens[0]) is int:
            costs.append(tokens[0] + (tokens[1] if type(tokens[1]) is int else 0))
    return max(costs) if costs else None


def measure(path, study, *, label=None, runs=RUNS, tasks=None, tasks_file=None, design=None, types=None,
            scope_note=None, scope_note_file=None, private=None, model=None, reasoning_effort=None, runner_argv=None,
            check_python=None, run_timeout=None, judge_timeout=None, max_total_tokens=MAX_TOTAL_TOKENS,
            concurrency=CONCURRENCY, weights=None, keep_workspaces=False, synthetic=None, allow_execution=False,
            retry_no_verdict=False, progress=None):
    """Measure the copy at ``path`` as one side of the study in ``study``; the result with the report.

    The first measurement sets the comparability settings and the tasks (``tasks``: the user's
    suite as a parsed object; else an examiner designs ``design`` tasks of ``types``, within
    ``scope_note``). The tasks are frozen once the study has them, the settings by the first run
    that has a verdict (_settings); until then a command that names others replaces them. Then
    every task is run once. A task whose first run is not completed goes no further on this side.
    After the first runs the rest is estimated from them and started only when the budget covers
    it. Runs that exist are never repeated, so a larger ``runs`` adds the difference and an
    interrupted measurement goes on where it stopped; the budget stops new calls when it is
    reached, and a larger one lets the same command continue.

    ``tasks_file`` and ``scope_note_file`` are the files the tasks and the scope note were read
    from: the study works from its own copies and denies those files to every session (_private).
    ``private`` names more paths that no session may read (another study of the same tasks, a
    directory of task files): the tool cannot know them. All of them are kept with the study.

    A task that gave no verdict in NO_VERDICTS runs in a row on this side is not run again there,
    in this command or a later one (the saved records say so), while the other tasks go on;
    ``retry_no_verdict`` lets each such task run again in this command, once what kept it from a
    verdict is put right (_measure_side).

    ``status`` is ``measured`` when every task has its runs, else ``incomplete`` with the reasons
    in ``stops``. A refusal (ValueError, PermissionError) changes nothing that was measured.
    """
    if allow_execution is not True:
        raise PermissionError("Measuring starts agent sessions and runs task checks on this machine: pass "
                              "--allow-execution to permit it")
    source, directory = Path(path).resolve(strict=True), Path(study).resolve()
    if not source.is_dir():
        raise ValueError("The copy to measure is a directory: " + str(source))
    if directory == source or directory.is_relative_to(source):
        raise ValueError("The study directory must lie outside the measured repository: a run copies the "
                         "repository, and its sessions may not read the study. Choose another --study")
    if source.is_relative_to(directory):
        raise ValueError("The copy to measure lies inside the study directory; a study measures copies outside it")
    label = _label(source.name if label is None else label)
    _number(runs, "--runs", 1, 200)
    _number(concurrency, "--concurrency", 1, 8)
    _number(max_total_tokens, "--max-total-tokens", 1, 10 ** 12)
    given = {"model": model, "reasoning_effort": reasoning_effort, "runner_argv": runner_argv,
             "run_timeout": run_timeout, "judge_timeout": judge_timeout, "synthetic": synthetic}
    if check_python is not None:
        # A program that is not there would only show as a task that every run is blocked on.
        if "{" not in check_python:
            found = shutil.which(check_python)
            if found is None:
                raise ValueError("--check-python names no program that can be run: " + check_python)
            if not os.path.isabs(check_python):
                # The study keeps the place the word names now: a bare name is looked up on PATH, a path
                # that is not absolute from the directory the command runs in. A check runs in a run's
                # workspace, and a later command may stand elsewhere or have another PATH: the same word
                # would name another program there, or none, and that program decides every verdict.
                check_python = os.path.abspath(found)
        given["check_runner_argv"] = [check_python, "-I", "-B", "{acceptance_runner}", "{check_path}"]
    request = (_design_request(tasks, design, types, scope_note)
               if any(item is not None for item in (tasks, design, types, scope_note)) else None)
    supplied = task_suite(tasks) if tasks is not None else None
    for name in private or []:
        if not str(name).strip():
            # An empty value would name the directory the command runs in.
            raise ValueError("--private names an empty path: name the path to keep from the sessions, or leave the "
                             "option out")
    for option, name in (("--tasks", tasks_file), ("--scope-note", scope_note_file),
                         *(("--private", item) for item in private or [])):
        # A run copies the repository: a file in it would be in every session's own workspace, and
        # the hidden checks with it, however well the place it was copied from is denied.
        inside = None if name is None else Path(name).resolve()
        if inside is not None and inside != source and inside.is_relative_to(source):
            raise ValueError(option + " names a path inside the copy to measure (" + str(inside) + "): a run copies "
                             "the repository, so every session would find it in its own workspace"
                             + (", the hidden checks with it" if option == "--tasks" else "") + ". Keep it outside the copy")
    for name in private or []:
        # A path that is not there denies a session nothing: a mistyped one would leave readable what it was to name.
        if not Path(name).resolve().exists():
            raise ValueError("--private names a path that does not exist: " + str(Path(name).resolve()) + " (a path that "
                             "is not absolute is read from the directory the command runs in). What it was meant to "
                             "name would stay readable to every session: put the path right, or leave it out")
    files = sorted({str(Path(name).resolve()) for name in (tasks_file, scope_note_file, *(private or [])) if name is not None})
    if not (directory / "study.json").is_file():
        _settings(None, given, False)  # what a first command cannot measure under is refused before anything is kept
    # Whether this command makes a directory is said by the making itself: two commands started
    # at one moment cannot both find it missing. What it made (the study directory first, then the
    # directories above it, the nearest first) is what a refusal takes back (_withdraw).
    made = []
    for parent in reversed([parent for parent in directory.parents if not parent.exists()]):
        try:
            parent.mkdir()
            made.insert(0, parent)
        except FileExistsError:
            pass  # another command made it meanwhile: not this one's
    try:
        directory.mkdir(mode=0o700)
        made.insert(0, directory)
    except FileExistsError:
        made = []  # the study directory is another's, and so is the use of what lies above it
    cancelled = threading.Event()

    def guard():
        if cancelled.is_set():
            raise _Cancelled("The measurement was interrupted")

    return _measure(source, directory, label, runs, request, supplied, files, given, weights, keep_workspaces,
                    max_total_tokens, concurrency, cancelled, guard, progress, made, retry_no_verdict)


def _measure(source, directory, label, runs, request, supplied, files, given, weights, keep_workspaces,
             max_total_tokens, concurrency, cancelled, guard, progress, made=(), retry=False):
    """measure, once its arguments are checked: under the study's lock. A study directory this
    command made (``made``: it and the directories above it that the command made too) and
    started no study in (a refusal) does not stay: it is taken back while the lock is held
    (_withdraw). A command that did not get the lock removes nothing."""
    with _locked(directory, made):
        try:
            return _measure_locked(source, directory, label, runs, request, supplied, files, given, weights,
                                   keep_workspaces, max_total_tokens, concurrency, cancelled, guard, progress, retry)
        finally:
            if made and not (directory / "study.json").is_file():
                _withdraw(made)


def _measure_locked(source, directory, label, runs, request, supplied, files, given, weights, keep_workspaces,
                    max_total_tokens, concurrency, cancelled, guard, progress, retry):
    study, replaced = _study(directory), []
    frozen = study is not None and _measured(directory)
    settings, changed = _settings(study, given, frozen)
    _deniable(settings, [(directory, "the study directory"), (source, "the copy to measure"),
                         *((name, "a path this command keeps from the sessions") for name in files),
                         *((name, "a path the study keeps from its sessions") for name in (study or {}).get("private_files", [])),
                         *((side["source"], "the copy of side " + side["label"]) for side in _sides(directory)),
                         (effort._workspace_base(), "the directory of the workspaces, in the cache directory")])
    if study is None:
        # The copy is frozen before the study is: a copy that cannot be frozen leaves no study behind.
        side, manifest = _side(directory, label, source)
        study = effort._seal({
            "schema_version": 1, "operation": "task_effort_study", "nanolize_version": __version__,
            "created": _now(), "settings": settings, "design": request or _design_request(None, None, None, None),
            "suite_sha256": None, "primary_metric": PRIMARY_METRIC, "weights": stats.weights(weights),
            "private_files": files})
        effort._save(directory / "study.json", study)
        ledger = _ledger(directory, settings, max_total_tokens, guard)
    else:
        tasked = study["suite_sha256"] is not None
        if tasked and ((supplied is not None and _digest(supplied) != study["suite_sha256"])
                       or (supplied is None and request is not None and request != study["design"])):
            raise ValueError("This study's tasks are frozen, and every side is measured on them: --tasks, "
                             "--design, --types and --scope-note cannot change them. Leave them out, or start "
                             "a new study (another --study directory)")
        for kept in study.get("private_files", []):
            # What an earlier command named (its tasks file, a private path) and this copy holds. The
            # study remembers the path, to deny it; what a run would copy is what lies there now. So
            # the refusal holds while something lies at the path, and no longer once it was taken out.
            if Path(kept) != source and Path(kept).is_relative_to(source) and os.path.lexists(kept):
                raise ValueError("A path this study keeps from its sessions lies inside the copy to measure ("
                                 + kept + "): a run copies the repository, so every session would find it in "
                                 "its own workspace. Take it out of the copy (out of it: under another name "
                                 "inside it the copy would still hold it) and run the command again, or "
                                 "measure a copy that does not hold it")
        for name in files:
            # The other way round: a path named now that lies inside a copy the study has measured.
            # That side's snapshot holds it, and every run of the side works on a copy of the snapshot.
            for other in _sides(directory):
                inside = Path(other["source"])
                if inside != source and Path(name) != inside and Path(name).is_relative_to(inside):
                    raise ValueError("A path to keep from the sessions lies inside a copy this study has "
                                     "measured (" + name + ", in side " + other["label"] + "): the side's "
                                     "snapshot holds it and every run of that side works on a copy of it, so "
                                     "it cannot be kept from a session. Keep such a file outside the copies")
        if not tasked and (request or study["design"])["source"] == "supplied" and supplied is None:
            raise ValueError("This study was given its tasks with --tasks and did not get as far as freezing "
                             "them: give --tasks again")
        side, manifest = _side(directory, label, source)
        # Until the settings are frozen the usage record follows them: a command that was stopped
        # between replacing the two leaves nothing that the next one cannot take up.
        ledger = _ledger(directory, study["settings"], max_total_tokens, guard, rebind=not frozen)
        if changed:
            # No run under the earlier settings has a verdict: what was begun under them is set aside.
            _set_aside(directory, ledger, keep_workspaces)
            ledger = _ledger(directory, settings, max_total_tokens, guard, rebind=True)
            replaced = changed
        # Tasks that were asked for and never frozen bind nothing: another request takes their place.
        study = effort._seal({**study, "settings": settings,
                              "design": request if not tasked and request is not None else study["design"],
                              "private_files": sorted({*study.get("private_files", []), *files})})
        effort._save(directory / "study.json", study)
    config = {**settings, "keep_workspaces": bool(keep_workspaces)}
    stops = []
    if study["suite_sha256"] is None:
        suite, stop = (supplied, None) if supplied is not None else _stopped(
            lambda: _designed(directory, study["design"], side, manifest, config, ledger), ledger)
        if suite is not None:
            effort._save(directory / "suite.json", suite)
            study = effort._seal({**study, "suite_sha256": _digest(suite)})
            effort._save(directory / "study.json", study)
        else:
            stops.append({"task": None, **stop})
    if study["suite_sha256"] is not None:
        suite = _frozen_suite(directory, study)
        stops += _measure_side(directory, study, suite, side, manifest, config, ledger, runs, concurrency,
                               max_total_tokens, cancelled, progress, retry)
    found = report(directory, weights=weights, budget=max_total_tokens)
    return {"schema_version": 1, "operation": "task_effort_measure", "status": "incomplete" if stops else "measured",
        "side": label, "runs": runs, "settings_replaced": replaced, "stops": stops, "report": found}


def _ledger(directory, settings, budget, guard, rebind=False):
    return effort._Ledger(directory, {"settings_sha256": settings["settings_sha256"], "max_total_tokens": budget},
                          guard, rebind=rebind)


def _set_aside(directory, ledger, keep_workspaces=False):
    """Set aside every run of the study, each beside its number, once its calls are metered: runs
    made under settings that a command has replaced (_settings). None of them has a verdict. The
    workspace an interrupted one left goes with it: nothing looks at a run that was set aside."""
    for run_dir in sorted((directory / "sides").glob("*/runs/*/*")):
        if run_dir.name.isdecimal() and run_dir.is_dir():
            if not effort._settle_interrupted(run_dir, ledger):
                raise effort.TaskProcessesRunning("Interrupted task processes must be released before the "
                                                  "study's settings are replaced; run the command again once they ended")
            leftover = effort._recorded_root(run_dir)
            if leftover is not None and not keep_workspaces:
                effort._remove_tree(leftover)
            run_dir.rename(run_dir.with_name(run_dir.name + "-interrupted-" + uuid.uuid4().hex))


def _stopped(call, ledger):
    """``call``'s result, or (None, the stop) when the budget or the agent's processes end it."""
    try:
        return call()
    except effort.BenchmarkBudgetExceeded:
        return None, _budget_stop(ledger)
    except effort.BenchmarkUsageUnavailable:
        return None, _budget_stop(ledger)
    except effort.TaskProcessesRunning as error:
        return None, {"reason": "processes_running", "detail": str(error) + "; run the command again once they ended."}
    except effort.RunnerSettingsChanged as error:
        return None, {"reason": "settings_changed", "detail": str(error) + ": its sessions read the file at every call, "
                      "so a session would run, or has run, under other settings than the study's. The run that was "
                      "under way is not sealed and no further one starts; the runs sealed before stay. Put the file "
                      "back as it was and run the command again (the open run is made again), or measure under the "
                      "changed file in a new study."}


def _uncounted(observed, charged):
    """What to say beside a figure of what is left when the budget counts more than was reported:
    a call that ended without usage (it was stopped) is counted as the largest call of its role."""
    if charged is None or charged <= observed:
        return ""
    return (" (" + _exact(charged) + " count against it: " + _exact(observed) + " that calls reported, and "
            + _exact(charged - observed) + " for calls that ended without reporting their usage, each counted as "
            "the largest call of its role)")


def _budget_stop(ledger):
    observed, charged = ledger.spent()
    budget = ledger.config["max_total_tokens"]
    if charged is None:
        return {"reason": "usage_unavailable", "detail": "No call has reported its token usage, so the budget cannot "
                "bound new calls; check the runner's records in the study directory."}
    return {"reason": "budget_reached", "spent_tokens": observed, "charged_tokens": charged, "budget": budget,
            "detail": "The token budget is reached (" + _exact(max(observed, charged)) + " of " + _exact(budget)
            + ")" + _uncounted(observed, charged) + ". Raise --max-total-tokens and run the command again: the saved "
            "runs stay and only the missing ones are run."}


def _trail(sealed):
    """How many of a task's latest sealed runs on a side, by their numbers, gave no verdict in a row."""
    count = 0
    for number in sorted(sealed, reverse=True):
        if outcome(sealed[number]) != "no_verdict":
            break
        count += 1
    return count


def _measure_side(directory, study, suite, side, manifest, config, ledger, runs, concurrency, budget, cancelled,
                  progress, retry=False):
    """Bring every task of the side to ``runs`` measurements as far as the rules allow; the stops.

    Runs without a verdict are bounded for each task on this side: once its latest NO_VERDICTS
    sealed runs in a row gave none, the task is held and gets no further run, in this command or
    a later one (the count is read from the saved records), while the other tasks go on.
    ``retry`` lets a task that is held when the command starts run again in this command: it gets
    the runs it still misses as any task does, and is held in it after NO_VERDICTS further runs
    without a verdict. A run with a verdict ends the count; without one the next command finds
    the task held again, and the stop says so."""
    label = side["label"]
    source = directory / "sides" / label / "source"
    binding = {"study": "task_effort", "settings_sha256": study["settings"]["settings_sha256"],
               "suite_sha256": study["suite_sha256"], "side": label, "source_snapshot_sha256": manifest["sha256"]}
    private = _private(directory)
    session = {"started": _now(), "finished": None, "runner_version": _runner_version(study["settings"]),
               "nanolize_version": __version__, "runs_started": 0}

    def state(task):
        sealed, opened = _records(directory, label, task, binding)
        valid = sum(outcome(record) != "no_verdict" for record in sealed.values())
        return sealed, opened, valid

    def slots(task, count):
        """The next ``count`` runs of a task: its open ones first, then new numbers."""
        sealed, opened, _ = state(task)
        last = max([*sealed, *opened], default=0)
        return (opened + list(range(last + 1, last + 1 + count)))[:count]

    def one(task, number):
        run_dir = directory / "sides" / label / "runs" / task["id"] / str(number)
        run_binding = {**binding, "task_id": task["id"], "run": number, "task_sha256": _digest(task)}

        try:
            record, stop = _stopped(lambda: (effort.measure_run(task, run_dir, run_binding, source, manifest, config,
                                                                ledger, private), None), ledger)
        except _Cancelled:
            return task, number, None, {"reason": "interrupted", "detail": "The measurement was interrupted."}
        if stop is None and effort._outage_run(run_dir):
            stop = {"reason": "agent_unavailable", "detail": "The agent could not run twice in a row (the record: "
                    + str(run_dir) + "). Check the runner, then run the command again."}
        elif stop is None and _hindered(record):
            stop = {"reason": "environment", "run_reason": _hindered(record),
                    "detail": "The solver of task " + task["id"] + " in run " + str(number) + " on " + label
                    + " could not work in its environment (" + _hindered(record) + "). That is no verdict on the task: "
                    "the run counts nowhere and the task stays open on this side. " + _said(record) + " "
                    + _first_failure(run_dir / "solver") + "What its commands returned is in "
                    + str(run_dir / "solver" / "stdout.ndjson") + ". " + _REFUSED + " Put the environment right and "
                    "run the command again."}
        return task, number, record, stop

    # How many runs without a verdict in a row hold each task: NO_VERDICTS, and for a task that is
    # held when a command that retries starts, as many again.
    limits = {}
    for task in suite["tasks"]:
        behind = _trail(state(task)[0])
        limits[task["id"]] = NO_VERDICTS + (behind if retry and behind >= NO_VERDICTS else 0)

    def held(task):
        """Whether the task gets no further run in this command."""
        return _trail(state(task)[0]) >= limits[task["id"]]

    def left_held(task):
        """Whether the next command will find the task held: what a stop of this command has to say.
        A command that retried a held task raised its limit for itself alone, so a task can be left
        held by a command in which it was not."""
        return _trail(state(task)[0]) >= NO_VERDICTS

    def held_stop(task):
        sealed = state(task)[0]
        behind = _trail(sealed)
        last = [sealed[number] for number in sorted(sealed)][-behind:]
        return {"task": task["id"], "reason": "no_verdicts", "run_reason": reason(last[-1]),
                "detail": ("Task " + task["id"] + " gave no verdict in " + str(behind) + " runs in a row on " + label
                           + " (" + ", ".join(sorted({str(reason(record)) for record in last})) + "), so it is not run "
                           "again there: something other than the task is wrong, and each further run would only "
                           "cost. " + _said(last[-1])).strip() + " The last record: "
                + str(directory / "sides" / label / "runs" / task["id"] / str(max(sealed))) + ". These runs count "
                "nowhere, and the other tasks go on. Once it is put right, run the command again with "
                "--retry-no-verdict."}

    def run_all(jobs):
        """Run ``jobs`` at most ``concurrency`` at a time; once one stops the measurement, start no
        more. A task that is held gets no further run, and one that has a run without a verdict
        behind it no more at a time than would reach its limit."""
        waiting, running, stop = list(jobs), {}, None
        behind = {task["id"]: _trail(state(task)[0]) for task, _ in waiting}
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            try:
                while running or (waiting and stop is None):
                    while waiting and stop is None and len(running) < concurrency:
                        under_way = list(running.values())
                        index = next((at for at, (task, _) in enumerate(waiting)
                                      if behind[task["id"]] == 0
                                      or behind[task["id"]] + under_way.count(task["id"]) < limits[task["id"]]), None)
                        if index is None:
                            break
                        task, number = waiting.pop(index)
                        running[pool.submit(one, task, number)] = task["id"]
                        session["runs_started"] += 1
                    if not running:
                        break  # what still waits belongs to tasks that are held
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        del running[future]
                        task, number, record, ended = future.result()
                        stop = stop or ended
                        if record is not None and progress:
                            progress(label, task["id"], number, record)
                        behind[task["id"]] = _trail(state(task)[0])
                    waiting = [job for job in waiting if behind[job[0]["id"]] < limits[job[0]["id"]]]
            except BaseException:
                cancelled.set()  # a running call is stopped and metered; its run is taken up again later
                for future in running:
                    future.cancel()
                raise
        return stop

    stops = []
    try:
        # What an interrupted measurement left open is metered now, whether or not its run is made again
        # (fewer runs may be asked for than were begun): the budget counts every call that was paid for.
        for task in suite["tasks"]:
            for number in state(task)[1]:
                run_dir = directory / "sides" / label / "runs" / task["id"] / str(number)
                if (run_dir / "binding.json").is_file() and not effort._settle_interrupted(run_dir, ledger):
                    return [{"task": None, "reason": "processes_running", "detail": "Processes of an interrupted "
                             "run still run (" + str(run_dir) + "); run the command again once they ended."}]
                leftover = effort._recorded_root(run_dir)
                if leftover is not None and not config["keep_workspaces"]:
                    effort._remove_tree(leftover)
        # One run of every task first.
        stop = run_all([(task, slots(task, 1)[0]) for task in suite["tasks"] if state(task)[2] == 0 and not held(task)])
        if stop is not None:
            return stops + [{"task": None, **stop}]
        rest, expected, unknown = {}, 0, False
        for task in suite["tasks"]:
            sealed, _, valid = state(task)
            why = _first_stop(sealed)
            if why is not None:
                first = next(record for record in sealed.values() if outcome(record) != "no_verdict")
                stops.append({"task": task["id"], "reason": "first_run_not_completed", "run_reason": why,
                              "detail": ("Task " + task["id"] + " was not completed in its first run on " + label + " ("
                                         + why + "), so it is not run again there: it cannot be done on this copy, or "
                                         "its design is at fault. " + _said(first)).strip()})
            elif held(task) or (valid == 0 and left_held(task)):
                # Held in this command, or left held by it: its one run of a retry gave no verdict again.
                stops.append(held_stop(task))
            elif valid == 0:
                last = list(sealed.values())[-1] if sealed else {}
                why = " (" + str(reason(last)) + ")" if last else ""
                # The sentence counts what happened: the first run, or how many in a row by now.
                begun = ("The first run of task " + task["id"] + " on " + label + " gave no verdict" + why
                         + ": it says nothing of the task, counts nowhere, and the task stays open on this side. "
                         if len(sealed) <= 1 else
                         "Task " + task["id"] + " has had " + str(len(sealed)) + " runs on " + label + " and none with "
                         "a verdict (the last: " + str(reason(last)) + "): they say nothing of the task, count "
                         "nowhere, and the task stays open on this side. ")
                stops.append({"task": task["id"], "reason": "no_verdict", "run_reason": reason(last) if last else None,
                              "detail": (begun + _said(last)).strip() + " Run the command again to repeat it"
                              + ("." if len(sealed) <= 1 else "; after " + str(NO_VERDICTS) + " in a row the task "
                                 "is held.")})
            elif valid < runs:
                cost = _run_cost(sealed)
                unknown = unknown or cost is None
                expected += (runs - valid) * (cost or 0)
                rest[task["id"]] = [(task, number) for number in slots(task, runs - valid)]
        # The tasks take turns, so that no task waits behind all the runs of another.
        rest = [jobs[turn] for turn in range(max(map(len, rest.values()), default=0)) for jobs in rest.values()
                if turn < len(jobs)]
        if rest:
            observed, charged = ledger.spent()
            left = budget - max(observed, charged or 0)
            if not unknown and expected > left:
                return stops + [{"task": None, "reason": "budget_short", "expected_tokens": round(expected),
                                 "remaining_tokens": max(left, 0), "budget": budget,
                                 "detail": "The " + (str(len(rest)) + " runs" if len(rest) > 1 else "one run")
                                 + " still to do " + ("are" if len(rest) > 1 else "is") + " expected to use about "
                                 + _count(expected) + " tokens, each counted as the dearest run of its task so far, and "
                                 + _exact(max(left, 0)) + " of the budget of " + _exact(budget) + " are left"
                                 + _uncounted(observed, charged) + ": none was started. Raise --max-total-tokens to at "
                                 "least " + _exact(budget - left + expected) + " (more if a run costs more than the "
                                 "dearest so far), or ask for fewer --runs."}]
            stop = run_all(rest)
            if stop is not None:
                return stops + [{"task": None, **stop}]
            for task in suite["tasks"]:
                sealed, _, valid = state(task)
                if _first_stop(sealed) is None and 0 < valid < runs:
                    stops.append(held_stop(task) if left_held(task) else {
                        "task": task["id"], "reason": "no_verdict", "detail": str(runs - valid) + " of the "
                        "runs of task " + task["id"] + " on " + label + " gave no verdict and count "
                        "nowhere. Run the command again to replace them."})
        return stops
    finally:
        if session["runs_started"]:  # when the side was measured, and under which version of the runner
            session["finished"] = _now()
            saved = effort._read_sealed(directory / "sides" / label / "side.json")
            effort._save(directory / "sides" / label / "side.json",
                         effort._seal({**saved, "sessions": [*saved["sessions"], session]}))


def _values(records, weights):
    """Each metric's values over the completed runs of a task on a side whose solver reported
    complete usage, and how many completed runs did not."""
    values, unmetered = {name: [] for name in METRICS}, 0
    for record in records:
        if outcome(record) != "completed":
            continue
        solver = record.get("solver") or {}
        categories = (record.get("tokens") or {}).get("solver")
        # Usage that is incomplete, or that names no token at all (a runner that reports nothing real),
        # is no figure: one such run would leave its side without a geometric mean.
        if (solver.get("usage", {}).get("status") != "complete" or not isinstance(categories, dict)
                or sum(categories[name] for name in stats.CATEGORIES) <= 0):
            unmetered += 1
            continue
        values[PRIMARY_METRIC].append(stats.weighted_tokens(categories, weights))
        values["total_tokens"].append(sum(categories[name] for name in stats.CATEGORIES))
        for name in stats.CATEGORIES:
            values[name].append(categories[name])
        if isinstance(solver.get("duration_seconds"), (int, float)):
            values["duration_seconds"].append(solver["duration_seconds"])
    return values, unmetered


def report(study, *, weights=None, budget=None):
    """The study's report, saved as report.json: for each side and task the runs, the completion
    rate and the geometric mean of each metric over the completed runs; for each later side
    against the first, the ratio of each metric with its interval (effort_stats.compare), all
    tasks together (effort_stats.combine) and the runs still needed to see a difference; and what
    the study has spent. ``weights`` recomputes the weighted tokens without changing the study's.
    Starts no agent."""
    directory = Path(study).resolve()
    frozen = _study(directory) if directory.is_dir() else None
    if frozen is None:
        raise ValueError("No task-effort study in " + str(directory) + ": task-effort-measure starts one")
    used = stats.weights({**frozen["weights"], **weights}) if weights is not None else frozen["weights"]
    suite = _frozen_suite(directory, frozen) if frozen["suite_sha256"] is not None else {"tasks": []}
    previous = directory / "report.json"
    if budget is None and previous.is_file():
        budget = (effort._read(previous).get("cost") or {}).get("budget")
    sides, values = [], {}
    for side in _sides(directory):
        label, rows = side["label"], []
        for task in suite["tasks"]:
            sealed, opened = _records(directory, label, task, None)
            kinds = [outcome(record) for record in sealed.values()]
            found, unmetered = _values(sealed.values(), used)
            values[label, task["id"]] = found
            attempts = kinds.count("completed") + kinds.count("not_completed")
            rows.append({
                "id": task["id"], "attempts": attempts, "completed": kinds.count("completed"),
                "completion_rate": kinds.count("completed") / attempts if attempts else None,
                "no_verdict": kinds.count("no_verdict"), "open": len(opened), "unmetered": unmetered,
                "stopped": _first_stop(sealed),
                "not_completed_reasons": sorted({reason(record) for record in sealed.values()
                                                 if outcome(record) == "not_completed"}),
                "metrics": {name: {"runs": len(found[name]), "geometric_mean": stats.geometric_mean(found[name])}
                            for name in METRICS}})
        sessions = side.get("sessions") or []
        sides.append({"label": label, "source": side["source"], "git_head": side["git_head"],
                      "snapshot_sha256": side["snapshot_sha256"],
                      "measured": {"first": sessions[0]["started"], "last": sessions[-1]["finished"]} if sessions else None,
                      "runner_versions": sorted({item["runner_version"] for item in sessions if item.get("runner_version")}),
                      "no_verdict": sum(row["no_verdict"] for row in rows), "tasks": rows})
    comparisons = [_comparison(sides[0], other, suite, values) for other in sides[1:]]
    ledger = effort._read_sealed(directory / "usage.json") if (directory / "usage.json").is_file() else {"calls": {}}
    calls = list(ledger["calls"].values())
    spent = {role: sum(call.get("tokens") or 0 for call in calls if call["role"] == role)
             for role in ("examiner", "solver", "judge")}
    # A judge's call that used no token is a program that ran the checks: no session, and no cost to name.
    sessions = [call for call in calls if not (call["role"] == "judge" and call.get("tokens") == 0)]
    costs = [call["cost_usd"] for call in sessions if call.get("cost_usd") is not None]
    settings = frozen["settings"]
    result = {
        "schema_version": 1, "operation": "task_effort_report", "generated": _now(), "study": str(directory),
        "settings": {"model": settings["model"], "reasoning_effort": settings["reasoning_effort"],
                     "runner": "owner" if settings["runner_argv"] is not None else "codex",
                     "grading": ("programmatic" if settings["check_runner_argv"] else settings["grading"])},
        "primary_metric": frozen["primary_metric"], "weights": used, "study_weights": frozen["weights"],
        "tasks": [{"id": task["id"], "type": task["type"], "title": task["title"]} for task in suite["tasks"]],
        "suite": frozen["design"]["source"] if frozen["suite_sha256"] is not None else None,
        "sides": sides, "comparisons": comparisons,
        "cost": {"examiner_tokens": spent["examiner"], "solver_tokens": spent["solver"], "judge_tokens": spent["judge"],
                 "total_tokens": sum(spent.values()), "budget": budget,
                 # What the budget counts: a call that ended without usage as the largest call of its role.
                 "counted_tokens": effort._charge(calls),
                 "calls_without_usage": sum(not call.get("usage_complete") for call in calls),
                 "categories": {name: sum((call.get("categories") or {}).get(name, 0) for call in calls)
                                for name in stats.CATEGORIES},
                 "calls": len(calls), "sessions": len(sessions),
                 "reported_cost_usd": round(sum(costs), 6) if costs else None,
                 "calls_with_reported_cost": len(costs)},
        "limitations": LIMITATIONS}
    effort._save(directory / "report.json", result)
    return result


def _comparison(first, second, suite, values):
    """``second`` ÷ ``first``: every task's ratios, the tasks together, and what to say beside them."""
    tasks, excluded, spreads, notes = [], [], [], []
    rows = {side["label"]: {row["id"]: row for row in side["tasks"]} for side in (first, second)}
    for task in suite["tasks"]:
        pair = [values[side["label"], task["id"]] for side in (first, second)]
        if not all(found[PRIMARY_METRIC] for found in pair):
            missing = [side["label"] for side, found in zip((first, second), pair) if not found[PRIMARY_METRIC]]
            excluded.append({"id": task["id"], "sides": missing})
            continue
        tasks.append({"id": task["id"], "metrics": {name: stats.compare(pair[0][name], pair[1][name])
                                                     for name in METRICS}})
        spreads.append(stats.pooled_variance([pair[0][PRIMARY_METRIC], pair[1][PRIMARY_METRIC]]))
    combined = {name: stats.combine([task["metrics"][name] for task in tasks]) for name in METRICS} if tasks else None
    rates = []
    for side in (first, second):
        attempts = sum(row["attempts"] for row in side["tasks"])
        rates.append(Fraction(sum(row["completed"] for row in side["tasks"]), attempts) if attempts else None)
    if None not in rates and abs(rates[0] - rates[1]) >= RATE_GAP:
        notes.append("completion_rates_differ")
    lost = [sum(row["no_verdict"] for row in side["tasks"]) for side in (first, second)]
    if lost[0] != lost[1]:
        notes.append("no_verdict_runs_differ")
    if excluded:
        notes.append("tasks_left_out")
    days = [{stamp[:10] for stamp in (side["measured"] or {}).values() if stamp} for side in (first, second)]
    versions = [side["runner_versions"] for side in (first, second)]
    if all(days) and (len(days[0] | days[1]) > 1):
        notes.append("measured_on_different_days")
    if versions[0] != versions[1]:
        notes.append("runner_versions_differ")
    if (first["git_head"] is None) != (second["git_head"] is None):
        notes.append("snapshot_rules_differ")
    now = [sorted({rows[side["label"]][task["id"]]["metrics"][PRIMARY_METRIC]["runs"] for task in tasks})
           for side in (first, second)]
    return {"first": first["label"], "second": second["label"], "tasks": tasks, "combined": combined,
            "excluded": excluded, "completion_rates": [None if rate is None else float(rate) for rate in rates],
            "no_verdict_runs": lost,
            "runs_needed": stats.runs_needed(spreads),
            "runs_now": [[counts[0], counts[-1]] for counts in now] if tasks else None, "notes": notes}


def _exact(number):
    """A token count to the last token, rounded up: a figure a sentence asks for must be enough."""
    return format(math.ceil(number), ",")


def _count(number):
    """A token count as a person reads it: 61,200 or 6.05M."""
    number = float(number)
    return ("%.2fM" % (number / 1e6)).replace(".00M", "M") if number >= 1e6 else format(round(number), ",")


def _duration(seconds):
    seconds = round(seconds)
    return (str(seconds // 60) + " min %02d s" % (seconds % 60)) if seconds >= 60 else str(seconds) + " s"


_NAMES = {PRIMARY_METRIC: "weighted tokens", "total_tokens": "total tokens", "uncached_input": "uncached input",
          "cached_input": "cached input", "cache_write": "cache write", "output": "output", "duration_seconds": "time"}
_NOTES = {
    "completion_rates_differ": "The completion rates of the two sides differ: the token figures compare only the runs "
                               "each side completed.",
    "no_verdict_runs_differ": "The two sides differ in their runs without a verdict, which are in no rate and no "
                              "token figure: see why those runs gave none before reading the comparison.",
    "tasks_left_out": "A task with no completed, metered run on a side is listed apart and is in no ratio.",
    "measured_on_different_days": "The two sides were measured on different days: the model or the agent command "
                                  "line may have changed between them.",
    "runner_versions_differ": "The two sides were measured under different versions of the agent command line.",
    "snapshot_rules_differ": "One side is a Git repository and the other a plain directory: the first was frozen "
                             "without the files Git ignores, the second with every file it holds.",
}


def _reading(found):
    """What a ratio and its interval say, in words: a saving, a higher cost, or no difference seen."""
    if found["ratio"] is None:
        return "no ratio (a run of a side reported none)"
    text = "%.2f" % found["ratio"]
    if found["low"] is None:
        return text + "   too few runs for an interval (%d completed runs a side are needed)" % stats.MIN_RUNS
    text += "   95%% interval %.2f – %.2f   " % (found["low"], found["high"])

    def percent(share):
        """A whole percent, and a tenth where a whole one would read as none."""
        share *= 100
        return ("%.0f%%" if share >= 0.95 or share < 0.05 else "%.1f%%") % share
    if found["reading"] == "lower":
        return text + "saves %s (interval %s to %s)" % (
            percent(1 - found["ratio"]), percent(1 - found["high"]), percent(1 - found["low"]))
    if found["reading"] == "higher":
        return text + "costs %s more (interval %s to %s)" % (
            percent(found["ratio"] - 1), percent(found["low"] - 1), percent(found["high"] - 1))
    return text + "no difference seen"


def render(result):
    """The report as text for a terminal."""
    settings, tasks = result["settings"], {task["id"]: task for task in result["tasks"]}
    kinds = [kind for kind in TASK_TYPES if any(task["type"] == kind for task in result["tasks"])]
    lines = ["Suite: %d task%s (%s) · model %s%s · primary metric: weighted tokens" % (
        len(tasks), "" if len(tasks) == 1 else "s", ", ".join(kinds) or "not frozen yet", settings["model"],
        " / " + settings["reasoning_effort"] if settings["reasoning_effort"] else "")]
    if result["weights"] != result["study_weights"]:
        lines.append("Weights of this report (not the ones the study froze): " + ", ".join(
            name.replace("_", " ") + " " + format(result["weights"][name], "g") for name in stats.CATEGORIES))
    width = max([len(side["label"]) for side in result["sides"]] + [9]) + 2
    for task in result["tasks"]:
        lines += ["", "Task %s (%s): %s" % (task["id"], task["type"], task["title"]),
                  " " * width + "%-22s%-18s%-15s%s" % ("completed / attempts", "weighted tokens", "total tokens", "time")]
        for side in result["sides"]:
            row = next(item for item in side["tasks"] if item["id"] == task["id"])
            cells = [row["metrics"][name]["geometric_mean"] for name in (PRIMARY_METRIC, "total_tokens", "duration_seconds")]
            lines.append(side["label"].ljust(width) + "%-22s%-18s%-15s%s" % (
                # Runs without a verdict stand beside the rate they are not in.
                "%d / %d" % (row["completed"], row["attempts"])
                + ("  +%d no verdict " % row["no_verdict"] if row["no_verdict"] else ""),
                "–" if cells[0] is None else _count(cells[0]), "–" if cells[1] is None else _count(cells[1]),
                "–" if cells[2] is None else _duration(cells[2])))
            extra = []
            if row["stopped"]:
                extra.append("not run again after its first run was not completed (" + row["stopped"] + ")")
            elif row["not_completed_reasons"]:
                extra.append("not completed: " + ", ".join(row["not_completed_reasons"]))
            if row["no_verdict"]:
                extra.append("%d run%s without a verdict, counted nowhere" % (row["no_verdict"], "" if row["no_verdict"] == 1 else "s"))
            if row["unmetered"]:
                extra.append("%d completed run%s without usable usage, in no token or time figure" % (
                    row["unmetered"], "" if row["unmetered"] == 1 else "s"))
            if extra:
                lines.append(" " * width + "; ".join(extra))
        lines.append("(each cell is the geometric mean of the completed runs)")
    for found in result["comparisons"]:
        lines += ["", "%s ÷ %s" % (found["second"], found["first"])]
        several = len(found["tasks"]) > 1
        for task in found["tasks"] if several else []:
            lines.append("  task " + task["id"])
            lines += ["    %-17s%s" % (_NAMES[name], _reading(task["metrics"][name]))
                      for name in (PRIMARY_METRIC, "total_tokens")]
        if found["combined"]:
            if several:
                lines.append("  all %d tasks, each with the same weight" % len(found["tasks"]))
            for name in METRICS:
                # A metric some task has no ratio for rests on fewer tasks than the heading says.
                rests = found["combined"][name]["tasks"]
                lines.append(("    " if several else "  ") + "%-17s%s" % (_NAMES[name], _reading(found["combined"][name]))
                             + (" (over %d of the %d tasks)" % (rests, len(found["tasks"]))
                                if several and 0 < rests < len(found["tasks"]) else ""))
        for item in found["excluded"]:
            lines.append("  task %s is in no ratio: no completed, metered run on %s" % (item["id"], " and ".join(item["sides"])))
        needed = found["runs_needed"]
        if needed:
            now = [str(low) if low == high else "%d to %d" % (low, high) for low, high in found["runs_now"]]
            lines.append("  At the spread measured so far, seeing a difference of 10%% / 20%% / 30%% with 80%% power takes "
                         "about %d / %d / %d runs a side (now %s)." % (
                             needed["runs"]["10"], needed["runs"]["20"], needed["runs"]["30"], " and ".join(now)))
        lost = found.get("no_verdict_runs") or [0, 0]
        if any(lost):
            lines.append("  Runs without a verdict, in no figure: %s %d, %s %d." % (
                found["first"], lost[0], found["second"], lost[1]))
        lines += ["  Note: " + _NOTES[note] for note in found["notes"]]
        pair = [side for side in result["sides"] if side["label"] in (found["first"], found["second"])]
        # A side that a command began and that has no run yet was not measured on any day.
        ran = all(any(row["attempts"] or row["no_verdict"] for row in side["tasks"]) for side in pair)
        if ran and all(side["measured"] for side in pair) and "measured_on_different_days" not in found["notes"]:
            same = pair[0]["runner_versions"] and pair[0]["runner_versions"] == pair[1]["runner_versions"]
            lines.append("  Both sides were measured on the same day%s." % (
                " under the same version of the agent command line" if same else ""))
    cost = result["cost"]
    lines += ["", "Spent: design %s, solving %s, grading %s, together %s tokens%s" % (
        _count(cost["examiner_tokens"]), _count(cost["solver_tokens"]), _count(cost["judge_tokens"]),
        _count(cost["total_tokens"]), " (budget %s)" % _count(cost["budget"]) if cost["budget"] else "")]
    if cost["counted_tokens"] is not None and cost["counted_tokens"] > cost["total_tokens"]:
        lines.append("The budget counts %s: %d call%s ended without reporting %s usage and %s counted as the largest "
                     "call of %s role." % ((_count(cost["counted_tokens"]), cost["calls_without_usage"])
                                          + (("", "its", "is", "its") if cost["calls_without_usage"] == 1
                                             else ("s", "their", "are", "their"))))
    if cost["reported_cost_usd"] is not None:
        lines.append("The runner named a cost for %d of %d sessions: %.2f USD together (for reference)." % (
            cost["calls_with_reported_cost"], cost["sessions"], cost["reported_cost_usd"]))
    measured = [side for side in result["sides"] if any(row["attempts"] for row in side["tasks"])]
    if not measured:
        lines.append("Nothing is measured yet.")
    elif len(result["sides"]) == 1:
        lines.append("One side is measured. Measure another copy into this study to get a ratio.")
    return "\n".join(lines)
