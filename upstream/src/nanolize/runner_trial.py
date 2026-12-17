# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One small real call of each runner a job was given, before any work depends on it.

A broken runner shows only at its first real call, and a job calls its author for the first time
after its whole freeze: hours in, for a large original. ``trial`` calls every runner of a job's
settings that is not nanolize's built-in codex command once, the way the job will call it: the
author's as execution._run_runner starts it, the controller's with the controller's own runner
settings and answer schema, the test designers' through
effort_runner.run_agent. Each call gets a fixed prompt that names no file of any project and a
temporary empty workspace, which is deleted afterwards and is never a job's authoring workspace.

Three things are checked for each runner: its session starts and ends with success, its answer
comes back in the form the job requires, and it reports its usage. A runner that fails is a
record of the result, never an exception.

``try_runners`` is the command and the MCP tool (nanolize runner-trial, try_runners): the trial
for the settings a review takes, without a repository or a job. ``at_job_start`` is a job's first
step when its owner asked for the trial (ExecutionController's runner_trial): each result is an
event of the job, and a failure stops the job before anything was prepared, in the pause a resume
continues (execution.RunnerTrialFailed).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from . import codex_boundary, effort_runner, prompts, rewrite
from . import execution as ex
from .repair_policy import ANSI_SEQUENCE
from .verification import _require_execution

# In a job directory: its latest trial, with what each failing runner printed last. While a trial
# runs the record says so and names the trial's temporary directory, so what a killed worker left
# can be found (interrupted, release).
RECORD = "runner-trial.json"
FILE = "nanolize-trial.txt"  # the file the author's trial prompt asks for
TIMEOUT = 300.0  # seconds one trial call may take
PREFIX = "nanolize-runner-trial-"  # a trial's temporary directory; codex_trust.AUTHORING names its workspaces
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ok"],
          "properties": {"ok": {"type": "boolean"}}}  # a role's answer: one field
PAYLOAD = {"trial": True}  # the last line of a role's prompt, where a job's payload stands
TOOL = "get_knowledge"  # the read-only job tool a controller's trial answer names; the call is never made
LINES, LINE, TAIL = 5, 300, 1 << 16  # lines kept of what a failing runner printed last, characters of each, bytes read
# The runners a job has, in the order it first needs them, as its events and messages name them.
LABELS = {"author": "author's runner", "controller": "controller's runner",
          "check_validation": "test designers' runner"}
# Why a runner did not pass, in nanolize's own words: these go into a job's public record, what
# the runner printed does not.
REASONS = {
    "not_started": "it could not be started",
    "session_failed": "its session ended with an error",
    "timed_out": "its session did not end within the trial's time limit",
    "output_limit": "it printed more than one call may",
    "cleanup_pending": "it left processes running",
    "inputs_changed": "it changed the files it was given to read",
    "workspace_changed": "it changed its read-only workspace",
    "no_answer": "it ended without the answer the prompt asked for",
    "invalid_answer": "its answer does not have the required form",
    "no_usage": "it reported no usage",
    "trial_error": "the trial could not be made",
}


def settings(runner_argv=None, strategy="controller", controller_policy=None, check_validation=None):
    """The part of a job's configuration that names its runners, from the settings a review takes.

    Each setting is normalized as ExecutionController normalizes it, so what a review would refuse
    (a controller without a runner under a job runner that is not codex, an unknown key) is
    refused here in the same words, before any runner is called."""
    from .leaf_test_validity import validate_policy
    from .strategies import normalize as normalize_strategy
    runner = ex._runner_argv(runner_argv)
    config = {"runner_argv": runner}
    chosen = normalize_strategy(strategy, controller_policy, runner)
    if chosen["name"] != "fixed":  # as a job's configuration: a fixed job has no strategy entry
        config["strategy"] = chosen
    policy = validate_policy(check_validation)
    if policy is not None:
        config["check_validation"] = policy
    return config


def _roles(config):
    """name -> whether the role has a command of its owner's, for every runner the job's settings
    use; False is nanolize's built-in codex command, which is never tried."""
    def given(argv):
        return argv is not None and list(argv) != effort_runner.default_runner()

    strategy, policy = config.get("strategy") or {}, config.get("check_validation") or {}
    codex = Path(config["runner_argv"][0]).name == "codex"
    found = {"author": list(config["runner_argv"]) != ex.DEFAULT_RUNNER}
    if strategy.get("name") == "controller":
        found["controller"] = given(strategy.get("runner_argv"))
    # Without a command of their own the designers run codex under a codex job runner, and do
    # not run at all under another (execution._leaf_runner). A job, whose configuration holds its
    # manifest, calls them only for a manifest with a knowledge library: without one it designs
    # no tests (execution._freeze_designed_tests), so there is no runner of theirs to try.
    library = "manifest" not in config or isinstance((config["manifest"] or {}).get("knowledge"), dict)
    if (library and policy.get("design")
            and (policy.get("runner_argv") is not None or codex)):
        found["check_validation"] = given(policy.get("runner_argv"))
    return found


def planned(config):
    """The runners a trial of ``config`` (a job's configuration, or settings()) calls, by name."""
    return [name for name, own in _roles(config).items() if own]


def author_prompt():
    """What the author's trial reads on its standard input."""
    return prompts.render("author.trial", file=FILE)


def controller_prompt():
    """What the controller's trial reads: its instructions, then a payload line where a round's
    context stands. The tool it is asked to name is one the answer schema permits."""
    from .strategies.controller import answer_schema
    names = answer_schema()["properties"]["calls"]["items"]["properties"]["tool"]["enum"]
    return (prompts.render("controller.trial", tool=TOOL if TOOL in names else names[0])
            + "\n" + json.dumps(PAYLOAD))


def role_prompt():
    """What a test designer's trial reads: its instructions, then a
    payload line where a job's payload stands."""
    return prompts.text("shared.trial") + "\n" + json.dumps(PAYLOAD)


def _clean(text):
    """One line of what a runner printed: no terminal escapes or control characters, bounded."""
    return " ".join(ex._CONTROL_CHARACTER.sub(" ", ANSI_SEQUENCE.sub("", text)).split())[:LINE]


def _last_lines(*paths):
    """What a runner printed last, from the end of its output files: the messages of its error
    events when it reports events (an error event, a failed turn, the result of a failed
    session), then its last lines of text; the last lines of any kind when it has neither."""
    said, plain, events = [], [], []
    for path in paths:
        try:
            with Path(path).open("rb") as stream:
                stream.seek(max(0, stream.seek(0, os.SEEK_END) - TAIL))
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in filter(str.strip, lines):
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                plain.append(line)
                continue
            events.append(line)
            error, kind = event.get("error"), event.get("type")  # of any JSON type: the runner's own line
            if kind in ("error", "turn.failed") or (kind == "result" and event.get("is_error") is True):
                parts = (event.get("message"), error if isinstance(error, str) else (error or {}).get("message")
                         if isinstance(error, dict) else None, event.get("result"))
                said.append(" ".join(part for part in parts if isinstance(part, str)))
    chosen = said[-LINES:]
    chosen += plain[max(0, len(plain) - (LINES - len(chosen))):]
    return [line for line in map(_clean, chosen or events[-LINES:]) if line]


def _result(session, answer, usage, reported, reason, exit_code, outputs):
    """One runner's record: the three checks, why it did not pass (the first check that failed)
    and, when it did not, what it printed last."""
    ok = session and answer and reported and reason is None
    if not ok and reason is None:
        reason = "session_failed" if not session else "no_answer" if not answer else "no_usage"
    return {"ok": ok, "checks": {"session": session, "answer": answer, "usage": reported}, "usage": usage,
            "exit_code": exit_code, "reason": reason, "errors": [] if ok else _last_lines(*outputs)}


def _author(config, directory, timeout, guard):
    """The author's trial: started as execution._run_runner starts a job's author (the owner's
    argv with the workspace's paths, the workspace as working directory, the prompt on standard
    input, the output in a log the usage is read from), in a fresh empty authoring repository."""
    workspace, log = directory / "workspace", directory / "runner.log"
    workspace.mkdir()
    try:
        rewrite.init_authoring_repository(workspace)
    except RuntimeError as error:
        if not str(error).startswith("Git operation failed"):
            raise  # not git's: a stop raised into this thread while git ran (see trial)
        raise _Unprepared() from error
    control = workspace / rewrite.CONTROL
    control.mkdir(mode=0o700)
    # Where a job's contract stands: an adapter that opens {plan_path} finds a file.
    (control / "contract.json").write_text(json.dumps({"schema_version": 1, **PAYLOAD}) + "\n")
    paths = rewrite.runner_paths(workspace)
    # A job's own stops and deadline when a job runs the trial; this call's alone otherwise.
    limits = {"job_dir": str(directory), "deadline_epoch": time.time() + timeout + 3600, **config,
              "runner_timeout": timeout}
    try:
        # The author's trial of a job of a local pair runs while the draft job starts: its session is told
        # to leave other processes alone, as every author of such a job is.
        told = author_prompt() + ("\n" + prompts.text("shared.other_processes") + "\n" if _beside(config) else "")
        code = ex._run_author(limits, time.time() + timeout, workspace, log, paths, told,
                              rewrite.control_snapshot(workspace), ex._replace(config["runner_argv"], paths))
    except ex.CheckpointInvalid:  # the contract's place was written to
        return _result(False, False, ex._runner_usage(log, 0), False, "inputs_changed", None, [log])
    usage = ex._runner_usage(log, 0)
    written = workspace / FILE
    # The job's reader says "reported" for any usage event, also one whose counts are all zero (a
    # session that ended before its first model call closes with one): a count of zero is no usage.
    return _result(code == 0, written.is_file() and not written.is_symlink(), usage,
                   usage is not None and usage["tokens"] > 0,
                   "timed_out" if code == ex.TIME_LIMITED else None, code, [log])


def _beside(config):
    """How the local pair of the job ``config`` keeps its sessions' processes apart, for the job's
    trial of its runners (None for any other job, and for a trial before a job): a trial's
    records lie in a temporary directory, so effort_runner.run_agent cannot read it from the job
    there, and a trial that started its sessions otherwise than the job will would prove
    nothing of them (a Codex session of an isolated pair is started in a process space)."""
    from . import pair
    return config[pair.KEY].get(pair.PROCESSES, pair.BY_INSTRUCTION) if pair.here(config) else None


def _agent(role, runner, schema, prompt, directory, timeout, guard, read_only=False, private=(), beside=None):
    """A role's trial through effort_runner.run_agent, as a job calls the role: the receipt says
    how the session ended, holds the answer once it satisfies ``schema`` and the usage the
    runner's events reported. ``read_only``: the workspace must be left as it was (a controller's).
    ``private``: what the harness keeps from the session, a job's when a job makes the trial.
    ``beside``: the job's local pair's way with processes (_beside)."""
    workspace, run = directory / "workspace", directory / "run"
    workspace.mkdir()
    try:
        receipt = effort_runner.run_agent(role, workspace, prompt, schema, run,
                                          config={**runner, "run_timeout": timeout}, guard=guard, private=private,
                                          beside=beside)
    except TimeoutError:  # its supervisor overran cleanup; the receipt is saved
        receipt = effort_runner.recover_receipt(run) or {"status": "timeout"}
    status, usage = receipt.get("status"), receipt.get("usage") or {}
    changed = False
    if read_only:
        try:
            changed = bool(rewrite.authoring_snapshot(workspace))
        except (OSError, ValueError):  # a link or an unreadable file the agent left
            changed = True
    reason = ("workspace_changed" if changed
              else None if status == "completed"
              else "timed_out" if status == "timeout"
              else status if status in ("output_limit", "cleanup_pending")
              else ("invalid_answer" if (run / "result.json").exists() else "no_answer") if status == "invalid_result"
              else "session_failed")
    record = _result(status in ("completed", "invalid_result", "cleanup_pending"),
                     isinstance(receipt.get("result"), dict) and not changed,
                     {"status": usage.get("status"), "tokens": usage.get("total_tokens"),
                      **{key: usage[key] for key in ("input_tokens", "output_tokens", "cached_input_tokens", "reason")
                         if usage.get(key) is not None}} if usage else None,
                     # As for the author: a complete count of zero tokens is no usage.
                     usage.get("status") == "complete" and (usage.get("total_tokens") or 0) > 0,
                     reason, receipt.get("exit_code"),
                     [run / "stdout.ndjson", run / "stderr.log", run / "supervisor-error.txt"])
    if reason == "invalid_answer" and isinstance(receipt.get("error"), str):
        record["errors"] = [_clean(receipt["error"]), *record["errors"]][:LINES]  # what the schema check found
    return record


def _controller(config, directory, timeout, guard):
    """The controller's trial: its own runner settings and the answer schema of a round (the job's:
    the tools its controller sees). An answer without calls must delegate, so the prompt asks for
    one call of a read-only tool and follow null; nothing of the answer is run."""
    from .strategies import controller
    return _agent("controller", controller._runner(config["strategy"], config),
                  controller.answer_schema(config), controller_prompt(), directory, timeout, guard,
                  read_only=True, private=codex_boundary.private_paths(config), beside=_beside(config))


def _check_validation(config, directory, timeout, guard):
    """The trial of the runner of the test designers and their reviewers."""
    runner = effort_runner.normalize_runner_config({"runner_argv": config["check_validation"]["runner_argv"]})
    return _agent("test_designer", runner, SCHEMA, role_prompt(), directory, timeout, guard,
                  private=codex_boundary.private_paths(config), beside=_beside(config))


_CALLS = {"author": _author, "controller": _controller, "check_validation": _check_validation}


def _command(config, name):
    """The owner's command of the tried runner ``name``."""
    return (config["runner_argv"] if name == "author" else config["strategy"]["runner_argv"] if name == "controller"
            else config["check_validation"]["runner_argv"])


class _Unprepared(Exception):
    """A runner's workspace could not be prepared (its cause says why): the trial's own error."""


def _unmade(error):
    """The record of a runner whose trial could not be made: an error of the trial's own (no place
    for a workspace), which says nothing about the runner."""
    return {**_result(False, False, None, False, "trial_error", None, []),
            "errors": [_clean(type(error).__name__ + ": " + str(error))]}


def _timeout(value):
    if value is None:
        return TIMEOUT
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 3600:
        raise ValueError("timeout must be a number of seconds from 1 to 3600")
    return float(value)


def trial(config, *, timeout=None, guard=None, each=None, made=None):
    """Try every runner planned(config) names, one after another; never raises for one that fails.

    Returns {"status": "passed" or "failed", "runners": one record for each tried runner (runner,
    ok, seconds, the three checks, usage, exit_code, reason and, when it did not pass, errors:
    what it printed last), "not_tried": the runners that are nanolize's built-in codex command}.
    ``guard`` (a job's) may raise the job's stops, which pass through; ``each`` receives every
    record as it is made, and ``made`` the trial's temporary directory before any runner is called."""
    timeout, roles = _timeout(timeout), _roles(config)
    names, records = [name for name, own in roles.items() if own], []
    base = unmade = None
    try:
        base = Path(tempfile.mkdtemp(prefix=PREFIX)) if names else None
        if made and base is not None:
            made(base)
    except OSError as error:
        # No place for the workspaces (a full disk or quota): a result like a runner's failure,
        # so the command reports it and a job waits for its owner instead of failing.
        unmade = error
    try:
        for name in names:
            started = time.monotonic()
            try:
                if unmade is not None:
                    raise unmade
                directory = base / name
                directory.mkdir()
            except OSError as error:
                found = _unmade(error)
            else:
                try:
                    found = _CALLS[name](config, directory, timeout, guard)
                except ex.JobStopped:  # the job was cancelled or ran out of time: no result of a runner
                    raise
                except _Unprepared as error:
                    found = _unmade(error.__cause__)
                except Exception as error:
                    # A runner that cannot even be started is a failed runner. In a job (``guard``)
                    # nothing else is: whatever else is raised here is the worker's own stop (its
                    # watchdog gave up), raised into this thread while the runner was called. It
                    # is no result of a runner, and no further runner is called after it.
                    if guard is not None and not isinstance(error, OSError):
                        raise
                    found = {**_unmade(error), "reason": "not_started" if isinstance(error, OSError) else "trial_error"}
            records.append({"runner": name, "seconds": round(time.monotonic() - started, 3), **found})
            if each:
                each(records[-1])
    finally:
        if base is not None:
            if any(Path(_command(config, name)[0]).name == "codex" for name in names):
                # Codex records each --cd folder as trusted in the owner's config: this trial's
                # workspaces leave it again, as a job's authoring folder does (execution._run_author).
                from .codex_trust import forget_job_trust
                forget_job_trust([base])
            shutil.rmtree(base, ignore_errors=True)
    return {"schema_version": 1, "operation": "runner_trial",
            "status": "passed" if all(record["ok"] for record in records) else "failed", "runners": records,
            "not_tried": [name for name, own in roles.items() if not own]}


def try_runners(runner_argv=None, strategy="controller", controller_policy=None, check_validation=None,
                timeout=None, allow_execution=False):
    """The trial for the settings a review takes, without a repository or a job (see trial).

    It launches the owner's runners, so it needs the owner's authorization like every operation
    that does. Settings a review would refuse are refused before any runner is called."""
    _require_execution(allow_execution)
    return trial(settings(runner_argv, strategy, controller_policy, check_validation),
                 timeout=_timeout(timeout))


def said(record):
    """One runner's result as a sentence of nanolize's own (no word of the runner's)."""
    label = "The " + LABELS[record["runner"]]
    if record["ok"]:
        return label + " passed its trial call (" + str(round(record["seconds"])) + " s)."
    why = REASONS[record["reason"]]
    if record["reason"] == "session_failed" and type(record.get("exit_code")) is int:
        why = "its session ended with exit status " + str(record["exit_code"])
    return label + " did not pass its trial call: " + why + "."


def _recorded(job_dir):
    try:
        record = ex._read(Path(job_dir) / RECORD)
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def passed(job_dir):
    """Whether the job in ``job_dir`` has a trial on record that every tried runner passed."""
    return _recorded(job_dir).get("status") == "passed"


def interrupted(job_dir):
    """Whether the job's latest trial never ended: its worker stopped in the middle of it."""
    return _recorded(job_dir).get("status") == "running"


def release(config):
    """Remove the temporary directory a trial of the job left behind when its worker was killed in
    the middle of it, with the Codex trust entries of its workspaces. Called before the job's next
    trial and when its owner releases the job's resources (ExecutionController.cleanup); the
    runner the trial was calling is ended with the worker's other processes (a resume, a
    cancellation and a cleanup end them). Only a directory the job's own record names and a trial
    made is removed: a real directory with a trial's name."""
    path = _recorded(config["job_dir"]).get("workspace")
    if not isinstance(path, str) or not Path(path).name.startswith(PREFIX) or Path(path).is_symlink():
        return
    if any(Path(_command(config, name)[0]).name == "codex" for name in planned(config)):
        from .codex_trust import forget_job_trust
        forget_job_trust([path])
    shutil.rmtree(path, ignore_errors=True)


def at_job_start(config):
    """A job's first step when its owner asked for the trial, before anything is prepared.

    Each result is an event of the job. When a runner does not pass, the job stops
    (execution.RunnerTrialFailed) and its worker leaves it paused: nothing was done before the
    trial, so nothing is lost, and a resume runs the trial again. Once every tried runner
    passed, later launches of the job make no further trial. What a failing runner printed
    last stays in the job's private record (RECORD); the events say which runner failed and how."""
    job_dir = Path(config["job_dir"])
    names = planned(config)
    if config.get("runner_trial") is not True or not names or passed(job_dir):
        return
    def running(base):
        ex._save(job_dir / RECORD, {"schema_version": 1, "operation": "runner_trial", "status": "running",
                                    "workspace": str(base), "time": ex._now()})

    try:
        release(config)  # what an earlier trial left when its worker was killed in the middle of it
        ex._event(job_dir, "preparing", "Trying the job's runners with one small call each before anything is "
                  "prepared: the " + ", the ".join(LABELS[name] for name in names) + ".")
        result = trial(config, timeout=max(1.0, min(TIMEOUT, ex._deadline(config) - time.time())),
                       guard=lambda: ex._guard(config), made=running,
                       each=lambda record: ex._event(job_dir, "preparing", said(record)))
        ex._save(job_dir / RECORD, {**result, "time": ex._now()})
    except OSError as error:
        # The trial's own bookkeeping failed (an event or its record could not be written). That is
        # no reason for the job to end: nothing was done, so it waits as after a failed runner.
        raise ex.RunnerTrialFailed("The trial of the job's runners could not be made ("
                                   + type(error).__name__ + ").", ["trial_error"]) from error
    failed = [record for record in result["runners"] if not record["ok"]]
    if failed:
        raise ex.RunnerTrialFailed(" ".join(map(said, failed)), [record["reason"] for record in failed])
