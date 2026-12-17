# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, independently executed task checks under an owner's fixed argv.

No model is invoked by this grader. The normal task supervisor owns its process
tree and records timeout, output limits and cleanup just as for an agent run.
Generated task contracts supply check data, never executable argv or permissions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys

from .verification import _run_process, is_argv

# One interpreter-name rule for configuring the owner runner and for reading the
# executed command evidence back, so an accepted runner can also prove a pass.
# runtime_guard.PYTHON_NAME is broader (pypy, any letter case, non-ASCII digits),
# which a task check runner must not accept.
PYTHON_INTERPRETER = re.compile(r"python(?:[0-9]+(?:\.[0-9]+)*)?(?:\.exe)?")
# The isolated grader process imports this package from its own source tree.
_WORKER = ("import sys; sys.path.insert(0, sys.argv[1]); "
           "from nanolize.effort_grading import _worker; _worker(sys.argv[2])")


def validate_check_runner(argv):
    """Only an explicitly supplied isolated Python launcher is supported."""
    if not is_argv(argv) or len(argv) < 4:
        raise ValueError("check_runner_argv must be an owner-supplied Python argv list")
    if not PYTHON_INTERPRETER.fullmatch(Path(argv[0]).name):
        raise ValueError("Task check runner must explicitly select a Python interpreter")
    if argv[-2:] != ["{acceptance_runner}", "{check_path}"]:
        raise ValueError("Task check runner must end with {acceptance_runner}, {check_path}")
    if "-I" not in argv[1:-2] or any(flag not in {"-I", "-B", "-u"} for flag in argv[1:-2]):
        raise ValueError("Task check runner requires isolated Python; wrappers and optimization are forbidden")
    executable = argv[0].replace("{worktree}", "WORKTREE")
    if "{" in executable or "}" in executable:
        raise ValueError("Only {worktree} may occur in the check interpreter path")
    return list(argv)


def timeouts(config, count):
    """Each check's timeout, and the grading supervisor's: every one of ``count``
    checks may use its own in full, plus a margin for the grader's setup."""
    check = min(config["run_timeout"], config.get("judge_timeout", 120))
    return check, check * count + 10


def run_checks(workspace, checks, answer, run_dir, config, guard=None):
    """Return an ordinary judge receipt, with genuinely zero model-token usage."""
    from . import effort_runner
    from .effort_schema import JUDGE_SCHEMA, relative_path
    from .execution_backends import save_record

    argv = validate_check_runner(config.get("check_runner_argv"))
    root = Path(workspace).resolve(strict=True)
    interpreter = _interpreter(argv[0].replace("{worktree}", str(root)), root)
    if not checks:
        raise ValueError("A task needs at least one frozen acceptance check")
    names = []
    for check in checks:
        name = check.get("path")
        if not relative_path(name) or not name.endswith(".py"):
            raise ValueError("Invalid frozen task check path")
        names.append(".task-effort/checks/" + name)
    launcher = ".task-effort/runner/acceptance.py"
    expected = {}
    for name in [launcher, *names]:
        path = root / name
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise ValueError("Frozen task check crosses its workspace boundary")
        expected[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    timeout, supervisor = timeouts(config, len(names))
    payload = {"argv": argv, "interpreter": interpreter, "checks": names,
               "launcher": launcher, "expected": expected,
               "answer": answer, "max_output_bytes": min(config["max_output_bytes"], 1024 * 1024),
               "timeout": timeout}
    def tag(receipt):
        receipt["grading"] = "programmatic"
        receipt["model_calls"] = 0
        # Process failures retain their status and duration. Unlike a model
        # cancellation, these cannot hide unmetered model-token consumption.
        receipt["usage"].update(status="complete", input_tokens=0, output_tokens=0,
                                cached_input_tokens=0, reasoning_output_tokens=0,
                                total_tokens=0, source="programmatic_checks", reason=None)
        save_record(Path(run_dir) / "run.json", receipt)
        return receipt

    try:
        receipt = effort_runner.run_agent("judge", root, json.dumps(payload), JUDGE_SCHEMA, run_dir,
            config={**config, "model": None, "reasoning_effort": None, "run_timeout": supervisor,
                    "runner_argv": [sys.executable, "-I", "-B", "-c", _WORKER,
                                    str(Path(__file__).resolve().parents[1]), "{result_path}"]},
            guard=guard)
    except BaseException:
        saved = Path(run_dir) / "run.json"
        if saved.is_file() and not saved.is_symlink():
            tag(json.loads(saved.read_text(encoding="utf-8")))
        raise
    return tag(receipt)


def _interpreter(executable, root):
    """A solver-created venv may link to Python, but may not replace Python."""
    resolved = shutil.which(executable)
    if not resolved:
        # A missing environment is reported by the worker as configuration,
        # without manufacturing a functional failure or dispatching a fallback.
        return None
    path = Path(resolved).resolve(strict=True)
    if path.is_relative_to(root):
        raise ValueError("Programmatic grading requires an owner interpreter outside the mutable task workspace")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _references_valid(root, answer):
    for reference in answer.get("source_references", []):
        path = root / reference["path"]
        try:
            if (not path.resolve(strict=True).is_relative_to(root) or not path.is_file()
                    or not 0 < reference["line"] <= len(path.read_text(encoding="utf-8").splitlines())):
                return False
        except (OSError, UnicodeError, ValueError, TypeError):
            return False
    for name in answer.get("artifacts", []):
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root):
            return False
    return True


def _worker(result_path):
    # The request and result live outside the solver's disposable workspace.
    # Parsing one JSON document before the standard runner notice avoids a
    # second authority source such as repository configuration or shell text.
    payload = json.loads(sys.stdin.read().split("\nEvaluation isolation:", 1)[0])
    template = validate_check_runner(payload["argv"])
    root, output_dir = Path.cwd().resolve(), Path(result_path).parent
    checks, blocked, failure = [], None, False
    for index, name in enumerate(payload["checks"]):
        for frozen, digest in payload["expected"].items():
            path = root / frozen
            if (path.is_symlink() or not path.resolve(strict=True).is_relative_to(root)
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
                raise ValueError("Frozen acceptance material changed")
        argv = [item.replace("{worktree}", str(root)).replace("{acceptance_runner}", payload["launcher"])
                .replace("{check_path}", name) for item in template]
        if _interpreter(argv[0], root) != payload["interpreter"]:
            raise ValueError("Owner check interpreter changed after grading was prepared")
        # The check's process group is bounded, then removed with its descendants.
        observed = _run_process(root, {"name": name, "argv": argv, "timeout": payload["timeout"]},
                                output_limit=payload["max_output_bytes"], stop_on_overflow=True)
        if observed["status"] == "execution_failed":
            blocked = "configuration"
            checks.append({"name": name, "passed": False, "evidence": "Owner check interpreter unavailable"})
            break
        code, stdout = observed["exit_code"], observed["stdout"]
        unavailable = observed["status"] in {"timed_out", "output_limit_exceeded"}
        (output_dir / f"check-{index}.stdout").write_text(stdout, encoding="utf-8")
        (output_dir / f"check-{index}.stderr").write_text(observed["stderr"], encoding="utf-8")
        print(json.dumps({"type": "nanolize.command", "schema_version": 1,
                          "command_id": str(index), "exit_code": code, "command": shlex.join(argv)}), flush=True)
        markers = []
        for line in stdout.splitlines():
            try:
                marker = json.loads(line)
            except ValueError:
                continue
            if isinstance(marker, dict) and marker.get("nanolize_acceptance"):
                markers.append(marker)
        # What the launcher says of the run (effort_check). Once it has said that the check's code
        # started, the run decides: it passed, or the solution did not pass it, whatever ended it
        # (a failed assertion, another error, an exit, the time limit, too much output). Without
        # that word the check could not be started, which says nothing of any solution.
        started = any(item.get("nanolize_acceptance") == "started" for item in markers)
        passed = not unavailable and code == 0 and any(item.get("nanolize_acceptance") == "passed"
            and type(item.get("assertions")) is int and item["assertions"] > 0 for item in markers)
        ended = next((item for item in reversed(markers) if item.get("nanolize_acceptance") == "failed"), {})
        raised = str(ended.get("error")) + (" (" + str(ended["message"]) + ")" if ended.get("message") else "")
        evidence = ("Frozen assertion check passed" if passed else
                    "Check execution could not establish a verdict" if not started else
                    "Frozen check ran out of time (" + format(payload["timeout"], "g") + (" second" if payload["timeout"] == 1 else " seconds")
                    + ") before its assertions held"
                    if observed["status"] == "timed_out" else
                    "Frozen check printed more than the limit before its assertions held"
                    if observed["status"] == "output_limit_exceeded" else
                    "Frozen assertion check failed" if ended.get("reason") == "assertion_failed" else
                    "Frozen check ended on " + raised + " before its assertions held" if ended.get("reason") == "check_raised" else
                    "Frozen check ended without one executed assertion" if ended.get("reason") == "no_assertion" else
                    "Frozen check left before its assertions were confirmed")
        checks.append({"name": name, "passed": passed, "evidence": evidence[:400]})
        if passed:
            continue
        if started:
            failure = True
        else:
            blocked = "resource" if unavailable else "configuration"
        break
    references = _references_valid(root, payload["answer"])
    status = "blocked" if blocked else "failed" if failure or not references else "passed"
    result = {"status": status, "blocker": blocked or "none", "checks": checks,
              "source_references_valid": references, "artifacts_valid": references,
              "reason": "Independent frozen checks " + status + "; no model grader was invoked"}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls", "complete": True,
                      "usage": {"input_tokens": 0, "output_tokens": 0}}), flush=True)
