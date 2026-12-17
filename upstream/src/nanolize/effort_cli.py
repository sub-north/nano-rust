# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize task-effort-measure`` and ``nanolize task-effort-report``: the command line of a
task-effort study (effort_study)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

# When an option can still differ from what a study holds: as the document's option table says it.
_TASKS = ("Frozen with the study's tasks: until it has them a command may name others; after that leave this out or "
          "give the same again")
_SETTING = ("Frozen by the study's first run with a verdict: until then a command that names another value replaces "
            "it; after that leave this out or name the same value, another is refused")
_WEIGHTS = ("NAME=NUMBER pairs for uncached_input, cached_input, cache_write and output: what a token of each "
            "category counts in the weighted tokens (1, 0.1, 1.25 and 5 unless named; the first measurement's "
            "become the study's own)")


def add_parsers(sub):
    from .effort_schema import TASK_TYPES
    from .effort_study import CONCURRENCY, MAX_TOTAL_TOKENS, RUNS

    measure = sub.add_parser(
        "task-effort-measure",
        help="Measure what an agent spends on the same tasks on a copy of a code base: one side of a study")
    measure.add_argument("path", help="The copy to measure (a repository or a plain directory); it is not changed")
    measure.add_argument("--study", required=True, help="The study directory, outside the measured copy: tasks, "
                         "runs, usage and the report are kept there")
    measure.add_argument("--label", help="This copy's name in the report (default: the directory's name)")
    measure.add_argument("--runs", type=int, default=RUNS, help="Measurements of every task this side is to have "
                         "(default %(default)s); existing ones are kept and only the missing ones are run")
    measure.add_argument("--tasks", help="Your own tasks: a JSON file (docs/task-effort.md); without it an agent "
                         "designs the tasks. " + _TASKS)
    measure.add_argument("--design", type=int, help="How many tasks the agent designs (default: one of each type). "
                         + _TASKS)
    measure.add_argument("--types", nargs="+", choices=TASK_TYPES, help="The types of the designed tasks "
                         "(default: modify). " + _TASKS)
    measure.add_argument("--scope-note", help="A text file for the designing agent: which functions the tasks are "
                         "to be about. " + _TASKS)
    measure.add_argument("--private", nargs="+", metavar="PATH", help="More paths that no session may read: another "
                         "study of the same tasks, a directory of task files. The study, the measured copies and the "
                         "files given as --tasks and --scope-note are denied without it; these are kept with the study. "
                         "A path that does not exist is refused")
    measure.add_argument("--model", help="The model of the agent sessions. " + _SETTING)
    measure.add_argument("--effort", help="Their reasoning effort. " + _SETTING)
    measure.add_argument("--runner-argv", help="Your own runner instead of the built-in codex exec: its command as "
                         "a JSON array, or a JSON file holding one. " + _SETTING)
    measure.add_argument("--check-python", help="Explicitly authorize this Python interpreter to run the acceptance "
                         "checks of modify and execute tasks directly, without a judging agent; may use "
                         "{worktree}/.venv/bin/python. Any other word is kept as the absolute path of the program "
                         "it names now (a bare name on PATH, a relative path from here). " + _SETTING)
    measure.add_argument("--run-timeout", type=float, help="Seconds a solver session may take (default 900). "
                         + _SETTING)
    measure.add_argument("--judge-timeout", type=float, help="Seconds a check or a bounded judge may take "
                         "(default 120). " + _SETTING)
    measure.add_argument("--max-total-tokens", type=int, default=MAX_TOTAL_TOKENS, help="What the whole study may "
                         "spend, design and grading included (default %(default)s); raise it and run again to go on")
    measure.add_argument("--concurrency", type=int, default=CONCURRENCY, help="Runs at once (default %(default)s)")
    measure.add_argument("--weights", nargs="+", metavar="NAME=NUMBER", help=_WEIGHTS)
    measure.add_argument("--keep-workspaces", action="store_true", help="Keep each run's workspace")
    measure.add_argument("--retry-no-verdict", action="store_true", help="Let the tasks run again that are held on "
                         "this side after three runs in a row without a verdict, once what kept them from one is "
                         "put right: each gets the runs it still misses, and is held again after three more "
                         "without a verdict, or by the next command while its latest runs still have none")
    measure.add_argument("--allow-execution", action="store_true",
                         help="Required: measuring starts agent sessions and runs task checks on this machine")
    measure.add_argument("--json", action="store_true", help="Print the result as one JSON object (status, stops, "
                         "the report) instead of text")
    report = sub.add_parser("task-effort-report", help="Report a task-effort study: starts no agent, and writes "
                            "nothing but the report itself (report.json in the study)")
    report.add_argument("--study", required=True, help="The study directory")
    report.add_argument("--weights", nargs="+", metavar="NAME=NUMBER", help=_WEIGHTS + "; recomputes the report "
                        "without running anything")
    report.add_argument("--json", action="store_true", help="Print the report as one JSON object instead of text")


def _weights(pairs):
    """``--weights``: each category's weight as NAME=NUMBER; several may share one argument, with commas."""
    if pairs is None:
        return None
    found = {}
    for pair in (item for argument in pairs for item in argument.split(",") if item):
        name, mark, number = pair.partition("=")
        try:
            found[name.strip()] = float(number)
        except ValueError:
            mark = ""
        if not mark:
            raise ValueError("--weights takes NAME=NUMBER pairs, such as cached_input=0.1 output=5: " + pair)
    from .effort_stats import weights
    weights(found)  # refuses an unknown category or an unusable number, with the reason
    return found


def _json_file(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(what + " cannot be read as JSON (" + str(path) + "): " + str(error)) from None


def _runner(value):
    """``--runner-argv``: the command as a JSON array, or a JSON file holding one. What reads as JSON
    is the command itself; anything else names the file."""
    if value is None:
        return None
    try:
        argv = json.loads(value)
    except ValueError:
        argv = _json_file(value, "--runner-argv")
    if not isinstance(argv, list):
        raise ValueError("--runner-argv is a JSON array of the command's words, or a file that holds one")
    return argv


def _progress(label, task, number, record):
    from .effort_study import outcome, reason
    said = {"completed": "completed", "not_completed": "not completed", "no_verdict": "no verdict"}[outcome(record)]
    print("%s: task %s run %d %s (%s)" % (label, task, number, said, reason(record)), file=sys.stderr, flush=True)


def run(args):
    """Run one of the two commands; (the result, the exit status): 0 when the side has its runs or a
    report was made, 1 when the measurement stopped short. A refusal is raised (the caller's exit 2)."""
    from . import effort_study
    if args.command == "task-effort-report":
        result = effort_study.report(args.study, weights=_weights(args.weights))
        print(json.dumps(result, ensure_ascii=False) if args.json else effort_study.render(result))
        return result, 0
    if not args.allow_execution:  # before any file is read
        raise PermissionError("Measuring starts agent sessions and runs task checks on this machine: pass "
                              "--allow-execution to permit it")
    note = None
    if args.scope_note is not None:
        try:
            note = Path(args.scope_note).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise ValueError("--scope-note cannot be read (" + args.scope_note + "): " + str(error)) from None
    try:
        result = effort_study.measure(
            args.path, args.study, label=args.label, runs=args.runs,
            tasks=_json_file(args.tasks, "--tasks") if args.tasks is not None else None, tasks_file=args.tasks,
            design=args.design, types=args.types, scope_note=note, scope_note_file=args.scope_note,
            private=args.private,
            model=args.model, reasoning_effort=args.effort,
            runner_argv=_runner(args.runner_argv), check_python=args.check_python, run_timeout=args.run_timeout,
            judge_timeout=args.judge_timeout, max_total_tokens=args.max_total_tokens, concurrency=args.concurrency,
            weights=_weights(args.weights), keep_workspaces=args.keep_workspaces, allow_execution=True,
            retry_no_verdict=args.retry_no_verdict,
            progress=None if args.json else _progress)
    except KeyboardInterrupt:
        print("nanolize: interrupted; the saved runs stay, and the same command goes on where it stopped",
              file=sys.stderr)
        return None, 130
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(effort_study.render(result["report"]))
        if result["settings_replaced"]:
            # Named as a person gave them: by their options, not by the fields of study.json.
            print("The study's settings were replaced (" + ", ".join(
                effort_study._CALLED.get(key, key) for key in result["settings_replaced"]) + "): no run under "
                  "the earlier ones had a verdict, and what was begun under them is set aside.")
        for stop in result["stops"]:
            print("Stopped: " + stop["detail"])
    return result, 0 if result["status"] == "measured" else 1
