# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compiled toolkit: designed files of a compiled language, built and run by the verifier.

A designed test file, scenario file or benchmark file of a C/C++, Rust or Go leaf cannot be handed to an
interpreter. It is built against the tree it is to run in, with a runner of the verifier's, into one program,
and that program writes the report the existing readers take: a benchmark's report as benchmark_runner.py
writes it (performance.read), a scenario's as scenario_runner.py does (scenarios.read), a test's as a JUnit
file (leaf_test_validity.parse_junit). So everything after the report is what it is for Python.

One interface, a toolkit for each language (languages.json names it; ``toolkit`` imports it by that name):

    NAME, available(), default_shell(tree), check_shell(spec), units(tree, spec, files),
    build(tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None),
    knock(tree, files), cases(kind, text), check_file(kind, text)

and, where a toolkit has it, check_tree(tree, spec) (what check_shell cannot say without the tree).

A build shell is what turns a tree into something a designed file can be built against. A manifest names
one for a language in ``build_shells`` (shells checks the field, shell_of gives a language's); a language
without one has no compiled generator in that job.

How a job uses it. A check of designed files is stored as a command (command): an argv whose first word is
MARKER and that holds nothing of a machine, no interpreter and no absolute path. The job never runs it as
written. Its own process asks ``built(tree, argv)`` before a run, outside any run's time: that builds the
tree as its marks say, every program of the build started through the ``execute`` the job gives (a function
that runs an argv confined as a check of the verifier's; common.execute, a plain limited process, where none
is given), and returns the argv of the built program. Only that program is then run as the check: it runs
in the tree, finds what it needs without help (or with the ``env`` the result names), and writes nothing
but its report. A build is incremental in its directory: the job gives one to a tree (build_directory) and
builds one program for one designed file, or for the files of one check, and what was compiled of the tree
is compiled once. The programs take the same options whatever the language:

    <program> --report <path> [--calls <json>] [--only a,b] [--case name] [--sample-seconds S] [--max-call-seconds S]

and end with 0 when everything ran (a test: every case passed), else 1. A build that fails gives the places
the compiler named; no report is written and nothing is run.

The directory ``.nanolize-compiled`` of a tree (RUNTIME) is the verifier's: never a file of a candidate,
never counted. A tree that is to be built changed is marked (mark, marked): the units to build without
optimisation (a slowdown: a benchmark of the leaf must get slower) and the files whose every function ends
the running case (a knockout: a test of the leaf must fail). run_designed builds the tree as its marks say,
and no source of the tree is touched where the toolkit can do without.

The marks are no file of the tree. A case of a designed file runs in the tree, as the code under test does,
and a file there that names what is knocked out would tell a test that its leaf is: it could fail on purpose,
a "test" of a leaf it never enters. They are kept beside the tree (marks_path), in a directory of this
account's own, where a confined check does not reach: it is given its tree, and what lies around a tree of
a job is the job's own. A directory of that name which is another account's is neither read nor written. And what a build
leaves in the tree's build directory says nothing of them in words: a toolkit keeps one object for a source
file and one program for its designed files whatever the marks, names neither by them, and writes down no
option that a mark adds (what the machine code of a changed object shows of itself is all that is left).

``python -m nanolize.compiled <the words after the marker>`` (main) is the same command for a person, a test
and a designer's session: ``run`` (build, then run), ``run --built`` (run what is built) and ``build``. It
is no part of a job's checks: a check's process cannot import this package. Who starts it in a tree starts
it as runnable gives it: this package's file named by its path, with the interpreter's isolated mode,
because ``python -m`` looks for the package in the working directory first, which is the tree, and a tree
that holds a directory of this package's name would be run in the verifier's place.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import hashlib
import json
import os
import re
import stat
import uuid
import sys
import time
from pathlib import Path

from .. import languages
from . import common

MARKER = "nanolize-compiled"     # the first word of a check's argv that is this package's command (command)
RUNTIME = ".nanolize-compiled"   # in a tree: the verifier's directory (builds, the marks of a changed build)
MARKS = ".nanolize-marks"        # beside a tree: how the directory of the marks begins; its name ends with the account's number (marks_path)
UNITS = "units.json"             # in RUNTIME: a word of the tree's own, by which marks beside it are this tree's (no mark)
KINDS = languages.KINDS
PASSED, FAILED, BUILD_FAILED, UNAVAILABLE = 0, 1, 2, 3   # the command's exit statuses
MAX_REPORT_BYTES = 8 * 1024 * 1024  # of a scenario report a program wrote: what scenarios.read takes of one


def names():
    """The languages that have a toolkit, sorted."""
    return sorted(name for name, entry in languages.LANGUAGES.items() if entry.toolkit is not None)


def _known(language):
    """The table's entry of ``language``; ValueError for a language without a toolkit."""
    entry = languages.LANGUAGES.get(language) if isinstance(language, str) else None
    if entry is None or entry.toolkit is None:
        raise ValueError(repr(language) + " is no language with a compiled toolkit (" + ", ".join(names()) + ")")
    return entry


def toolkit(language):
    """The toolkit module of ``language`` (a name of the languages' table that names one). ValueError for a
    language without a toolkit, also where its module is not part of this installation."""
    entry = _known(language)
    try:
        return importlib.import_module(__name__ + "." + entry.toolkit)
    except ModuleNotFoundError as error:
        if error.name != __name__ + "." + entry.toolkit:
            raise
        raise ValueError("the toolkit of " + language + " is not part of this installation") from None


def shells(value, root=None):
    """The manifest's ``build_shells`` checked: {language: its shell, normalized}; {} for a manifest without
    the field. ValueError says what is wrong, with the language it is wrong for. With ``root`` (the tree), a
    toolkit also says what only the tree shows (a directory that is not there, a pattern that names no file)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("build_shells must be an object: a build shell for each language (" + ", ".join(names()) + ")")
    found = {}
    for language, spec in value.items():
        try:
            kit = toolkit(language)
            checked = kit.check_shell(spec)
            if root is not None and hasattr(kit, "check_tree"):
                kit.check_tree(root, checked)
        except ValueError as error:
            raise ValueError("build_shells." + str(language) + ": " + str(error)) from None
        found[language] = checked
    return found


def shell_of(manifest, language, tree):
    """The build shell of ``language`` in a job: the manifest's (normalized), else what the toolkit reads
    from ``tree`` itself (default_shell), else None: the language then has no compiled generator there."""
    kit = toolkit(language)
    declared = manifest.get("build_shells") if isinstance(manifest, dict) else None
    spec = declared.get(language) if isinstance(declared, dict) else None
    return kit.check_shell(spec) if spec is not None else kit.default_shell(tree)


def build_directory(tree, language, kind=None):
    """Where the designed files of a ``language`` are built in ``tree`` unless a caller names another place:
    one directory for the three kinds, so that what a tree's tests compiled of it is not compiled again for
    its scenarios and its benchmarks (a toolkit keeps the kinds apart inside). ``kind`` says nothing of the
    place; it is taken so that a caller may name what it builds."""
    return Path(tree) / RUNTIME / language


class _Parser(argparse.ArgumentParser):
    """A parser that says what is wrong with its words instead of ending the process."""

    def error(self, message):
        raise ValueError(message)


def _number(text):
    """A finite number above nothing, as an option's value; ValueError otherwise."""
    value = float(text)
    if not (value > 0 and value != float("inf")):
        raise ValueError(text)
    return value


def _count(text):
    value = int(text)
    if value < 1:
        raise ValueError(text)
    return value


def _parser(check=False):
    """The parser of the command's words. With ``check`` it is the one of a check's stored command: exactly
    the words command writes (no option cut short, no place for the build, no run of what is built)."""
    parser = _Parser(prog="nanolize.compiled", description="Build and run designed files of a compiled language.",
                     allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name, text in (("build", "build the designed files against the tree in the working directory"),
                       ("run", "build the designed files against the tree in the working directory and run them")):
        part = commands.add_parser(name, help=text, allow_abbrev=False)
        part.add_argument("--language", required=True)
        part.add_argument("--kind", required=True, choices=KINDS)
        part.add_argument("--shell", required=True, help="the build shell, as JSON")
        part.add_argument("--jobs", type=_count)
        part.add_argument("--timeout", type=_number)
        if not check:
            part.add_argument("--build-dir")
        if name == "run":
            part.add_argument("--report", required=True)
            if not check:
                part.add_argument("--built", action="store_true", help="build nothing: run what is built")
            part.add_argument("--calls", help="timed calls by benchmark function, as JSON")
            part.add_argument("--only", help="the cases to run, separated by commas")
            part.add_argument("--case")
            part.add_argument("--sample-seconds", type=_number)
            part.add_argument("--max-call-seconds", type=_number)
            part.add_argument("--case-seconds", type=_number)
        part.add_argument("files", nargs="*")
    available = commands.add_parser("available", help="the programs a toolkit finds, as JSON")
    available.add_argument("--language", required=True)
    return parser


RUN_OPTIONS = ("calls", "only", "case", "sample_seconds", "max_call_seconds", "case_seconds")  # what a program is given


def command(language, kind, shell, files, report, *, calls=None, only=None, case=None, sample_seconds=None,
            max_call_seconds=None, case_seconds=None, jobs=None, timeout=None):
    """The argv a manifest stores for the check that builds the designed ``files`` (paths from the tree) of
    one ``kind`` with ``shell`` and runs them: MARKER, then the words of this package's ``run`` command.

    Nothing in it belongs to a machine: no interpreter, no absolute path; the shell is written normalized and
    ``report`` is a word (a place holder such as ``{junit_path}``, or a path). A job does not run it: it asks
    built for the program's argv. ``calls`` ({function: number}), ``only`` (names), ``sample_seconds`` and
    ``max_call_seconds`` are the Python benchmark runner's options of those names; ``case`` runs one case;
    ``case_seconds`` ends a test or scenario case that takes longer; ``jobs`` and ``timeout`` are the
    build's. parse_command reads it back; runnable makes of it what a person can start."""
    spec = toolkit(language).check_shell(shell)
    if kind not in KINDS:
        raise ValueError(repr(kind) + " is no kind of designed file (" + ", ".join(KINDS) + ")")
    argv = [MARKER, "run", "--language", language, "--kind", kind, "--shell", json.dumps(spec, sort_keys=True),
            "--report", str(report)]
    if calls:
        argv += ["--calls", json.dumps(calls, sort_keys=True)]
    if only is not None:
        argv += ["--only", ",".join(only)]
    for option, value in (("--case", case), ("--sample-seconds", sample_seconds), ("--max-call-seconds", max_call_seconds),
                          ("--case-seconds", case_seconds), ("--jobs", jobs), ("--timeout", timeout)):
        if value is not None:
            argv += [option, str(value)]
    return [*argv, "--", *(common.relative(file, "a designed file") for file in files)]


def parse_command(argv):
    """What the command ``argv`` (command) says: {"language", "kind", "shell" (normalized), "files", "report",
    "options": {"calls", "only", "case", "sample_seconds", "max_call_seconds", "case_seconds", "jobs",
    "timeout", "build_dir", "built"}} (an option that was not given is None, "built" False). ValueError says
    what is wrong: an argv that does not start with MARKER, words the command does not have, a shell its
    toolkit refuses, a designed file that is no path from the tree. It takes what command writes and nothing
    else: no option cut short, no place for the build and no run of what is built (those are main's, for a
    person), a report that is a word or a path from the tree, one designed file at least, numbers that are
    finite and above nothing."""
    if not isinstance(argv, (list, tuple)) or not all(isinstance(word, str) for word in argv) or argv[:1] != [MARKER] \
            and tuple(argv[:1]) != (MARKER,):
        raise ValueError("a command of the compiled toolkit is a list of words that starts with " + MARKER)
    given = _parser(check=True).parse_args(list(argv[1:]))
    if given.command != "run":
        raise ValueError("a check's command is `run`, not `" + str(given.command) + "`")
    if not given.files:
        raise ValueError("a check's command names one designed file at least")
    if os.path.isabs(given.report) or ".." in given.report.replace("\\", "/").split("/"):
        raise ValueError("a check's report is a word of the job's or a path from the tree, not " + repr(given.report))
    return _parsed(given)


def _parsed(given):
    """The fields of a parsed ``run`` or ``build`` (parse_command)."""
    try:
        shell = json.loads(given.shell)
        calls = json.loads(given.calls) if getattr(given, "calls", None) else None
    except ValueError:
        raise ValueError("--shell and --calls are JSON") from None
    if calls is not None and not (isinstance(calls, dict) and all(
            isinstance(name, str) and type(number) is int and number > 0 for name, number in calls.items())):
        raise ValueError("--calls must be an object of numbers by function")
    only = getattr(given, "only", None)
    names = [name for name in only.split(",") if name] if only is not None else None
    for name in (*(names or ()), *(calls or ()), *filter(None, [getattr(given, "case", None)])):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,199}", name.rpartition("::")[2]):
            raise ValueError("a case is named by letters, digits and underscores: " + repr(name))
    return {"language": given.language, "kind": given.kind, "shell": toolkit(given.language).check_shell(shell),
            "files": [common.relative(file, "a designed file") for file in given.files], "report": getattr(given, "report", None),
            "options": {"calls": calls, "only": names,
                        "case": getattr(given, "case", None), "sample_seconds": getattr(given, "sample_seconds", None),
                        "max_call_seconds": getattr(given, "max_call_seconds", None),
                        "case_seconds": getattr(given, "case_seconds", None), "jobs": given.jobs, "timeout": given.timeout,
                        "build_dir": getattr(given, "build_dir", None), "built": bool(getattr(given, "built", False))}}


def is_command(argv):
    """Whether ``argv`` is a command of this package: its first word is MARKER and its words are a ``run``."""
    try:
        parse_command(argv)
    except ValueError:
        return False
    return True


def runnable(argv, python=None):
    """The command ``argv`` (its words after MARKER) as a person, a test or a designer's session starts it in
    the tree: ``python``'s (this process's interpreter unless given) isolated mode and this package's command
    file by its path, so that the package is found from where it lies and never from the tree."""
    if list(argv[:1]) != [MARKER]:
        raise ValueError("a command of the compiled toolkit starts with " + MARKER)
    return [str(python or sys.executable), "-I", str(Path(__file__).with_name("__main__.py")), *argv[1:]]


def marks_path(tree):
    """Where the marks of ``tree`` are kept: ``<the directory the tree lies in>/.nanolize-marks-<the account's
    number>/<the tree's name>.json``. Beside the tree and never in it: what a case of the tree can open as a
    file of its tree says nothing of what is knocked out or slowed. And in a directory of this account's own:
    several accounts may have trees in one directory (the system's temporary directory), and the marks one
    of them keeps there are closed to the others."""
    real = Path(os.path.realpath(tree))
    if not real.name:
        raise ValueError("a tree at the top of the file system has no place beside it for its marks")
    return real.parent / (MARKS + ("-%d" % os.getuid() if hasattr(os, "getuid") else "")) / (real.name + ".json")


def _marks_directory(path, make=False):
    """Whether the directory of the marks file ``path`` is one this account may keep marks in: a directory that
    is no link and is this account's own. None where there is none (made first with ``make``, for the account
    alone). OSError where something else stands there: a directory of that name which is not this account's
    is neither read nor written, and a tree beside it cannot be marked; that is the machine's doing and no
    fault of the tree."""
    directory = Path(path).parent
    if make:
        directory.mkdir(mode=0o700, exist_ok=True)
    try:
        status = os.lstat(directory)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(status.st_mode) or (hasattr(os, "getuid") and status.st_uid != os.getuid()):
        raise PermissionError("the directory of a tree's marks is not this account's own: " + str(directory))
    return directory


def _own(tree, make=False):
    """The word of ``tree``'s own (RUNTIME/UNITS), made where there is none and ``make`` says so; None where
    there is none. Marks beside a tree are that tree's while they name its word: a tree that is removed and
    made again at the same place is another tree, and the marks of the one before it are not its own. Every
    build makes the word, of a tree that is marked and of one that is not: that it is there says nothing,
    and the file holds nothing else."""
    path = Path(tree) / RUNTIME / UNITS
    for attempt in range(2):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            word = value.get("tree") if isinstance(value, dict) and value.get("schema_version") == 2 else None
            if isinstance(word, str) and re.fullmatch(r"[0-9a-f]{32}", word):
                return word
            unusable = True  # a file of that name that holds no word (what another tree's copy left there)
        except FileNotFoundError:
            unusable = False
        except (OSError, ValueError):
            unusable = True
        if not make or attempt:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        if unusable:
            path.unlink(missing_ok=True)
        word = uuid.uuid4().hex
        try:
            with open(path, "x", encoding="utf-8") as stream:
                stream.write(json.dumps({"schema_version": 2, "tree": word}) + "\n")
            return word
        except FileExistsError:
            continue  # another call made it meanwhile: its word is the tree's
    return None


def mark(tree, language, slow=(), knock=(), factor=None):
    """Say of ``tree`` what the command builds changed for ``language``: ``slow`` (units of the toolkit's
    units(): slowed as the toolkit slows them) and ``knock`` (files: every function of them ends the running
    case). ``factor``: for a toolkit that slows by spending a call's time again (Go, Rust: by file), how often
    it is spent; 0 marks the units and spends nothing, which is how the two unslowed arms of a comparison are
    built; None leaves it to the toolkit (once). Without ``slow`` and ``knock`` the tree is built as it is
    again. Returns the file the marks are kept in (marks_path: beside the tree), which is there only while
    something of the tree is marked."""
    _known(language)
    if factor is not None and (isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 <= factor < float("inf")):
        raise ValueError("factor must be a number of 0 or more")
    path, word = marks_path(tree), _own(tree, make=True)
    every = _marks(tree)
    listed = {"slow": sorted({str(unit) for unit in slow}), "knock": sorted({str(file) for file in knock}),
              **({} if factor is None else {"factor": float(factor)})}
    if listed["slow"] or listed["knock"]:
        every[language] = listed
    else:
        every.pop(language, None)
    if every:
        _marks_directory(path, make=True)
        common.write_json(path, {"schema_version": 2, "tree": word, "languages": every})
    else:
        try:
            if _marks_directory(path) is not None:  # this account's own: nothing of another's is removed
                path.unlink()
                path.parent.rmdir()  # where it holds no other tree's marks
        except OSError:
            pass
    return path


def marked(tree, language):
    """What ``tree`` is built changed for ``language``: {"slow": [...], "knock": [...]} (and "factor" where
    mark() was given one), both empty for a tree nobody marked. ValueError for a marks file that is not one: a
    build that was to be changed is never silently the plain one."""
    return _marks(tree).get(language) or {"slow": [], "knock": []}


def _marks(tree):
    """{language: its marks} of ``tree``: what the file beside it says (marks_path) where that names the
    tree's own word; {} for a tree without marks, where the file is another tree's that stood there, and
    where a directory of the marks' name stands there that is not this account's own: marks this account did
    not write are none of its trees', and a tree nobody marked is unmarked whatever lies beside it.

    ValueError for a file that is not what mark() writes (a build that was to be changed is never silently
    the plain one). What the machine refuses of this account's own file is an OSError, as it is raised: no
    fault of the tree."""
    path = marks_path(tree)
    try:
        if _marks_directory(path) is None:
            return {}
    except PermissionError:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as error:
        raise ValueError("the marks of the tree (" + path.parent.name + "/" + path.name + " beside it) cannot be read: " + str(error)) from None
    every = value.get("languages") if isinstance(value, dict) and value.get("schema_version") == 2 else None
    if not isinstance(every, dict) or not isinstance(value.get("tree"), str) or not all(
            isinstance(entry, dict) and set(entry) - {"factor"} == {"slow", "knock"}
            and all(isinstance(entry[key], list) and all(isinstance(item, str) for item in entry[key]) for key in ("slow", "knock"))
            and (isinstance(entry.get("factor", 0.0), float) and entry.get("factor", 0.0) >= 0)
            for entry in every.values()):
        raise ValueError("the marks of the tree (" + path.parent.name + "/" + path.name + " beside it) are not what mark() writes")
    return dict(every) if value["tree"] == _own(tree) else {}


def program_argv(program, report, *, calls=None, only=None, case=None, sample_seconds=None, max_call_seconds=None,
                 case_seconds=None):
    """The argv that runs a built ``program`` in the tree. ``report`` is where the program writes its report;
    the rest are the options of command that a program takes."""
    argv = [str(program), "--report", str(report)]
    if calls:
        argv += ["--calls", json.dumps(calls, sort_keys=True)]
    if only is not None:
        argv += ["--only", ",".join(only)]
    for option, value in (("--case", case), ("--sample-seconds", sample_seconds),
                          ("--max-call-seconds", max_call_seconds), ("--case-seconds", case_seconds)):
        if value is not None:
            argv += [option, str(value)]
    return argv


def _from_tree(path, tree):
    """``path`` as a check's argv names it: from ``tree`` where it lies inside it (so that the argv holds no
    path of the tree's place and a tree that was copied runs its own program), else as it is."""
    path, tree = os.path.abspath(path), os.path.abspath(tree)
    return os.path.relpath(path, tree) if path.startswith(tree + os.sep) else path


def _build(tree, parsed, out, jobs, timeout, execute, env=None):
    """The toolkit's build of a parsed command against ``tree``, as its marks say, one build of ``out`` at a
    time; a toolkit whose programs are not there is not asked to build."""
    kit = toolkit(parsed["language"])
    marks = marked(tree, parsed["language"])
    _own(tree, make=True)
    started = time.monotonic()
    found = kit.available(env=env)
    if not found.get("ok"):
        return {"status": "unavailable", "program": None, "seconds": 0.0, "log_tail": "", "places": [], "slowed": [],
                "knocked": [], "env": {}, "missing": list(found.get("missing") or [])}
    with common.locked(out):
        left = None if timeout is None else max(0.0, float(timeout) - (time.monotonic() - started))
        # The factor of a slowdown goes to a toolkit whose build takes one (Go, Rust), where the marks hold one.
        more = ({"factor": marks["factor"]} if "factor" in marks and "factor" in inspect.signature(kit.build).parameters else {})
        result = kit.build(tree, parsed["shell"], parsed["kind"], parsed["files"], out, slow=marks["slow"],
                           knock=marks["knock"], jobs=jobs, env=env, timeout=left, execute=execute, **more)
        if result.get("status") == "built" and result.get("program") and not (marks["slow"] or marks["knock"]):
            # What run --built finds again: the program of the tree as it is, from the build directory, which
            # may move with its tree, and what that file held. A program of a marked tree is written down
            # nowhere (it stands where the plain one stood, and is another file): the build directory is the
            # same for a tree that is marked and for one that is not.
            program = os.path.relpath(result["program"], out)
            common.write_json(_record(out, parsed), {"program": program, "env": dict(result.get("env") or {}),
                                                    "sha256": _sha256(result["program"])})
    return result


def _sha256(path):
    found = hashlib.sha256()
    with open(path, "rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            found.update(piece)
    return found.hexdigest()


def _record(out, parsed):
    return Path(out) / "programs" / (common.digest(parsed["kind"], parsed["files"], parsed["shell"]) + ".json")


def built(tree, argv, *, execute=None, timeout=None, jobs=None, out=None, env=None):
    """Build what the command ``argv`` (command) names against ``tree`` and give the argv of its program:
    {"status": "built" | "failed" | "timed_out" | "unavailable", "argv": the program's argv or None, "env": what
    the program needs added to its environment, "seconds", "places", "log_tail", "slowed", "knocked"} (and
    "missing" where the toolkit's programs are not there).

    This is the one call of a job for a check of designed files: the tree is built as its marks say (marked),
    in ``out`` (build_directory unless given), every program through ``execute``, within ``timeout`` (the
    command's own where none is given). ``env`` is the check's environment: the toolkit finds its programs
    on that PATH and gives it to ``execute`` with every program it starts (this process's environment where
    none is given). "argv" is what the job then runs in the tree as the check:
    the program, by its path from the tree where it lies inside it, ``--report`` with the command's report
    word as it stands (a place holder stays one), and the command's options for a program. A build that fails
    gives the places the compiler named and no argv: no report is written and nothing is run."""
    tree = Path(tree).resolve()
    parsed = parse_command(argv)
    options = parsed["options"]
    out = Path(out).absolute() if out else build_directory(tree, parsed["language"], parsed["kind"])
    result = _build(tree, parsed, out, jobs if jobs is not None else options["jobs"],
                    timeout if timeout is not None else options["timeout"], execute, env)
    done = result.get("status") == "built" and bool(result.get("program"))
    return {"status": result.get("status") if done or result.get("status") != "built" else "failed",
            "argv": program_argv(_from_tree(result["program"], tree), parsed["report"],
                                 **{name: options[name] for name in RUN_OPTIONS}) if done else None,
            "env": dict(result.get("env") or {}), "seconds": result.get("seconds", 0.0), "places": result.get("places") or [],
            "log_tail": result.get("log_tail") or "", "slowed": result.get("slowed") or [], "knocked": result.get("knocked") or [],
            **({"missing": result["missing"]} if result.get("missing") else {})}


def run_designed(tree, language, kind, shell, files, report, *, calls=None, only=None, case=None, jobs=None,
                 build_dir=None, sample_seconds=None, max_call_seconds=None, case_seconds=None, timeout=None,
                 env=None, execute=None, built=False):
    """Build the designed ``files`` of ``kind`` against ``tree`` and run them: what the command's ``run`` does.

    {"status": "passed" | "failed" | "timed_out" | "execution_failed" | "build_failed" | "build_timed_out" |
     "unavailable" | "not_built", "exit_code": the command's (PASSED, FAILED, BUILD_FAILED, UNAVAILABLE),
     "build": the toolkit's build result (None with ``built``), "run": the result of the program's run as
     ``execute`` gives it, or None where nothing was run}.

    The tree is built as its marks say (marked), in ``build_dir`` (build_directory unless given). With
    ``built`` nothing is built: the program an earlier call built for the same files, shell and marks is run,
    and "not_built" says that there is none. The program runs in the tree with the environment the build
    named, started by ``execute`` (common.execute unless given). A build that fails writes no report and runs
    nothing. A scenario's texts are made what the Python runner records (finish). ``timeout`` is for the
    build and the run together."""
    tree = Path(tree).resolve()
    if kind not in KINDS:
        raise ValueError(repr(kind) + " is no kind of designed file (" + ", ".join(KINDS) + ")")
    parsed = {"language": language, "kind": kind, "shell": toolkit(language).check_shell(shell),
              "files": [common.relative(file, "a designed file") for file in files]}
    report = Path(report).absolute()
    out = Path(build_dir).absolute() if build_dir else build_directory(tree, language, kind)
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    if built:
        marks = marked(tree, language)
        try:
            made = json.loads(_record(out, parsed).read_text(encoding="utf-8"))
            program, added = out / made["program"], dict(made["env"])
            # The program at that place must be the one of these files and this shell as the tree is, and no
            # other since: a program of a marked tree is run by the call that builds it, and takes that place.
            if marks["slow"] or marks["knock"] or _sha256(program) != made["sha256"]:
                program = None
        except (OSError, ValueError, KeyError, TypeError):
            program = None
        if program is None or not program.is_file():
            return {"status": "not_built", "exit_code": BUILD_FAILED, "build": None, "run": None}
        result = None
    else:
        result = _build(tree, parsed, out, jobs, _left(deadline), execute, env)
        if result.get("status") != "built" or not result.get("program"):
            unavailable = result.get("status") == "unavailable"
            status = "unavailable" if unavailable else "build_timed_out" if result.get("status") == "timed_out" else "build_failed"
            return {"status": status, "exit_code": UNAVAILABLE if unavailable else BUILD_FAILED, "build": result, "run": None}
        program, added = result["program"], dict(result.get("env") or {})
    argv = program_argv(program, report, calls=calls, only=only, case=case, sample_seconds=sample_seconds,
                        max_call_seconds=max_call_seconds, case_seconds=case_seconds)
    started = time.time()
    ran = (execute or common.execute)(argv, cwd=str(tree), env={**(os.environ if env is None else env), **added},
                                      timeout=_left(deadline))
    if kind == "scenario":
        finish(report, tree, (started, time.time()))
    return {"status": ran["status"], "exit_code": PASSED if ran["status"] == "passed" else FAILED, "build": result, "run": ran}


def _left(deadline):
    return None if deadline is None else max(0.0, deadline - time.monotonic())


def finish(report, tree, window):
    """Make the texts of the scenario report at ``report`` what scenario_runner records, in place: the path
    of ``tree`` as ``<root>``, the address of a default representation and a moment within ``window`` (start
    and end of the run, epoch seconds) masked (scenario_runner.normalized), and a long text kept by its
    start, length and digest (scenario_runner.bounded). So a scenario of a compiled language is compared by
    the rules a Python scenario is. A text a program bounded itself is left as it is. False where the file is
    no such report: it is then left as it is, and the reader says so."""
    from .. import scenario_runner
    path = Path(report)
    try:
        # The program under test wrote this file, or left something else in its place: it is opened as the
        # reader of a Python scenario's report opens it (no link followed, no waiting for a pipe's other end,
        # a regular file, no more of it read than a report may hold).
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return False
            data = stream.read(MAX_REPORT_BYTES + 1)
        if len(data) > MAX_REPORT_BYTES:
            return False
        value = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(value, dict) or not isinstance(value.get("cases"), list):
        return False
    places = sorted({(place, "<root>") for place in (str(tree), os.path.realpath(tree))}, key=lambda item: -len(item[0]))

    def clean(text):
        return scenario_runner.bounded(scenario_runner.normalized(text, places, window)) if isinstance(text, str) else text

    for item in value["cases"]:
        observed = item.get("observed") if isinstance(item, dict) else None
        if not isinstance(observed, dict):
            return False
        for name in ("returned", "stdout", "stderr"):
            if name in observed:
                observed[name] = clean(observed[name])
        if isinstance(observed.get("raised"), dict):
            observed["raised"] = {key: clean(text) for key, text in observed["raised"].items()}
    common.write_json(path, value)
    return True


def read(kind, report, file=None, recorded=None, root=None, window=None):
    """What the report of a run of ``kind`` says, by the reader of the same report of a Python file:
    performance.read (benchmark), scenarios.read (scenario: ``file`` is the scenario file, ``recorded`` the
    recording it is compared with), leaf_test_validity.parse_junit (test: ``root`` is the tree it ran in).
    With ``window`` (start and end of the run, epoch seconds) and ``root``, a scenario's report is first made
    what the Python runner records (finish): what a caller does that ran the program itself."""
    if kind == "benchmark":
        from .. import performance
        return performance.read(report)
    if kind == "scenario":
        from .. import scenarios
        if window is not None and root is not None:
            finish(report, root, window)
        return scenarios.read(report, file, recorded)
    if kind == "test":
        from ..leaf_test_validity import parse_junit
        return parse_junit(report, root=root)
    raise ValueError(repr(kind) + " is no kind of designed file (" + ", ".join(KINDS) + ")")


def main(arguments=None):
    """The command, for a person, a test and a designer's session (never a job's check): the words of a
    command after MARKER.

    ``run`` builds designed files and runs them; ``run --built`` runs what an earlier call built; ``build``
    builds and prints the toolkit's result as JSON. They end with PASSED, FAILED (a case failed, a benchmark
    raised, the run took too long), BUILD_FAILED (the places the compiler named are on standard error, a line
    each: ``file:line: word``) or UNAVAILABLE (the missing programs are on standard error). ``available``
    prints what a toolkit finds of its programs. What the program printed is printed."""
    tree = Path.cwd()
    try:
        given = _parser().parse_args(sys.argv[1:] if arguments is None else list(arguments))
        if given.command == "available":
            found = toolkit(given.language).available()
            print(json.dumps(found, sort_keys=True))
            return PASSED if found.get("ok") else UNAVAILABLE
        parsed = _parsed(given)
        options = parsed["options"]
        if given.command == "build":
            out = Path(options["build_dir"]).absolute() if options["build_dir"] else build_directory(tree, parsed["language"], parsed["kind"])
            done = _build(tree.resolve(), parsed, out, options["jobs"], options["timeout"], None)
            print(json.dumps(done, sort_keys=True))
            result = {"build": done, "run": None, "status": done.get("status"),
                      "exit_code": PASSED if done.get("status") == "built" else UNAVAILABLE
                      if done.get("status") == "unavailable" else BUILD_FAILED}
        else:
            result = run_designed(tree, parsed["language"], parsed["kind"], parsed["shell"], parsed["files"], parsed["report"],
                                  jobs=options["jobs"], build_dir=options["build_dir"], timeout=options["timeout"],
                                  built=options["built"], **{name: options[name] for name in RUN_OPTIONS})
    except ValueError as error:
        sys.stderr.write("nanolize.compiled: " + str(error) + "\n")
        return BUILD_FAILED
    done, ran = result["build"] or {}, result["run"]
    if ran is not None:
        sys.stdout.write(ran.get("stdout") or "")
        sys.stderr.write(ran.get("stderr") or "")
    if result["status"] == "not_built":
        sys.stderr.write("nanolize.compiled: nothing is built for these files: run without --built first\n")
    elif result["exit_code"] == UNAVAILABLE:
        sys.stderr.write("nanolize.compiled: the toolchain of " + given.language + " is not there: "
                         + (", ".join(done.get("missing") or []) or "see the toolkit's programs") + "\n")
    elif result["exit_code"] == BUILD_FAILED:
        found = done.get("places") or []
        for place in found:
            sys.stderr.write(common.place_line(place) + "\n")
        if not found:
            sys.stderr.write("nanolize.compiled: the build "
                             + ("took longer than its time" if done.get("status") == "timed_out"
                                else "failed and the compiler named no place") + "\n")
    elif result["status"] == "timed_out":
        sys.stderr.write("nanolize.compiled: the run took longer than its time\n")
    elif result["status"] == "execution_failed":
        sys.stderr.write("nanolize.compiled: the program could not be started\n")
    return result["exit_code"]
