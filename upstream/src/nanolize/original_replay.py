# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A replay, after a delivery, of the original tests that the conversion left out of acceptance.

A check that left acceptance (original_checks) judged no candidate, so nothing in a job says whether
the behaviour its tests pinned is still there. The replay asks once, when the job is delivered: it
runs the original test files of those checks on a copy of the original and on a copy of the delivered
code and counts, by test function, what passed on the original and passes no more. It is a measure
and no criterion. Its result changes no status, is given to no author, controller or other agent of
the job, and comes after the last of their calls, so that the tests stay a set the rewrite was never
shown: a number that says what a later change to the workflow gained. No model is called. (The tests
a conversion marked for migration are read by the job's test designers, never by an author; and
where a conversion recovered every test that uses only the public interface, no public test is left
to replay, so the replay measures the coupled ones and can show no behaviour difference.)

How it runs:

- Each test file is one process with a time limit of its own (SECONDS, or the owner's), started as
  the check that held it is started and confined as any check is (verification.run_each). Files run
  one after another: several at once have been seen to hang where one alone does not. No limit
  of failures of the command or of the project's settings (-x, --maxfail) ends a pytest run of a
  file: every test of the file that the command selects is asked and judged by its own outcome.
  What else ends a run early (--stepwise, a conftest that sets the limit itself) does so as before.
- The trees are copies, which go when the replay ends. They are made where the runs find them: in
  this machine's temporary directory or, in a job whose checks run on a compute node, in the job's
  directory, which the node sees (_scratch). Into both goes the original's version of the
  test file with its imports of the project at the file's top made safe (guarded): a name whose
  import fails becomes a placeholder that fails when it is used, so that one name the delivered code
  does not have fails the tests that use it and not the collection of the whole file. Nothing else of
  a test file changes; no assertion is touched. The original runs the same file. With a test file
  goes what it brings with it of the original's test side, made safe the same way (_brought): the
  helper modules it imports, and the conftest.py and package __init__.py files above it. (Each
  file's placeholders are harmless while that file is imported, no longer: a test file whose top
  calls into a helper that uses a missing name is still not collected.) The
  manifest's record lists the files a check's command names, and a helper module beside them
  imports the project too: left as the delivered code holds it, one name it does not find there
  stops the collection of every test file that imports it. Each of these files is written as a
  file of the copy's own, never through a symbolic link that a test of an earlier check left where
  it goes (_stage): nothing of a replay is written outside its two copies.
- A test function counts as public or coupled by the manifest's record (original_checks.public), and
  as passed when a run reported at least one of its cases and none failed. What the original itself
  does not pass is no difference. Only a public test that passed on the original and does not pass on
  the delivered code is listed as a behaviour difference; a coupled one that stops passing is counted
  apart, since a rewrite is free to change the structure it reaches.
- A test file that two left-out checks name with the same command runs once, and a test function
  is one test in every count, whatever number of checks name it. The same command is the same
  program, arguments, input and environment; what else two entries declare does not matter. A
  file of a check in which the record finds no test (conftest.py, a helper module) is staged with
  the others and not run as a test file.
- Two checks that name a test file with different commands (one suite under two environments) both
  run it, and a test is judged under each command by itself: what that command reported on the
  original against what the same command reported on the delivered code. A test passes on the
  original when one command passes it there, and passes on the delivered code only when every such
  command passes it there too: one that passes no more under any of them is a difference, once,
  in whatever order the manifest lists the checks.
- What is replayed is what left acceptance. A test that is a criterion again (state kept in the
  job's record: its whole file stayed a check, or it was recovered into another file that is one)
  is run by the job's own checks and is no part of the measure: it counts in a group of its own,
  never among the public or the coupled tests, and a file that holds no other test is not run. Where
  such a test shares its file with tests that left, it runs with the file, and its group says how
  it came out there. A test the job set aside (state excluded) counts in no group, and one a test
  of the design stands for (state migrated) counts as the public or the coupled test it is: the
  replay is the one place that asks the original test itself.

The owner switches it off with ``original_replay: false``. A replay that fails, cannot start or runs
out of time is recorded as such and never fails the delivery it follows. It ends before the job's own
time does: a file whose turn comes with less than its limit left of that time gets what is left, and
none is started once less than a few seconds are.
"""
from __future__ import annotations

import ast
import contextlib
import json
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path, PurePosixPath

from . import original_checks

FILE = "original-replay.json"
SECONDS = 600       # what one test file's run may take
MAX_SECONDS = 86400
LISTED = 200        # tests a private record lists as behaviour differences
MARGIN = 60         # seconds before the job's own end by which the last file's run has ended
LEAST = 5           # seconds a file needs to be worth starting
GROUPS = ("public", "coupled", "kept")
TREES = "original-replay-trees"  # in the directory of a job whose checks run on a node: the copies, while a replay runs
# What of a check decides what a run of it does. Two checks alike in these run a file alike, whatever
# else they declare (their names, the inputs they list, their runtime notes, how they are compared).
_RUN = ("argv", "stdin", "env", "env_allowlist", "gpus", "network", "sandbox")
# What a pytest run of a test file is given last (before a ``--``): no limit of failures, over a -x or
# --maxfail of the command itself and of the project's addopts, which pytest reads before the command.
EVERY_TEST = "--maxfail=0"
_HELPER = '''
class _NanolizeMissingName(AttributeError):
    """A test used a name of the project that the code under test does not have. An AttributeError,
    so that asking such a name for an attribute with a default finds none, as a test runner asks
    every object of a module while it collects."""


class _NanolizeMissing:
    """Stands at a test file's top for a project name whose import failed. While the file is still
    being imported, what the file makes of it (a call, an attribute, an item) is missing too; once
    the file is imported, using it fails."""

    _nanolize_importing = True

    def __init__(self, name, error):
        object.__setattr__(self, "_nanolize_missing", (name, error))

    def _nanolize_fail(self, *arguments, **options):
        name, error = object.__getattribute__(self, "_nanolize_missing")
        raise _NanolizeMissingName("the code under test has no " + name + " (" + error + ")")

    def _nanolize_use(self, *arguments, **options):
        if _NanolizeMissing._nanolize_importing:
            return _NanolizeMissing(*object.__getattribute__(self, "_nanolize_missing"))
        self._nanolize_fail()

    __call__ = __getitem__ = _nanolize_use
    __iter__ = __enter__ = __len__ = _nanolize_fail

    def __getattr__(self, attribute):
        if attribute.startswith("__") and attribute.endswith("__"):
            self._nanolize_fail()
        return self._nanolize_use()

'''
_LOADED = "\n\n_NanolizeMissing._nanolize_importing = False\n"


def settings(config):
    """The replay's settings of a job: {"seconds": the limit of one test file's run}, or None when
    its owner switched the replay off (``original_replay: false``, or ``{"enabled": false}``)."""
    value = config.get("original_replay")
    if value is False or isinstance(value, dict) and value.get("enabled") is False:
        return None
    return {"seconds": value.get("seconds", SECONDS) if isinstance(value, dict) else SECONDS}


def validated(value):
    """An owner's ``original_replay`` setting, checked: None (the default: on), a boolean, or
    {"enabled": bool, "seconds": 1..MAX_SECONDS}."""
    if value is None or isinstance(value, bool):
        return value
    if not isinstance(value, dict) or set(value) - {"enabled", "seconds"}:
        raise ValueError("original_replay is true, false or {enabled, seconds}")
    if "enabled" in value and not isinstance(value["enabled"], bool):
        raise ValueError("original_replay enabled must be true or false")
    seconds = value.get("seconds", SECONDS)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 1 <= seconds <= MAX_SECONDS:
        raise ValueError(f"original_replay seconds must be a number from 1 to {MAX_SECONDS}")
    return dict(value)


def guarded(source, roots):
    """A test file's source with the imports of the project at its top made safe: each name imported
    from a module under ``roots`` (top-level module names) is imported in a try of its own, and
    where that fails the name is bound to a placeholder. What the file's top makes of a placeholder
    while the file is imported (a constant computed with it, a decorator) is a placeholder too, so
    that the file is still collected; once it is imported, using one fails, in the test that uses
    it. Every other line is as it was. A star import, a relative import, an import that shares its
    line with another statement and a file that does not parse are left as they are."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return source
    lines = source.splitlines(keepends=True)
    starts = {}
    for node in tree.body:
        starts[node.lineno] = starts.get(node.lineno, 0) + 1
    replaced = {}  # first line -> (last line, text)
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)) or node.col_offset or starts[node.lineno] > 1:
            continue
        end = getattr(node, "end_lineno", None) or node.lineno
        if any(end >= other.lineno > node.lineno for other in tree.body):
            continue  # another statement begins before this one ends
        parts = []
        if isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split(".")[0] not in roots \
                    or any(alias.name == "*" for alias in node.names):
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                parts.append("try:\n    from %s import %s%s\nexcept ImportError as _nanolize_error:\n"
                             "    %s = _NanolizeMissing(%r, repr(_nanolize_error))\n"
                             % (node.module, alias.name, " as " + alias.asname if alias.asname else "", bound,
                                node.module + "." + alias.name))
        else:
            if not all(alias.name.split(".")[0] in roots for alias in node.names):
                continue
            for alias in node.names:
                if alias.asname:
                    parts.append("try:\n    import %s as %s\nexcept ImportError as _nanolize_error:\n"
                                 "    %s = _NanolizeMissing(%r, repr(_nanolize_error))\n"
                                 % (alias.name, alias.asname, alias.asname, alias.name))
                else:
                    # ``import a.b`` binds ``a``: where only ``a.b`` is missing ``a`` stays what it is,
                    # and what the test reads of ``a.b`` fails where it reads it.
                    top = alias.name.split(".")[0]
                    parts.append("try:\n    import %s\nexcept ImportError as _nanolize_error:\n    try:\n"
                                 "        import %s\n    except ImportError:\n"
                                 "        %s = _NanolizeMissing(%r, repr(_nanolize_error))\n"
                                 % (alias.name, top, top, top))
        replaced[node.lineno] = (end, "".join(parts))
    if not replaced:
        return source
    result, index, helped = [], 1, False
    while index <= len(lines):
        if index in replaced:
            end, text = replaced[index]
            if not helped:  # before the first of them: after the file's docstring and its __future__ imports
                result.append(_HELPER.lstrip("\n") + "\n")
                helped = True
            result.append(text)
            index = end + 1
        else:
            result.append(lines[index - 1])
            index += 1
    # The file's last line: from here on its tests run, and a missing name fails where it is used.
    return "".join(result) + _LOADED


def commands(entry, seconds, known=frozenset()):
    """The checks a replay runs for one left-out check, as [(test file or None, check)]: its own
    command once for each of its test files where the command runs pytest, else the command once
    as it is. Each has the replay's time limit and nothing of the manifest's bookkeeping.

    Of a pytest command every argument stays where it stands, the value of an option too,
    whichever option it is (``--show-capture no``: no list of pytest's options and its plugins'
    is complete; recovered_tests.command keeps them alike), but those that name what pytest runs:
    the targets the command names in the file stay (``file::test``); where it names none, the
    first that names a directory above the file gives way to the file; every other one of these,
    and one that names another file or directory of the repository (``known``:
    recovered_tests.places), is left out. The file comes last where nothing gave way to it. After
    it all comes EVERY_TEST (before a ``--``, which ends the options), so that the run does not
    stop at its first failures; two commands that ran a file alike still do."""
    from .verification import PYTEST_VALUE_OPTIONS, pytest_program, pytest_targets

    check = {key: value for key, value in entry["check"].items()
             if key not in {"capabilities", "role", "test_nodes", "adapts", "features", "knowledge_ids", "pinned",
                            "count"}}
    check["timeout"] = seconds
    argv, program = check["argv"], pytest_program(entry["check"]["argv"])
    if program is None or not entry["files"]:
        return [(None, {**check, "name": entry["name"]})]
    targets = pytest_targets(argv, program)
    found = []
    for file in entry["files"]:
        own = any(target.split("::", 1)[0].rstrip("/") == file for target in targets)
        kept, value, placed = [], False, False
        for argument in argv[program + 1:]:
            if value or argument.startswith("-"):
                kept.append(argument)
                value = not value and argument in PYTEST_VALUE_OPTIONS
                continue
            named = argument.split("::", 1)[0].rstrip("/")
            if named == file:  # the file, or tests of it
                kept.append(argument)
                placed = True
            elif named in {"", "."} or file.startswith(named + "/"):
                if not own and not placed:
                    kept.append(file)
                    placed = True
            elif named not in known:
                kept.append(argument)  # no file pytest is given to run: the value of an option it alone knows
        kept += [] if placed else [file]
        kept.insert(kept.index("--") if "--" in kept else len(kept), EVERY_TEST)
        found.append((file, {**check, "name": entry["name"] + " :: " + file, "argv": [*argv[:program + 1], *kept]}))
    return found


def _places(tree):
    """Every file and directory of the tree ``tree`` but its .git, as paths from it: what an
    argument of a command may name there (commands)."""
    found = set()
    for directory, dirs, names in os.walk(tree):
        dirs[:] = [name for name in dirs if name != ".git"]
        base = Path(directory).relative_to(tree).as_posix()
        found.update(name if base == "." else base + "/" + name for name in [*dirs, *names])
    return frozenset(found)


def _functions(file, statuses):
    """{test function id: its outcome} from one run's case statuses (leaf_test_validity.parse_junit:
    "<class name>::<case name>") for the test file ``file``: failed when a case of the function
    failed or errored, else passed when one passed, else skipped. The class name is the file's
    module, with the test class after it for a method; the case name is the function's, with its
    parameters in brackets."""
    module = file[:-3].replace("/", ".") if file.endswith(".py") else file.replace("/", ".")
    found = {}
    for identity, status in statuses.items():
        owner, _, case = identity.partition("::")
        name = case.split("[", 1)[0]
        if owner == module or module.endswith("." + owner) or owner.endswith("." + module):
            key = file + "::" + name
        else:
            holder, _, cls = owner.rpartition(".")
            if not holder or not (holder == module or module.endswith("." + holder) or holder.endswith("." + module)):
                continue
            key = file + "::" + cls + "::" + name
        outcome = "failed" if status in {"failed", "errors"} else status
        rank = {"failed": 2, "passed": 1, "skipped": 0}
        if key not in found or rank[outcome] > rank[found[key]]:
            found[key] = outcome
    return found


def _stage(tree, original, files, roots):
    """Put the original's version of each test file into ``tree`` with its project imports guarded.

    Each is written as a file of the tree's own, never through a symbolic link. The tests of a check
    that ran before (and the code under test they call) ran in this tree, and can leave a link where
    a file of a later check goes, or where a directory above it is: written through it, the
    original's file lands where the link leads, in the copy's own production source or outside both
    copies. So does a file that has a second name elsewhere, when it is written in place. The tree
    is the replay's own copy, so what stands in a staged file's way is taken out of it: a link or a
    file where a directory has to be (_own_directory), and whatever has the file's own name, which
    is made anew (_own_file). Every step starts from the directory opened before it and follows no
    link, so one put there between two steps is refused. A name that is no path inside the tree is
    refused (ValueError), and so is a directory where the file has to be (OSError): the replay
    then says that it failed, and nothing was written for that name."""
    for file in files:
        parts = PurePosixPath(file).parts
        if not parts or PurePosixPath(file).is_absolute() or ".." in parts:
            raise ValueError("A replayed check names a file outside its repository")
        text = guarded((Path(original) / file).read_text(encoding="utf-8"), roots)
        directory = os.open(tree, os.O_RDONLY | _DIRECTORY)
        try:
            for part in parts[:-1]:
                above, directory = directory, _own_directory(directory, part)
                os.close(above)
            _own_file(directory, parts[-1], text)
        finally:
            os.close(directory)


_DIRECTORY = getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)  # a directory itself, never what a link leads to


def _own_directory(parent, name):
    """Open the directory ``name`` of the open directory ``parent`` (file descriptors): one that is
    the tree's own. It is made where there is none, and in the place of a symbolic link or a file
    that has the name. No link is followed."""
    try:
        there = os.lstat(name, dir_fd=parent)
    except FileNotFoundError:
        there = None
    if there is not None and not stat.S_ISDIR(there.st_mode):
        os.unlink(name, dir_fd=parent)
        there = None
    if there is None:
        os.mkdir(name, dir_fd=parent)
    return os.open(name, os.O_RDONLY | _DIRECTORY, dir_fd=parent)


def _own_file(parent, name, text):
    """Write ``text`` as the file ``name`` of the open directory ``parent`` (a file descriptor): a new
    file, in the place of whatever had the name (the tree's file, whose permissions it keeps; a
    symbolic link; a second name of a file elsewhere). Nothing that already exists is written to."""
    try:
        there = os.lstat(name, dir_fd=parent)
    except FileNotFoundError:
        there = None
    if there is not None:
        os.unlink(name, dir_fd=parent)
    descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o666, dir_fd=parent)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        if there is not None and stat.S_ISREG(there.st_mode):
            os.fchmod(descriptor, stat.S_IMODE(there.st_mode))
        stream.write(text)


def _brought(files, tests, links):
    """``files`` (the files of a check that the original has) and, after them, what they bring with
    them of the original's test side, as the conversion read it when it judged the check
    (graph_contract._reached): the test modules they import, followed in turn, and every conftest.py
    and package __init__.py above them with what these import. ``tests`` holds the original's
    test-side Python sources (every file that is no production source of the plan), so no module
    of the project is ever among them: each side keeps its own code under test. ``links``
    remembers what each file brings, for the next check."""
    from .graph_contract import _reached
    return [*files, *(name for name in _reached(files, tests, links) if name not in files)]


def _without_git(directory):
    """Take from a copy what makes it a checkout: the ``.git`` directory of a repository, or the
    ``.git`` file by which a linked worktree names its repository. A job's worktrees are linked
    worktrees: with that file left in a copy, a test that runs git there reads and writes the job's
    own repository."""
    entry = directory / ".git"
    if entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry, ignore_errors=True)
    else:
        try:
            entry.unlink()
        except OSError:  # there is none, or it cannot be removed: the copy goes with the replay
            pass


@contextlib.contextmanager
def _scratch():
    """The directory a replay makes its two copies in. It goes when the replay ends, however it ends.

    A test file runs where the job's checks run (verification.run_each), in the tree whose path the
    replay names. On this machine that is a directory of the temporary directory, as it always was.
    A compute node has a temporary directory of its own, in which this machine's is not: told such
    a path, a node started no run on either side, and the replay recorded as completed that no
    test passes on the original. So where the test files go to a node (check_executor.remote) the
    copies are made in the job's directory (TREES): a job's checks run on a node only where that
    directory is on storage the node has too (check_executor.detect), and the node reads its
    batches there. A job makes one replay at a time, so what is there before one starts is what
    a replay left whose worker was killed, and goes first, also when this replay's files run on
    this machine (a job's checks may have been moved here since)."""
    from . import check_executor
    remote, job = check_executor.remote(), check_executor._current()
    if isinstance(job, dict) and job.get("job_dir"):
        # Wherever this replay's files run: a job whose checks have since moved to this machine
        # would otherwise keep two copies of the repository that a killed replay left on a node's storage.
        shutil.rmtree(Path(job["job_dir"]) / TREES, ignore_errors=True)
    if remote is None:
        from . import confinement
        with tempfile.TemporaryDirectory(prefix="nanolize-replay-", dir=confinement.scratch()) as scratch:
            yield Path(scratch)
        return
    shared = remote.directory / TREES
    shutil.rmtree(shared, ignore_errors=True)
    shared.mkdir(mode=0o700, exist_ok=True)
    try:
        # A directory of its own in there: nothing that could not be removed before is in a copy. The
        # measure is made when the copies go, and a file that storage of several machines does
        # not give up at once takes nothing from it; the next replay removes what stayed.
        with tempfile.TemporaryDirectory(prefix="nanolize-replay-", dir=shared, ignore_cleanup_errors=True) as scratch:
            yield Path(scratch)
    finally:
        shutil.rmtree(shared, ignore_errors=True)


def _side(tree, runs, until=None):
    """Run a replay's checks in ``tree`` one after another: (per file its run's status and cases, and
    the test functions it reported (``reported``), {test function id: outcome}). No run lasts past
    ``until`` (epoch seconds: the job's own time is nearly spent): a file whose turn comes with
    less than its limit left gets what is left, and one that would get less than LEAST seconds is
    not started and says so."""
    from .check_executor import NO_GPU
    from .verification import run_each, with_case_report, _checks

    files, outcomes = [], {}
    for file, check in runs:
        left = None if until is None else until - time.time()
        if left is not None and left < LEAST:
            files.append({"file": file, "status": "not_started", "cases": None, "duration_seconds": 0})
            continue
        if left is not None and left < check["timeout"]:
            check = {**check, "timeout": max(1, int(left))}
        (standard,) = _checks([check])
        (result,) = run_each(Path(tree), [with_case_report(
            standard if left is None else {**standard, "_until": time.monotonic() + left})])
        files.append({"file": file, "status": result.get("status"), "cases": result.get("cases"),
                      "duration_seconds": result.get("duration_seconds"),
                      # A file whose check declares GPUs and whose batch got none on a compute node did not
                      # run (check_executor.NO_GPU): said with its status, and the other files run on.
                      **({"reason": NO_GPU} if result.get("status") == "not_run" and result.get("reason") == NO_GPU
                         else {})})
        if file is not None:
            found = _functions(file, result.get("case_status") or {})
            files[-1]["reported"] = sorted(found)
            outcomes.update(found)
    return files, outcomes


def run(plan, original, candidate, seconds=SECONDS, record=None, until=None):
    """Replay the left-out checks of ``plan`` (those of capabilities its selection keeps) on copies of
    the trees ``original`` and ``candidate`` (made where the runs find them: _scratch), and return the
    private record: per check its files'
    runs on both sides and, per test function, whether it is public, its state in the job
    (``record``: original_checks.load's, where a later step settled states), its outcome on each
    side and the verdict (same, regressed, not_run, no_criterion); with the totals (summary). Without a record
    the states are those the plan starts a job from (original_checks.outcome). A file that holds
    nothing to measure (every test of it that the manifest records is a criterion again or set
    aside) is not run and is listed under ``not_replayed``; a file of which the record holds no
    test is no test file and is neither run nor listed. A file that two checks name with the
    same command runs once, under the first (``replayed_before`` under the other), and a test
    function that several checks name is one test in the totals, judged under each command that
    ran it (_judged). No file is started after ``until`` (epoch seconds)."""
    from .graph_contract import names
    from .leaf_assignment import _TestSide
    from .verification import _copy_tree

    decided = original_checks.in_scope(plan["manifest"].get("original_checks"), plan.get("selection", {}).get("kept"))
    if record is None:  # no job's record: what the conversion decided, under the plan's selection
        record = original_checks.outcome(plan["manifest"].get("original_checks"), plan.get("selection", {}).get("kept"),
                                         plan.get("checks") if isinstance(plan.get("checks"), dict) else None)
    states = original_checks.states(record)
    roots = {name.split(".")[0] for name in names(plan["manifest"])}
    # The original's test-side Python files, each read when first asked for, and what each brings with it
    # (_brought). The plan's inventory is its production source: without it nothing says which module a
    # test imports is the code under test, so a plan that has none is refused here, not guessed at.
    beside, links = _TestSide(Path(original), plan["inventory"]), {}
    started, checks = time.monotonic(), []
    with _scratch() as scratch:
        trees = {"original": scratch / "original", "candidate": scratch / "candidate"}
        _copy_tree(Path(original), trees["original"])
        _copy_tree(Path(candidate), trees["candidate"])
        for directory in trees.values():  # a copy is no checkout: nothing of the job's Git reaches a run
            _without_git(directory)
        done = set()
        known = _places(original)  # what an argument of a command may name in the repository
        # Per test function, what each command that ran it showed: (its outcome on the original, its outcome
        # on the delivered code, whether that command's run ended with a result of its own on the delivered
        # code). Per test, not per file: two commands may run one file, each some of it.
        shown = {}
        for index, entry in enumerate(plan["manifest"].get("original_checks", [])):
            if not any(entry is other for other in decided):
                continue
            tests = {test["id"]: {"public": original_checks.public(test), "state": states.get(test["id"], "unverified")}
                     for test in entry["tests"]}

            held = {file: [test for key, test in tests.items() if key.split("::", 1)[0] == file] for file in entry["files"]}
            # The check's test files: those of which the record holds a test. What its tests read beside
            # them (conftest.py, a helper module) is staged with them and never run as a test file.
            present = [file for file in entry["files"] if held[file] and (Path(original) / file).is_file()]
            # A file whose tests are all criteria again (the job's own checks run them, there or in the
            # file they were recovered into) or set aside holds nothing that left: it is not run.
            files = [file for file in present if any(_group(test) in {"public", "coupled"} for test in held[file])]
            # A check that names no file at all is its command alone: run while a test of it left.
            alone = not entry["files"] and any(_group(test) in {"public", "coupled"} for test in tests.values())
            runs = commands({**entry, "files": files}, seconds, known) if files or alone else []
            # A file that an earlier check ran with the same command is not run again: two checks that
            # name one file (the whole suite, and that file alone) hold the same tests of it. The same
            # command is the same of what decides a run (_RUN), whatever else the two entries declare.
            fresh, before = [], []
            for file, check in runs:
                same = json.dumps({key: check.get(key) for key in _RUN}, sort_keys=True, default=str)
                (before if same in done else fresh).append((file, check))
                done.add(same)
            # Both sides run the original's test files: every file of the check that the original has goes
            # into both trees, also one that has no run of its own (the file of a command that is no pytest
            # run of files, what the tests read beside them), so that the delivered code's own file of that
            # name is never what runs. And with them the helper modules they import and the conftest.py
            # above them, which the check's record does not list where its command names a test file alone.
            staged = _brought([file for file in entry["files"] if (Path(original) / file).is_file()],
                              beside, links) if fresh else []
            sides, found = {}, {}
            for side, tree in trees.items():
                _stage(tree, original, staged, roots)
                sides[side], found[side] = _side(tree, fresh, until)
            answered = {key for ran, after in zip(sides["original"], sides["candidate"])
                        if after["status"] in {"passed", "failed"} for key in ran.get("reported", ())}
            for key in sorted({*found["original"], *found["candidate"]}):
                shown.setdefault(key, []).append((found["original"].get(key, "not_run"),
                                                  found["candidate"].get(key, "not_run"), key in answered))
            checks.append({"name": entry["name"], "alias": "original-check-" + str(index + 1),
                           "capabilities": list(entry["check"].get("capabilities", [])),
                           "files": [{"file": before_["file"],
                                      "original": {key: before_[key] for key in ("status", "cases", "reason") if key in before_},
                                      "candidate": {key: after[key] for key in ("status", "cases", "reason") if key in after},
                                      "duration_seconds": (before_["duration_seconds"] or 0) + (after["duration_seconds"] or 0)}
                                     for before_, after in zip(sides["original"], sides["candidate"])],
                           "replayed_before": [file for file, _ in before if file is not None],
                           "not_replayed": [file for file in present if file not in files], "tests": tests})
        # A test function has one outcome on each side and one verdict, under every check that names it.
        for check in checks:
            for key, test in check["tests"].items():
                test.update(_judged(shown.get(key, ())))
    result = {"schema_version": 1, "status": "completed", "seconds": seconds, "checks": checks,
              "duration_seconds": round(time.monotonic() - started, 3)}
    return {**result, "summary": summary(result)}


def _judged(runs):
    """A test function's outcome on each side and its verdict, from what each command that ran it
    showed (``runs``: (outcome on the original, outcome on the delivered code, whether the command's
    run ended with a result of its own there), in the manifest's order of the checks).

    Each command is judged by itself, the original's run of it against the delivered code's run of
    it: two commands may run one test (one file under two environments), and what one showed on
    the original says nothing of what the other shows on the delivered code. The commands under
    which the test passes on the original are its criteria; with none it is no criterion, and its
    outcomes are those of the first command that reported it on the original, else of the first
    that ran its file. It is the same when every one of them
    passes it on the delivered code and regressed when one does not, whichever check the manifest
    lists first. A command that reported nothing of the test on the delivered code is a difference
    where its run ended with a result there (the test is gone, or its file could not be
    collected), and says nothing where the run did not (out of time, not started): a test that no
    command shows as lost and one such command leaves unanswered is not run, whatever another
    command showed."""
    criteria = [(after, answered) for before, after, answered in runs if before == "passed"]
    if not criteria:
        reported = [run for run in runs if run[0] != "not_run"] or list(runs)
        before, after = reported[0][:2] if reported else ("not_run", "not_run")
        return {"original": before, "candidate": after, "verdict": "no_criterion"}
    lost = [after for after, answered in criteria if after != "passed" and (after != "not_run" or answered)]
    if lost:
        return {"original": "passed", "candidate": lost[0], "verdict": "regressed"}
    if any(after != "passed" for after, _ in criteria):
        return {"original": "passed", "candidate": "not_run", "verdict": "not_run"}
    return {"original": "passed", "candidate": "passed", "verdict": "same"}


def replay(config, plan, job_dir, candidate, record):
    """The replay a delivery makes: the private record (run) with the public tests that pass no more
    listed for the owner (differences), ``{"status": "off"}`` when the job's owner switched it off,
    or ``{"status": "failed", "reason": ...}`` when it could not be made. Whatever stops a replay
    but the job's own end, the delivery it follows stands as it was decided.

    The original is the tree the job froze (``original-worktree`` in its directory) or, for a job
    that keeps none, a private copy of the plan's commit taken from the owner's checkout. The
    replay ends MARGIN seconds before the job's own time does (execution._deadline): a file gets
    its limit or what is left until then, whichever is less, and none is started after that."""
    import subprocess

    from .execution import JobStopped, _deadline, _project_path
    chosen = settings(config)
    if chosen is None:
        return {"schema_version": 1, "status": "off"}
    try:
        deadline = _deadline(config)
    except (KeyError, TypeError):  # a configuration without a time of its own: the files' limits alone
        deadline = None
    try:
        from . import confinement
        with tempfile.TemporaryDirectory(prefix="nanolize-replay-original-", dir=confinement.scratch()) as scratch:
            original = _project_path(config, Path(job_dir) / "original-worktree")
            if not original.is_dir():
                from .leaf_test_design import _private_repository
                original = _private_repository(Path(plan["root"]), plan["git_head"], Path(scratch) / "original")
            result = run(plan, original, candidate, chosen["seconds"], record,
                         until=deadline - MARGIN if isinstance(deadline, (int, float)) else None)
    except JobStopped:
        raise
    except (OSError, ValueError, RuntimeError, KeyError, LookupError, subprocess.SubprocessError) as error:
        return {"schema_version": 1, "status": "failed", "reason": type(error).__name__}
    return {**result, "differences": differences(result)}


def _group(test):
    """Where a test counts in a replay: kept (a criterion again, which the job's own checks run and
    the replay does not measure), else public or coupled, whether nothing stands for it or a test
    of the design does (state migrated). None for one that is no behaviour test and for one the
    job set aside (state excluded: judged internal, or of a capability outside the selection,
    which the delivered code is not meant to have)."""
    if test["state"] == "kept":
        return "kept"
    if test["state"] == "excluded" or test["public"] is None:
        return None
    return "public" if test["public"] else "coupled"


def _distinct(checks):
    """The test functions of some checks of a replay's record, each once: a test that two checks name
    is one test, with one state and one outcome on each side."""
    return {key: test for check in checks for key, test in check["tests"].items()}


def _counts(tests):
    """Per group (GROUPS) of some tests of a replay's record: how many there are (``tests``), how
    many of them a run on the original reported (``replayed``), how many of those passed there,
    how many of these pass on the delivered code and how many do not. A test that no run
    reported on the original is counted in ``tests`` alone: the replay knows nothing of it, which
    is another thing than a test the original does not pass."""
    counts = {group: {"tests": 0, "replayed": 0, "original_passed": 0, "candidate_passed": 0, "regressed": 0}
              for group in GROUPS}
    for test in tests:
        group = _group(test)
        if group is None:
            continue
        counts[group]["tests"] += 1
        counts[group]["replayed"] += test["original"] != "not_run"
        counts[group]["original_passed"] += test["original"] == "passed"
        counts[group]["candidate_passed"] += test["original"] == "passed" and test["candidate"] == "passed"
        counts[group]["regressed"] += test["verdict"] == "regressed"
    return counts


def _public_interface(tests):
    """Of some tests of a replay's record, those that use only the public interface, whatever became
    of them: the tests that the record of the left-out checks counts as ``public``
    (original_checks.summary). How many there are, and where the replay counts them: ``left``
    acceptance (the ``public`` group, the one a behaviour difference is read from), ``kept`` (a
    criterion again: counted in the group of that name, never among the public tests) or
    ``set_aside`` (in no group). The ``public`` group alone reads as "no public test" where the
    conversion recovered every one of them."""
    groups = [_group(test) for test in tests if test["public"] is True]
    return {"tests": len(groups), "left": groups.count("public"), "kept": groups.count("kept"),
            "set_aside": groups.count(None)}


def summary(record):
    """The totals of a replay's record: per group of tests (public, coupled, kept) how many there
    are, how many of them a run on the original reported, how many passed on the original, how
    many of those pass on the delivered code and how many do not (the rest of those that passed
    on the original were not run on the delivered code: their file's run there ended without a
    result); the tests that count in no group (set aside); where the tests that use only the
    public interface are counted (_public_interface); the test files run, those that were not run
    because nothing of them left acceptance, those whose run on either side ended without a
    result of its own (a timeout, a process that could not start), and the cases each side ran.
    Of the kept group only the tests that share a file with tests that left were run: its
    ``replayed`` says how many."""
    tests = list(_distinct(record["checks"]).values())
    files = [file for check in record["checks"] for file in check["files"]]
    ran = {file["file"] for file in files}

    def cases(side):
        return sum((file[side].get("cases") or {}).get("executed", 0) for file in files)
    return {**_counts(tests), "set_aside": sum(_group(test) is None for test in tests),
            "public_interface": _public_interface(tests), "files": len(files),
            "files_not_replayed": len({file for check in record["checks"] for file in check.get("not_replayed", ())} - ran),
            # A timeout, a process that could not start, a file that was not started any more.
            "files_without_result": sum(file[side].get("status") not in {"passed", "failed"}
                                        for file in files for side in ("original", "candidate")),
            "cases": {"original": cases("original"), "candidate": cases("candidate")}}


def view(record):
    """What a result or a report shows of a replay: its status, the totals, and per capability the
    counts of each group of its tests (public, coupled, kept), as the totals give them. Not of
    the public group alone: no public test leaves acceptance where the conversion recovers them,
    and every capability then read 0 beside totals that counted the tests that ran. A check of
    several capabilities counts under each: the numbers of two capabilities are not added up.
    No name of a check, a file or a test."""
    if record.get("status") != "completed":  # switched off, or it could not be made
        return {key: record[key] for key in ("status", "reason") if key in record}
    held = {}
    for check in record["checks"]:
        for capability in check["capabilities"] or [""]:
            held.setdefault(capability, []).append(check)
    return {"status": "completed", "summary": record["summary"],
            "capabilities": {capability: _counts(_distinct(checks).values())
                             for capability, checks in sorted(held.items())}}


def differences(record):
    """The public tests that passed on the original and do not pass on the delivered code, as the
    private record lists them for the owner: at most LISTED ids."""
    return sorted(key for key, test in _distinct(record.get("checks", [])).items()
                  if _group(test) == "public" and test["verdict"] == "regressed")[:LISTED]
