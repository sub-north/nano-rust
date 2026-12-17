# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance claims measured by the project's own benchmark command: command claims.

A designer-written benchmark (performance.py) is a function that runs on the processor without
weights or data, and it becomes a criterion only when slowing the leaf's Python functions slows
it. Neither fits a project whose performance is a model on a GPU: its designers may use no
weights, and the slowdown re-spends a function's processor time, which is blind to the time a GPU
kernel takes (leaf_test_validity._Slowdown). Field report: three GPU claims of one project were
drafted and none was frozen, while the project's own speed scripts repeated to within 1.5% and
2.9%. A command claim uses that script.

The manifest declares it (``performance_commands``, FIELD), beside the checks:

    {"id": "text-speed", "measures": "one sentence: what the command measures",
     "argv": ["python", "benchmarks/speed.py", "--weights", "/data/weights/model"],
     "scripts": ["benchmarks/speed.py"],        # the files of the benchmark itself, see below
     "numbers": [{"name": "tokens_per_second", "regex": "([0-9.]+) tokens/s", "direction": "higher",
                  "tolerance_percent": 5},
                 {"name": "first_token_ms", "json": "latency.first_token_ms", "direction": "lower"}],
     "memory": {"regex": "peak memory: ([0-9.]+) MiB", "tolerance_percent": 5},   # optional
     "repeats": 3, "gpus": 1, "timeout": 600,   # the defaults (REPEATS, GPUS, TIMEOUT)
     "env": {...}, "env_allowlist": [...], "network": false, "sandbox": "bwrap", "stdin": "..."}  # as a check's

- A **number** is found in what the command prints: by ``regex`` (a pattern with exactly one
  group; the last match in the standard output, else the last in the standard error) or by
  ``json`` (a path of keys and indexes, ``a.b[0].c``, into the JSON document the command prints:
  the whole standard output, or its last line that is a JSON object or array). A pattern is run
  on one line of the output at a time, from the last line back (a line ends at a line feed or a
  carriage return; of a line longer than MAX_LINE characters its end is searched), and for
  SEARCH_SECONDS at most: what the code under test prints decides neither how long a measurement
  takes to read nor which line a number is taken from. A run that printed more than
  MAX_OUTPUT_BYTES is read for no number (``output_truncated``): what is kept of it is its
  beginning, and a figure of a progress line is no result. ``direction`` says
  whether a higher or a lower figure is better, ``tolerance_percent`` how much worse a candidate
  may be (the owner's performance tolerance where it is left out) and ``max_spread_percent`` how
  much the original's own repeats may differ (half the tolerance where it is left out).
- ``memory`` is a peak-memory figure the command prints, taken the same way: a number of its own
  (MEMORY), lower is better, with its own tolerance.
- A number may be one the verifier measures itself, for a project whose claim is that a command
  is fast and that has no benchmark which prints a figure: ``{"name": "seconds", "measured":
  "wall_seconds"}`` in the place of a pattern (MEASURED: ``wall_seconds``, from the start of the
  run's process to its end; ``cpu_seconds``, the processor time of the process and of what it
  waited for; ``peak_rss_mib``, the largest resident set of one of them). Lower is better for
  each. It is taken as the process is reaped (verification._run_process), so it is there for
  every run that passed, whatever the run printed.
- ``gpus``: how many GPUs the command runs with, on one node (0: none, and the devices are hidden
  from it). ``timeout``: what one run may take, in seconds, on either side.
- ``scripts`` are the files of the original that are the benchmark: both sides run the SAME ones.
  The original's bytes of each are written into the candidate's tree before a measurement, whatever
  the candidate holds at those paths, as the original's test files are lent to a candidate's
  checks: a candidate is never measured by a benchmark its author rewrote.
  They may lie outside the selection (a benchmark program under ``tools/`` of a project whose
  edition holds ``src/`` alone): a candidate that has nothing at such a path is given the file
  all the same. The build files of the benchmark program are scripts like its sources.

A command that is a program the project builds says how it is built (all optional; a claim without
them is measured as it always was):

    {"id": "bench-cpu", "measures": "...",
     "files": [{"path": "nanolize-bench/CMakeLists.txt", "content": "..."}],
     "scripts": ["tools/bench/bench.cpp"],
     "build": [{"argv": ["cmake", "-S", "nanolize-bench", "-B", "build", "-G", "Ninja"], "timeout": 300},
               {"argv": ["cmake", "--build", "build", "--target", "bench", "-j", "{cpus}"], "timeout": 900}],
     "argv": ["build/bin/bench", "-m", "{env:MODEL}", "-t", "{cpus}"],
     "env": {"MODEL": "/data/models/small.gguf"}, "capabilities": ["inference"], ...}

- ``build``: one to MAX_BUILD_STEPS steps ``{argv, timeout, env, network}``, run in this order,
  once, in the tree of each side: after the tree is exported and the original's ``scripts`` and
  the claim's ``files`` are written into it, and before the first run. So what a candidate's side
  compiles into the benchmark program is always the original's benchmark source. A step's time
  limit (BUILD_TIMEOUT where it names none) is its own: ``timeout`` stays what one run may take.
  A step has the claim's environment and its own ``env`` over it, and it keeps the network where
  it runs confined unless it says ``"network": false``, as a preparation recipe does; a run never
  has it unless the claim says so. Each side is built where it is measured, in the batch that
  measures it: a binary built elsewhere is never run. So the trees a claim is built in are
  exports of their own that are lent nothing, on either side: neither what the job's
  preparation left beside the source nor the native binaries of a checkout, which the trees of
  a claim without a build are lent as on main. (Lent them, a build that goes by time stamps did
  nothing on the original, which ran the program the preparation had compiled where the worker
  is, and a build that keeps a cache of its configuration failed on the lent one.) And a
  candidate is built from its own source: before its build two things are taken out of its
  tree, and its build's record says how many and of which kind (``products_removed``,
  ``products_removed_kinds``) and names them, up to a bound (``products_removed_files``); a
  criterion of the claim that then does not pass tells the candidate's author which of its own
  files went and why (``author_removed``). What it holds at a path the original's build CREATED (the
  build's products: the paths the original's tree did not hold before its build; a file of the
  repository that the build writes into, a header it stamps or a lock file it brings up to
  date, is the project's file and stays as the candidate has it). And every file that is a
  compiled product by its first bytes, whatever its name and wherever it lies (compiled_kind:
  an object, a program, a library, an archive, a precompiled header, bitcode, a class file),
  unless the original's tree holds the same bytes at that path: an object committed beside a
  slower source under another name, or a precompiled header beside a slower header, is not
  what the candidate's build is given. A row whose original's build created nothing in its
  tree, or not the program the claim starts, says so (``build_left_nothing``): such a build
  writes elsewhere, where no tree of a side is its own. ``"build": "prepare"``
  takes the job's preparation recipes as the steps (``{worktree}`` in them is the side's tree).
- ``files``: at most MAX_FILES small files of the verifier's own, ``{path, content}``, written
  into the tree of every side before the build (a build shell: a few lines of CMake that add the
  tree as a subdirectory and build the benchmark program from the original's sources, where the
  project's own target cannot be configured in a reduced tree). They are neither the original's
  nor a candidate's: a path the original holds is refused (name that file under ``scripts``), and
  whatever a candidate holds there is replaced. The contract keeps the digest of each.
- ``{env:NAME}`` in an argument of ``argv`` or of a step's argv is replaced, when the process is
  started, by the value of NAME in the claim's ``env`` (a step's own ``env`` first): a compiled
  program takes the path of its model as an argument, and the manifest, the contract's check and
  a verification bundle keep the placeholder, not the path. ``{cpus}`` is replaced by the number
  of processors the run has.
- ``capabilities``: the leaves that do the work the command times (their ids). Nothing here
  reads it but the check of the list; a failed number is then one of those capabilities
  (performance_claims).
- ``cpus``: the processors every run of the command is confined to, on both sides the same
  ones: N of those the measuring process may use (the affinity of the process that is
  started, which its threads and children inherit; the command is not changed), which the
  measurement holds for as long as its runs last, so that no other measurement of the account
  on the machine runs on them (``processors``; one that cannot have enough of its own in its
  time takes the free ones and, for the rest, runs on another's, and both then say so:
  ``cpus_contended``, with which a criterion that reads slower decides nothing). A multi-threaded
  benchmark on a node it shares with other jobs repeats to a few percent on fixed processors and
  to ten or more where the scheduler moves it. The batch asks the scheduler for at least N
  processors, and ``{cpus}`` is then N: write it for the threads of the program. (In a step of
  ``build`` the placeholder is the processors the step has, which is not confined.)

Every build step and every run of a command claim is a step under limits (verification.limited):
it is started behind a limit of processes and watched, and one whose processes become too many
or hold too much memory is ended, with all of them, and says so (``over_limit``; the run or the
build keeps which limit, ``limit``). The numbers are verification.LIMITS' and the memory the
batch has, unless the claim says ``"limits": {"processes": N, "memory_mb": M}``. A build and a
benchmark are code of the project and of a candidate, run on a node that other jobs share. A run
whose numbers the verifier measures itself is waited for to its last process, and processes that
are still there when the claim's time is over are such a limit too (``seconds``). A step that
did not pass names what it left in the memory file system, and what was removed there with a
step the verifier ended (``memory_files_left``, ``memory_files_removed``; _ended).

Three things make the numbers of a built program steadier (the first two only for a claim with a
``build``, so that a claim without one is compared as it always was). In a comparison the
original is built twice, in two trees, and the three programs run in turns: what the two
builds of the same code differ by is noise (``noise_percent``: by how much the worse of the two
figures is worse than the better, whichever was built first), and where it exceeds the
number's tolerance the allowed difference is widened to performance.WIDEN times the noise and
the record says so (``widened``), or nothing is decided where that is more than
performance.MAX_ALLOWED_PERCENT (``too_noisy``), which is the rule of the designed benchmark
files. The candidate is held against the better of the two builds (``held_against``: which
one), and the repeats of both builds have to be steady for a criterion to decide (the first
build's ``spread_percent``, the second's ``original_again_spread_percent``). And from
STEADY_REPEATS repeats on, the spread of a number's repeats is taken without
the one value farthest from their median (``spread_without_farthest``): a multi-threaded run
is slow once in eight or ten times, which three repeats rarely meet and five would otherwise
be undone by.

A build that does not pass is no failed measurement of a number. At the freeze the claim is
``not_measured`` with ``build_failed_on_original`` and keeps the step, its exit code and the
output's tail for the owner. In a comparison every criterion of the claim ends ``error`` with
``build_failed``, and the record keeps where the compiler placed its errors (``places``: the
file, the line and the compiler's word, ``error`` or ``fatal error``, read as the output of a
failed preparation recipe is read, job_tools.freeze._DIAGNOSTIC; never the message), which an
author may be told for its own files (``author_places``).

Weights and data come from the manifest's ``asset_directories`` and compile caches go to its
``cache_directories``, each side of a measurement into a directory of its own (check_sandbox):
every run is a check of the verifier's (``check``) and carries the two lists as the manifest's
checks do.

**Freezing** (``freeze``, when the job's contract is frozen): the original is run ``repeats``
times where the comparisons will run (the job's checks' place; the partition for GPU measurements
where the owner names one). A number is a criterion only when its repeats are steady: their
relative spread, (largest - smallest) / median, is at most its ``max_spread_percent``. One that is
not is kept as a measurement and says ``not_stable`` with the spread that was measured. No leaf is
slowed for a command claim (see above): steadiness on the original is its validity.

**Comparing** (``compared``, in performance.compare): the original and the candidate run the
command in turns, ``repeats`` times each, in one batch on one machine, and for each number the
candidate's median is held against the original's median of that same batch, in the number's
direction, with its tolerance. No figure of the freeze is compared with a later one. Where the
original's repeats of the batch are less steady than at the freeze allowed, the number decides
nothing (``too_noisy``). A number that the candidate's output does not hold is a failure of the
measurement that says so (``number_not_found``) and keeps the tail of the output, in the
comparison's record, which is the owner's; so is a command that fails (``command_failed``).

A command claim is measured also for a candidate whose behavior comparison left gaps
(job_tools.verify.observe_performance): the project's own script shows what it shows, and the
record then says that the behavior was not fully verified (performance.UNVERIFIED).

The trial before a job is submitted (check_trial) runs every claim once, with its build, where
the job's measurements will run: on the original and, where the plan's selection removes source,
in the reduced tree in a candidate's place. It sends the batch a comparison sends, with one run
of each side and each side for itself, and ``tried`` says what it showed: whether the declaration
finds its numbers, whether the program builds in both trees, how long a build and a run take,
and what one comparison of a candidate will take. ``run_once`` runs one claim once in a tree, for
a caller that has no plan.

What stays with the owner: the command, the sentence, the patterns and every output tail are in
the manifest, the contract and the comparison's record alone. A tool's answer and a public view
read ids, names, enums and numbers (performance_evidence.command_rows).
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from . import verification as core

FIELD = "performance_commands"   # the manifest's field
MAX_COMMANDS = 8                 # command claims a manifest may declare
MAX_NUMBERS = 8                  # numbers one command claim may name (its memory figure is one more)
MAX_SCRIPTS = 32                 # files of the benchmark one command claim may name
MAX_MEASURES = 300               # characters of the sentence that says what is measured
MAX_PATTERN = 500                # characters of a regular expression or of a JSON path
REPEATS = 3                      # how often each side runs the command, unless the claim says
_REPEATS = (2, 10)               # ... within these: one run shows no spread
GPUS = 1                         # the GPUs a command runs with, unless the claim says
MAX_GPUS = 64
TIMEOUT = 600                    # seconds one run may take, unless the claim says
DIRECTIONS = ("higher", "lower")  # which figure of a number is the better one
MEMORY = "peak_memory"           # the name of a claim's memory figure among its numbers
MEASURED = ("wall_seconds", "cpu_seconds", "peak_rss_mib")  # what the verifier itself measures of a run, for a number that names one
MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # of a run's output that is read for the numbers
TAIL = 2000                      # characters of each stream a record keeps of a run that failed or lacks a number
MAX_LINE = 2000                  # characters of one line of the output a pattern is run on: the end of a longer line
SEARCH_SECONDS = 5.0             # what the search for one number in one stream of the output may take
PREFIX = "command:"              # before a claim's id: how a batch names the claim among its files
MAX_BUILD_STEPS = 4              # steps the build of one command claim may have
BUILD_TIMEOUT = 600              # seconds one build step may take, unless the step says
PREPARE = "prepare"              # a claim's ``build`` that is the job's preparation recipes
MAX_FILES = 8                    # the verifier's own files one command claim may carry
MAX_FILE_BYTES = 64 * 1024       # bytes of one of them
MAX_CAPABILITIES = 64            # capabilities one command claim may name
MAX_BUILD_OUTPUT_BYTES = 4 * 1024 * 1024  # of the start of a build step's output that is read for the compiler's places
MAX_PLACES = 20                  # places of the compiler's errors a record keeps of a build that did not pass
MAX_ERROR_LINES = 5000           # error lines of a failed build's output that are read for a place
PLACES_SECONDS = 5.0             # what reading a failed build's output for its places may take
BUILD_TAIL_BYTES = 4 * 1024 * 1024  # of the end of a build step's output that is kept where it printed more than is read
MAX_ERROR_KEPT = 20              # lines that hold an error which a record keeps of a failed build step, beside its end
ERROR_CONTEXT = 3                # lines kept behind the first of them: what the compiler shows of the place
MAX_ERROR_LINE = 300             # characters kept of one such line
COMPILED_HEAD = 1024             # bytes of a file's start that say whether it is a compiled product (compiled_kind)
MAX_EXPORT_ERROR = 300           # characters kept of the words of an error that kept a tree from being exported
_ERROR_LINE = re.compile(r"\b(?:fatal error|error|Error)\b")  # a line of a build's output that holds the word
# A line that holds a message of a compiler, a linker or a build tool, which the word alone does not make one:
# the word before a colon or a bracket ("error:", "fatal error:", "error[E0432]"), after a place ("file:12:5
# error", "file(12): error"), a linker's own words, and a build tool's line for the step that failed.
_ERROR_MESSAGE = re.compile(
    r"\b(?:fatal error|error|Error)\b\s*[:\[]"
    r"|:\d+(?::\d+)?:?\s+(?:fatal error|error)\b"
    r"|\(\d+(?:,\d+)?\)\s*:\s*(?:fatal error|error)\b"
    r"|\bundefined reference to\b|\bundefined symbol\b|\bmultiple definition of\b"
    r"|\*\*\* .*\bError \d+|\bCMake Error\b")
_UNDEFINED = re.compile(r"undefined reference to|undefined symbol|unresolved external symbol")  # a linker's words for a name nobody defines
CPUS_WORD = "{cpus}"             # in an argument: the number of processors the run has
MAX_CPUS = 1024                  # processors a claim may confine its runs to
_LIMITS = {"processes": (16, 1000000), "memory_mb": (64, 16 * 1024 * 1024)}  # what a claim's ``limits`` may say
STEADY_REPEATS = 5               # from this many repeats on, a spread is taken without the value farthest from the median
# Why a command claim is not measured, or a number of it is no criterion: every code a contract may give.
REASONS = ("not_stable", "number_not_found", "output_truncated", "not_positive", "fails_on_original", "too_slow", "not_started",
           "script_missing", "no_gpu_available", "trial_unavailable", "budget_exhausted", "export_unavailable",
           "symlink_escapes_export", "frozen_tree_mismatch", "freeze_not_run", "build_failed_on_original",
           "build_not_configured", "over_limit")
_FIELDS = ("id", "measures", "argv", "scripts", "numbers", "memory", "repeats", "gpus", "timeout", "env",
           "env_allowlist", "network", "sandbox", "stdin", "build", "files", "capabilities", "cpus", "limits")
_CHECK_FIELDS = ("argv", "timeout", "env", "env_allowlist", "network", "sandbox", "stdin")  # a check's, as a claim names them
_STEP_FIELDS = ("argv", "timeout", "env", "network")  # of one step of a claim's build
_PLACEHOLDER = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}|" + re.escape(CPUS_WORD))
_CAPABILITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")  # a capability's id, as a manifest takes one
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}\Z")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
_STEP = r"(?:[A-Za-z_][A-Za-z0-9_-]{0,99}|\[\d{1,6}\])"
_JSON_PATH = re.compile(_STEP + r"(?:\." + r"[A-Za-z_][A-Za-z0-9_-]{0,99}" + r"|\[\d{1,6}\])*\Z")
_STEPS = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\[\d+\]")
_LINE_ENDS = re.compile(r"[\r\n]+")


# The declaration: a manifest's ``performance_commands``.

def _percent(value, label, least=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not least < value <= 500:
        raise ValueError(f"{label} must be a number above {least:g} and at most 500")
    return value


def _number(value, label, memory=False):
    """One number of a claim (``memory``: its memory figure, which has no name and no direction
    of its own), checked and written as a manifest keeps it."""
    allowed = {"regex", "json", "tolerance_percent", "max_spread_percent", *(() if memory else ("name", "direction"))}
    if not memory and isinstance(value, dict) and "measured" in value:
        return _measured(value, label)
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError(f"{label} is an object {{" + ", ".join(sorted(allowed)) + "}")
    kept = {}
    if not memory:
        if not isinstance(value.get("name"), str) or not _NAME.match(value["name"]) or value["name"] == MEMORY:
            raise ValueError(f"{label}: name must be 1 to 40 of the characters a-z, 0-9 and _, start with a letter "
                             f"and not be {MEMORY} (the name of the memory figure)")
        kept["name"] = value["name"]
    if ("regex" in value) == ("json" in value):
        raise ValueError(f"{label} says how the number is found by exactly one of regex and json")
    if "regex" in value:
        pattern = value["regex"]
        try:
            groups = re.compile(pattern).groups if isinstance(pattern, str) and 0 < len(pattern) <= MAX_PATTERN else None
        except (re.error, RecursionError, OverflowError):
            groups = None
        if groups != 1:
            raise ValueError(f"{label}: regex must be a regular expression of at most {MAX_PATTERN} characters with "
                             "exactly one group, which holds the number")
        kept["regex"] = pattern
    else:
        path = value["json"]
        if not isinstance(path, str) or len(path) > MAX_PATTERN or not _JSON_PATH.match(path):
            raise ValueError(f"{label}: json must be a path of keys and indexes into the JSON the command prints, "
                             "like results.tokens_per_second or runs[0].seconds")
        kept["json"] = path
    if not memory:
        if value.get("direction") not in DIRECTIONS:
            raise ValueError(f'{label}: direction must be "higher" or "lower": which figure is the better one')
        kept["direction"] = value["direction"]
    for key in ("tolerance_percent", "max_spread_percent"):
        if key in value:
            kept[key] = _percent(value[key], f"{label}: {key}")
    return kept


def _measured(value, label):
    """A number of a claim that the verifier measures itself (``measured``: one of MEASURED),
    checked and written as a manifest keeps it. It is found in no output, so it names neither
    ``regex`` nor ``json``, and lower is better for each of the three: it may say so, and says so
    where it is kept."""
    allowed = {"name", "measured", "direction", "tolerance_percent", "max_spread_percent"}
    if set(value) - allowed:
        raise ValueError(f"{label} is measured by the verifier and is an object {{" + ", ".join(sorted(allowed)) + "}: it is "
                         "found in no output, so it names neither regex nor json")
    if not isinstance(value.get("name"), str) or not _NAME.match(value["name"]) or value["name"] == MEMORY:
        raise ValueError(f"{label}: name must be 1 to 40 of the characters a-z, 0-9 and _, start with a letter "
                         f"and not be {MEMORY} (the name of the memory figure)")
    if value["measured"] not in MEASURED:
        raise ValueError(f"{label}: measured must be one of " + ", ".join(MEASURED) + ": what the verifier measures of the "
                         "run's process itself")
    if value.get("direction", "lower") != "lower":
        raise ValueError(f'{label}: direction of a measured number is "lower": less time and less memory are better')
    kept = {"name": value["name"], "measured": value["measured"], "direction": "lower"}
    for key in ("tolerance_percent", "max_spread_percent"):
        if key in value:
            kept[key] = _percent(value[key], f"{label}: {key}")
    return kept


def _placeholders(argv, env, label):
    """Refuse an ``argv`` that names ``{env:NAME}`` for a NAME ``env`` has not: the placeholder is
    replaced by that value when the process is started (``stated``), and one that stayed as it is
    written would be a path the program cannot open."""
    missing = sorted({found.group(1) for argument in argv for found in _PLACEHOLDER.finditer(argument)
                      if found.group(1) and found.group(1) not in env})
    if missing:
        raise ValueError(f"{label} names {{env:{missing[0]}}}, and env has no {missing[0]}: the placeholder is replaced by "
                         "that value of the claim's env when the process is started")


def _build(value, env):
    """A claim's ``build``, checked and written as a manifest keeps it: PREPARE, or its steps, each
    with its time limit. ``env``: the claim's own, which a step's ``{env:NAME}`` may name."""
    if value == PREPARE:
        return PREPARE
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_BUILD_STEPS:
        raise ValueError(f'build must be "{PREPARE}" (the job\'s preparation recipes are the steps) or a list of 1 to '
                         f"{MAX_BUILD_STEPS} steps {{" + ", ".join(_STEP_FIELDS) + "}, which are run once in the tree "
                         "of each side before its first run")
    steps = []
    for index, step in enumerate(value, 1):
        where = "build step #%d" % index
        if not isinstance(step, dict) or set(step) - set(_STEP_FIELDS):
            raise ValueError(f"{where} is an object {{" + ", ".join(_STEP_FIELDS) + "}")
        try:
            made, = core._checks([{"name": where, "timeout": BUILD_TIMEOUT, **step}])  # a step is run as a check is
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        _placeholders(made["argv"], {**env, **made.get("env", {})}, where + ": argv")
        steps.append({key: copy.deepcopy(made[key]) for key in _STEP_FIELDS if key in made})
    return steps


def _own_path(name):
    """Whether ``name`` is a path a claim may give a file of the verifier's own: relative, in the
    form every record spells it, inside the tree and outside Git's store, on one line."""
    return (isinstance(name, str) and bool(name) and not Path(name).is_absolute() and Path(name).as_posix() == name
            and bool(Path(name).parts)  # "." names the tree itself, which is no file's place
            and not {"..", ".git"} & set(Path(name).parts) and not any(ord(character) < 32 for character in name))


def _carried(value, scripts, root):
    """A claim's ``files``, checked and written as a manifest keeps them, sorted by path. ``root``
    (a manifest being planned on this host): none lies at a path the original holds, or below
    something of the original that is no directory."""
    described = (f"files must be a list of 1 to {MAX_FILES} files {{path, content}} of the verifier's own (a relative path "
                 f"and at most {MAX_FILE_BYTES} bytes of text each), which are written into the tree of each side "
                 "before its build")
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_FILES:
        raise ValueError(described)
    found = {}
    for item in value:
        if not isinstance(item, dict) or set(item) != {"path", "content"} or not _own_path(item["path"]) \
                or not isinstance(item["content"], str) or item["path"] in found:
            raise ValueError(described)
        try:
            size = len(item["content"].encode("utf-8"))
        except UnicodeEncodeError:
            raise ValueError(described) from None
        if size > MAX_FILE_BYTES:
            raise ValueError(described)
        found[item["path"]] = item["content"]
    names = [*found, *scripts]
    for name in found:
        other = next((other for other in names if other != name and ((other + "/").startswith(name + "/")
                                                                      or (name + "/").startswith(other + "/"))), None)
        if name in scripts or other is not None:
            raise ValueError(f"files names {name}, which " + ("is one of the scripts" if name in scripts else
                             f"lies on the path of {other}") + ": a file of the verifier's own has a path of its own")
        held = Path(root) / name if root is not None else None
        if held is not None and (held.is_symlink() or held.exists() or any(
                (parent.is_symlink() or parent.exists()) and (parent.is_symlink() or not parent.is_dir())
                for parent in held.parents if Path(root) in parent.parents)):
            raise ValueError(f"files names a path the original holds: {name} (a file of the original that both sides "
                             "are to use is named under scripts; files are the verifier's own, at paths of their own)")
    return [{"path": name, "content": found[name]} for name in sorted(found)]


def _claim(value, label, root):
    def refuse(problem):
        raise ValueError(f"Manifest {FIELD} {label}: {problem}")

    if not isinstance(value, dict):
        refuse("a command claim is an object {" + ", ".join(_FIELDS) + "}")
    unknown = sorted(str(key) for key in value if key not in _FIELDS)
    if unknown:
        refuse("unknown " + ("field " if len(unknown) == 1 else "fields ") + ", ".join(unknown)
               + " (a command claim is {" + ", ".join(_FIELDS) + "})")
    measures = " ".join(value["measures"].split()) if isinstance(value.get("measures"), str) else ""
    if not measures or len(measures) > MAX_MEASURES or any(ord(character) < 32 for character in measures):
        refuse(f"measures must be one sentence of 1 to {MAX_MEASURES} characters: what the command measures")
    repeats, gpus = value.get("repeats", REPEATS), value.get("gpus", GPUS)
    if type(repeats) is not int or not _REPEATS[0] <= repeats <= _REPEATS[1]:
        refuse(f"repeats must be an integer from {_REPEATS[0]} to {_REPEATS[1]}: one run shows no spread")
    if type(gpus) is not int or not 0 <= gpus <= MAX_GPUS:
        refuse(f"gpus must be an integer from 0 to {MAX_GPUS}: the GPUs of one node the command runs with")
    scripts = value.get("scripts")
    if (not isinstance(scripts, list) or not 1 <= len(scripts) <= MAX_SCRIPTS or len(set(map(str, scripts))) != len(scripts)
            or not all(isinstance(name, str) and name and not Path(name).is_absolute() and ".." not in Path(name).parts
                       and "\x00" not in name and Path(name).as_posix() == name for name in scripts)):
        refuse(f"scripts must list 1 to {MAX_SCRIPTS} distinct relative file paths of the original: the files of the "
               "benchmark itself, which both sides run in the original's version")
    for name in scripts:
        # An ordinary file reached through no link, as a carried file is: the verifier writes its bytes into
        # every candidate that is measured.
        if root is not None and (not (Path(root) / name).is_file()
                                 or (Path(root) / name).resolve() != Path(root).resolve() / name):
            refuse("scripts names no ordinary file of the original: " + name)
    numbers = value.get("numbers", [])
    if not isinstance(numbers, list) or len(numbers) > MAX_NUMBERS:
        refuse(f"numbers must be a list of at most {MAX_NUMBERS} numbers {{name, regex or json, direction, "
               "tolerance_percent, max_spread_percent}")
    try:
        found = [_number(item, "number #%d" % index) for index, item in enumerate(numbers, 1)]
        memory = _number(value["memory"], "memory", memory=True) if value.get("memory") is not None else None
    except ValueError as error:
        refuse(str(error))
    if len({item["name"] for item in found}) != len(found):
        refuse("two numbers have the same name")
    if not found and memory is None:
        refuse("a command claim names at least one number or a memory figure to take from the output")
    kept = {"id": value["id"], "measures": measures,
            **{key: copy.deepcopy(value[key]) for key in _CHECK_FIELDS if key in value},
            "scripts": sorted(scripts), "numbers": found, **({"memory": memory} if memory is not None else {}),
            "repeats": repeats, "gpus": gpus}
    kept.setdefault("timeout", TIMEOUT)
    try:
        check(kept)  # a command the verifier would refuse as a check is refused here, with its words
        _placeholders(kept["argv"], kept.get("env", {}), "argv")
        # What a claim without them does not have: how the command's program is built (see the module).
        if value.get("build") is not None:
            kept["build"] = _build(value["build"], kept.get("env", {}))
        if value.get("files") is not None:
            kept["files"] = _carried(value["files"], kept["scripts"], root)
    except ValueError as error:
        refuse(str(error))
    named = value.get("capabilities")
    if named is not None:
        if not isinstance(named, list) or not 1 <= len(named) <= MAX_CAPABILITIES or len(set(map(str, named))) != len(named) \
                or not all(isinstance(name, str) and _CAPABILITY.match(name) for name in named):
            refuse(f"capabilities must list 1 to {MAX_CAPABILITIES} distinct ids of capabilities of the manifest: the leaves "
                   "that do the work the command times")
        kept["capabilities"] = list(named)
    if value.get("cpus") is not None:
        if type(value["cpus"]) is not int or not 1 <= value["cpus"] <= MAX_CPUS:
            refuse(f"cpus must be an integer from 1 to {MAX_CPUS}: the processors every run of the command is confined to, "
                   "the same ones on both sides")
        kept["cpus"] = value["cpus"]
    if value.get("limits") is not None:
        stated = value["limits"]
        if not isinstance(stated, dict) or not stated or set(stated) - set(_LIMITS) or not all(
                type(stated[key]) is int and _LIMITS[key][0] <= stated[key] <= _LIMITS[key][1] for key in stated):
            refuse("limits is an object {processes, memory_mb}: how many more processes of the account a build step or a "
                   "run of the claim may start (%d to %d) and how many megabytes its processes may hold together (%d to %d)"
                   % (*_LIMITS["processes"], *_LIMITS["memory_mb"]))
        kept["limits"] = {key: stated[key] for key in _LIMITS if key in stated}
    return kept


def listed(value, root=None):
    """A manifest's ``performance_commands``, checked: [] for a manifest that has none, else a list
    of at most MAX_COMMANDS command claims as the normalized manifest keeps them (see the module),
    every field by its type and bound, the ids unique. With ``root`` (a manifest being planned on
    this host) every script must be an ordinary file of the original. A claim that is refused is
    named by its id, or by its place in the list while it has no valid one."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_COMMANDS:
        raise ValueError(f"Manifest {FIELD} must be a list of at most {MAX_COMMANDS} command claims")
    found, seen = [], set()
    for index, item in enumerate(value, 1):
        label = "#" + str(index)
        if isinstance(item, dict) and "id" in item:
            if not isinstance(item["id"], str) or not _ID.match(item["id"]):
                raise ValueError(f"Manifest {FIELD} {label}: id must be 1 to 40 of the characters a-z, 0-9 and -, "
                                 "and not start with -")
            label = item["id"]
            if label in seen:
                raise ValueError(f"Manifest {FIELD} {label}: the id is used twice in the list")
            seen.add(label)
        elif isinstance(item, dict):
            raise ValueError(f"Manifest {FIELD} {label}: it has no id")
        found.append(_claim(item, label, root))
    # The claims of one batch are measured in the same trees: a path that one claim gives a file of the verifier's
    # holds that file for all of them.
    written, scripts = {}, {name for claim in found for name in claim["scripts"]}
    carried = {entry["path"] for claim in found for entry in claim.get("files") or ()}
    for claim in found:
        for entry in claim.get("files") or ():
            name = entry["path"]
            other = next((other for other in sorted(scripts) if (other + "/").startswith(name + "/")
                          or (name + "/").startswith(other + "/")), None)
            # A file of another claim that lies on this one's path (x of one, x/y of the other): no tree holds both.
            across = next((other for other in sorted(carried) if other != name and ((other + "/").startswith(name + "/")
                                                                                 or (name + "/").startswith(other + "/"))), None)
            if written.setdefault(name, entry["content"]) != entry["content"] or other is not None or across is not None:
                raise ValueError(f"Manifest {FIELD} {claim['id']}: files names {name}, which another claim of the list "
                                 + (f"names among its scripts ({other})" if other is not None else
                                    f"has a file on the path of ({across})" if across is not None else "gives another content")
                                 + ": the claims of a manifest are measured in the same trees")
    return found


def attributed(commands, capabilities):
    """Refuse a list of command claims (``listed``'s) that names, under ``capabilities``, something
    that is no leaf of the manifest's ``capabilities`` (its normalized nodes): the leaves that do
    the work a command times are what a failed number is traced to."""
    parents = {node.get("parent") for node in capabilities}
    leaves = {node["id"] for node in capabilities if node["id"] not in parents}
    for claim in commands:
        unknown = [name for name in claim.get("capabilities") or () if name not in leaves]
        if unknown:
            raise ValueError(f"Manifest {FIELD} {claim['id']}: capabilities names {unknown[0]}, which is no leaf "
                             "capability of the manifest")


def declared(manifest):
    """The command claims of a normalized ``manifest`` (a plan's, a job's configuration's): [] for
    one that declares none, and for anything that is no manifest."""
    value = manifest.get(FIELD) if isinstance(manifest, dict) else None
    return list(value) if isinstance(value, list) else []


def review_notes(commands, tolerance):
    """What a review's page says of the manifest's command claims before a job is submitted
    (performance_claims.review_notes puts these lines after the claims): [] for none, else one
    line that says what will be run and how often, and one line for each claim: its id, its
    numbers with which way is better and how much worse a candidate may be (``tolerance``: the
    owner's, for a number that names none), and its repeats, GPUs and time limit. Neither the
    command nor the claim's sentence is on the page: a command may name a path of this machine,
    and the page may be public."""
    commands = list(commands or ())
    if not commands:
        return []
    lines = ["Performance acceptance measures the project's own benchmark commands: "
             + (f"the {len(commands)} command claims" if len(commands) > 1 else "the one command claim") + " listed "
             "below. Each command is run on the original while the contract is frozen, and a number of it becomes a "
             "criterion only when the original's repeats are steady; for each measured candidate the original and "
             "the candidate run it in turns, both with the original's version of the benchmark's files. The list is "
             "shown here, not edited: for another list, tell the agent that started this review."]
    for command in commands:
        numbers = ", ".join(
            ("peak memory" if spec.get("memory") else spec["name"]) + f" ({spec['direction']} is better, up to "
            + "%g%% worse allowed)" % spec.get("tolerance_percent", tolerance) for spec in specs(command))
        gpus, build, cpus = command["gpus"], command.get("build"), command.get("cpus")
        lines.append(f"Performance command {command['id']}: {numbers}. Runs: {command['repeats']} on each side, "
                     + ("without a GPU" if not gpus else "with %d GPU%s on one node" % (gpus, "" if gpus == 1 else "s"))
                     + ("" if not cpus else ", on the same %d processor%s" % (cpus, "" if cpus == 1 else "s"))
                     + ", at most %g s each." % command["timeout"]
                     # Of a claim that says how its program is built: a claim without a build reads as it did.
                     + ("" if not build else " Each side is built first, in its own tree, where it is measured: "
                        + ("by the job's preparation recipes." if build == PREPARE else
                           "%d step%s, at most %g s together." % (len(build), "" if len(build) == 1 else "s",
                                                                  sum(step["timeout"] for step in build)))))
    return lines


def specs(command):
    """The numbers a run of ``command`` (a normalized claim) is read for: its numbers and, where it
    has one, its memory figure as the number MEMORY, for which lower is better."""
    memory = command.get("memory")
    return [*command["numbers"], *([{"name": MEMORY, "direction": "lower", **memory, "memory": True}] if memory else [])]


def check(command, manifest=None):
    """The verifier's check of one run of ``command``: its argv, time limit, environment and
    sandbox words as any check has them, compared by exit, with the GPUs it declares (a batch asks
    the scheduler for the most its checks declare, on one node). A command that declares none
    cannot see a device (performance.HIDDEN_DEVICES), as a benchmark file of the processor cannot.
    ``manifest``: the one that declares it; its asset and cache directories are the check's, as
    they are every check's of that manifest (capability_verification._all_checks)."""
    from .performance import HIDDEN_DEVICES
    made = {"name": "performance-command-" + command["id"], "compare": "exit",
            **{key: copy.deepcopy(command[key]) for key in _CHECK_FIELDS if key in command}}
    if command["gpus"]:
        made["gpus"] = command["gpus"]
    else:
        made["env"] = {**made.get("env", {}), **HIDDEN_DEVICES}
    for field, named in (("assets", "asset_directories"), ("caches", "cache_directories")):
        if (manifest or {}).get(named):
            made[field] = list(manifest[named])
    return core._checks([made])[0]


def steps(command, manifest=None, recipes=None):
    """The steps of the build of ``command`` (a normalized claim) as checks of the verifier's, in
    the order they run: [] for a claim without a build, and None for one whose build is the job's
    preparation recipes (PREPARE) where the job has none. ``recipes``: the job's
    ``prepare_checks``, with the job's own placeholders replaced and ``{worktree}`` left as it
    is, for the tree a step runs in.

    A step of the claim's own is a check with the step's argv and time limit, the claim's
    environment with the step's over it (and no device where the claim declares no GPU, as for
    its runs), the claim's allowlist and sandbox word, the directories of ``manifest`` and the
    GPUs the claim declares. It keeps the network where it runs confined unless it says no: a
    build may fetch what it compiles against, as a preparation recipe may. A recipe is the check
    the job's preparation runs, without the inputs it declares for the job, and with the
    manifest's directories where it names none (capability_verification.with_directories)."""
    from .performance import HIDDEN_DEVICES
    build = command.get("build")
    if not build:
        return []
    name = "performance-build-" + command["id"] + "-%d"
    if build == PREPARE:
        if not recipes:
            return None
        from .capability_verification import with_directories
        made = [with_directories(manifest, {"network": True, **{key: copy.deepcopy(value) for key, value in recipe.items()
                                                                if key != "inputs"}, "name": name % index, "compare": "exit"})
                for index, recipe in enumerate(recipes, 1)]
        return core._checks(made)
    base, made = check(command, manifest), []
    for index, step in enumerate(build, 1):
        env = {**command.get("env", {}), **step.get("env", {}), **({} if command["gpus"] else HIDDEN_DEVICES)}
        made.append({"name": name % index, "compare": "exit", "argv": list(step["argv"]), "timeout": step["timeout"],
                     "network": step.get("network", True), **({"env": env} if env else {}),
                     **{key: copy.deepcopy(base[key]) for key in ("env_allowlist", "sandbox", "gpus", "assets", "caches")
                        if key in base}})
    return core._checks(made)


def cores(cpus=None):
    """The processors a run of a command claim has, where this process runs it: what ``{cpus}`` in
    an argument is replaced by. For a claim that declares ``cpus`` that number, and never more
    than this process may use; else the processors this process may use (its affinity, its quota
    and what a scheduler gave it, check_executor.cpu_quota)."""
    from . import check_executor
    had = check_executor.cpu_quota()
    return min(cpus, had) if cpus else had


def confined(cpus):
    """The processors every run of a claim that declares ``cpus`` is confined to, where this
    process runs it and nothing says which are free: the first ``cpus`` of those this process may
    use, in their order, so that every run of both sides of a batch has the same ones (a batch is
    one process on one machine). Fewer where the process has fewer. None where the system cannot
    say or set them: the runs are then where the scheduler puts them, and their records name no
    processors. A measurement takes its processors with ``processors``, which falls back to these."""
    try:
        return sorted(os.sched_getaffinity(0))[:cpus] or None
    except (AttributeError, OSError):
        return None


# The processors of a measurement. Two measurements that share an allocation (the two jobs of a local pair,
# a trial beside a job, two jobs on one machine) each confined their runs to the first N processors of it:
# the same ones, where each ran at half its speed while the others idled. So a measurement holds the
# processors it runs on: one empty file a processor, in a directory of the account's in the system's temporary
# directory, locked for as long as the measurement runs on it. The kernel gives a lock back when its holder
# ends, however it ends, so none goes stale and nothing is ever removed. A batch of a scheduler has processors
# of its own (other numbers than any other batch's on the node), so it finds them all free.
#
# A measurement that cannot have enough of its own in its time takes the free ones, and holds them as its own,
# and for what is still missing it runs on processors another measurement has (it ran on the first N of the
# process's before, which were the ones the other held, while free ones idled, and the holder was not told).
# It says so on each processor it runs on as another's: a second file beside the lock's (PROCESSOR_SHARED),
# which it locks shared for as long as it runs there and writes a byte into. A measurement that takes a
# processor's lock looks at that file: a locked one says that a measurement still runs there, so the
# processor is not free, and what an earlier one wrote into a file nobody holds is cleared. So the files of
# a holder's processors are empty until another measurement comes to run on them, and it reads from them
# after each run whether one did (``contended``).
PROCESSORS = "nanolize-processors-%d"  # the directory's name, with the account's number
PROCESSOR_SHARED = "%d.shared"  # beside a processor's lock: the mark of the measurements that run on it as another's
PROCESSOR_MARK = 1.0    # seconds a measurement tries at most to lock such a mark (a holder that clears it has it for a moment)
PROCESSOR_WAIT = 120.0  # seconds a measurement waits at most for processors of its own
PROCESSOR_LOOK = 0.25   # seconds between two looks while it waits (and up to as much again, so that two do not look in step)


def _processor_locks():
    """The directory of the processors' locks, made for the account alone where it is not there; None
    where there is none to be had: a system without accounts' numbers or without file locks, and a
    directory of that name that is not the account's own or that others can enter (nothing is made in
    such a one, and no measurement stops because another account put it there)."""
    if not hasattr(os, "getuid"):
        return None
    try:
        import fcntl  # noqa: F401
    except ImportError:
        return None
    directory = Path(tempfile.gettempdir()) / (PROCESSORS % os.getuid())
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
        held = os.lstat(directory)
    except OSError:
        return None
    if held.st_uid != os.getuid() or held.st_mode & 0o077:  # another's, or one that others can enter (a link is such a one)
        return None
    return directory


def _unshared(directory, number, clear=True):
    """Whether no live measurement runs on the processor ``number`` as another's (see PROCESSORS).
    Asked by one that has just taken the processor's lock (``clear``): what earlier ones wrote
    into its mark is cleared then, so that the mark says from now on whether one came while this
    holder had it. And, changing nothing, by one that looks for processors to run on as another's."""
    import fcntl
    try:
        mark = open(directory / (PROCESSOR_SHARED % number), "r+")
    except OSError:
        return True  # none ever ran on it as another's
    try:
        fcntl.flock(mark, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if clear:
            mark.truncate(0)
    except BlockingIOError:
        return False  # one still runs there
    except OSError:
        pass
    finally:
        mark.close()
    return True


def _shares(directory, number):
    """Say on the processor ``number`` that this measurement runs on it as another's (see
    PROCESSORS): its mark, locked shared (several may) and one byte longer. The open file, whose
    closing gives the lock back; None where the mark cannot be written."""
    import fcntl
    try:
        mark = open(directory / (PROCESSOR_SHARED % number), "a")
    except OSError:
        return None
    until = time.monotonic() + PROCESSOR_MARK
    while True:
        try:
            fcntl.flock(mark, fcntl.LOCK_SH | fcntl.LOCK_NB)
            break
        except BlockingIOError:  # a measurement that takes the processor's lock clears the mark: a moment
            if time.monotonic() >= until:
                break
            time.sleep(0.01)
        except OSError:
            break
    try:
        mark.write("1")
        mark.flush()
    except OSError:
        mark.close()
        return None
    return mark


def contended(taken):
    """Whether another live measurement of the account ran on processors of ``taken`` (what
    ``processors`` gave a measurement) while this one had them: it could not have enough of its
    own and took these for what it missed, or this measurement is that one. Read from the marks of
    the processors (see PROCESSORS), which only such a measurement writes; False where the place
    has no locks, and nothing then says whether one did (``shared`` alone says that one may)."""
    directory = _processor_locks() if taken else None
    if directory is None:
        return False
    for number in taken["cpus"]:
        try:
            if os.stat(directory / (PROCESSOR_SHARED % number)).st_size:
                return True
        except OSError:
            continue  # no measurement ever ran on it as another's
    return False


@contextlib.contextmanager
def processors(cpus, until=None):
    """The processors the runs of one measurement of a claim that declares ``cpus`` are confined to,
    held for as long as the block lasts: {"cpus": [processors], "shared": whether another
    measurement may run on them too}. None for a claim that declares none (nothing is read or
    locked for it) and where the system cannot say which processors this process may use.

    They are ``cpus`` processors of this process's own that no other live measurement of the
    account holds or runs on, on this machine (the lowest such numbers), each locked (see
    PROCESSORS). Where fewer are free the measurement waits, holding none meanwhile (two that each
    held half would wait for each other), until ``until`` (monotonic; None: it does not wait).
    Where it still has not enough then, it holds the free ones as its own and takes what is
    missing from the others (first those no measurement runs on as another's yet, the lowest
    numbers of each), on each of which it leaves its mark for the one that holds it (``contended``
    reads it), and ``shared`` says that its processors are not all its own: its runs' records keep
    it. Where no lock can be taken here at all it runs on what
    ``confined`` gives, as every measurement did before, and ``shared`` says so too."""
    if not cpus:
        yield None
        return
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        yield None
        return
    wanted, directory = min(cpus, len(allowed)), _processor_locks()
    held, lent = {}, []  # the locks of its own processors, and its marks on the ones it runs on as another's

    def given_back():
        for stream in [*held.values(), *lent]:
            stream.close()  # which gives its lock back
        held.clear()
        lent.clear()

    def take():
        """Lock free processors until ``wanted`` are held; False where no lock can be taken here."""
        import fcntl
        for number in allowed:
            if len(held) == wanted:
                break
            try:
                stream = open(directory / str(number), "a")
            except OSError:
                return False
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()  # another measurement holds it
                continue
            except OSError:
                stream.close()  # a file system without locks
                return False
            if not _unshared(directory, number):
                stream.close()  # nobody holds it, and a measurement that took it for what it missed still runs there
                continue
            held[number] = stream
        return True
    try:
        lockable = directory is not None
        while lockable:
            lockable = take()
            if not lockable or len(held) == wanted or until is None or time.monotonic() >= until:
                break
            given_back()
            time.sleep(PROCESSOR_LOOK * (1 + random.random()))
        if lockable and len(held) == wanted:
            yield {"cpus": sorted(held), "shared": False}
        elif lockable:
            # Too few are free, and its time to wait is over: the free ones are its own, and what is missing
            # it takes from the others, each of which then says that this measurement runs there too.
            others = sorted((number for number in allowed if number not in held),
                            key=lambda number: (not _unshared(directory, number, clear=False), number))[:wanted - len(held)]
            lent.extend(mark for mark in (_shares(directory, number) for number in others) if mark is not None)
            yield {"cpus": sorted([*held, *others]), "shared": True}
        else:
            given_back()
            yield {"cpus": allowed[:wanted], "shared": True}
    finally:
        given_back()


def stated(argv, env, cpus):
    """``argv`` as a process is started with it: ``{env:NAME}`` replaced by the value of NAME in
    ``env`` (the environment the check is given: the claim's, a step's own over it) and ``{cpus}``
    by ``cpus``. The manifest, the contract and a bundle keep the placeholders: a path of this
    machine is in the environment's value alone, which a bundle withholds. A NAME that ``env``
    has not stays as it is written (a declaration with one is refused, _placeholders)."""
    def value(found):
        if found.group(1) is None:
            return str(cpus)
        return env.get(found.group(1), found.group(0))
    return [_PLACEHOLDER.sub(value, argument) for argument in argv]


# One run, read.

def _document(text):
    """The JSON document a command printed: the whole of ``text`` where it is one, else its last
    line that is a JSON object or array (a script that logs before it prints its result). None
    where there is none."""
    for candidate in (text.strip(), *reversed([line.strip() for line in text.splitlines()])):
        if candidate[:1] in ("{", "["):
            try:
                return json.loads(candidate)
            except (ValueError, RecursionError):
                continue
    return None


def _figure(value):
    """``value`` as a number of a measurement: a finite float, or None for anything else."""
    if isinstance(value, bool):
        return None
    try:
        found = float(value) if isinstance(value, (int, float, str)) else None
    except (ValueError, OverflowError):
        return None
    return found if found is not None and found == found and abs(found) != float("inf") else None


def _last_match(pattern, text):
    """What the group of ``pattern`` holds at its last match in ``text``, searched one line at a
    time from the last line back: (the group's text or None, whether every line was searched).

    The text is what the code under test printed, after its process has ended and no time limit of
    a run applies any more. A pattern as plain as ``([0-9.]+) tokens/s`` takes time that grows with
    the square of a line of digits or dots without a line break (two minutes for 80,000
    characters), so a line is searched in its last MAX_LINE characters, where a result stands, and
    the search ends after SEARCH_SECONDS without a match: the number is then not found, which every
    reader says, and the measurement returns."""
    until = time.monotonic() + SEARCH_SECONDS
    for line in reversed(_LINE_ENDS.split(text)):
        if time.monotonic() > until:
            return None, False
        last = None
        for last in pattern.finditer(line[-MAX_LINE:]):
            pass
        if last is not None:
            return last.group(1), True
    return None, True


def extract(spec, stdout, stderr=""):
    """The number ``spec`` names ({"regex"} or {"json"}, see the module) in what a run printed, or
    None where the output does not hold it or holds something there that is no number."""
    if "regex" in spec:
        pattern = re.compile(spec["regex"])
        for text in (stdout, stderr):
            found, searched = _last_match(pattern, text)
            if found is not None or not searched:  # a search that ran out of its time found nothing: no other stream is asked
                return _figure(found)
        return None
    found = _document(stdout)
    for step in _STEPS.findall(spec["json"]):
        if step.startswith("["):
            index = int(step[1:-1])
            if not isinstance(found, list) or index >= len(found):
                return None
            found = found[index]
        else:
            if not isinstance(found, dict) or step not in found:
                return None
            found = found[step]
    return _figure(found) if isinstance(found, (int, float)) else None


def _run(tree, command, made, limit=None, side=None, taken=None):
    """One run of ``command`` in ``tree`` as the check ``made``, for at most ``limit`` seconds
    (None: the check's own limit): {"status" (the check's: passed, failed, timed_out,
    execution_failed), "exit_code", "seconds", "numbers": {name: figure or None}, "missing": the
    names its output does not hold, "output_truncated"}, the memory figure among the numbers by its
    name (MEMORY). A run that did not pass, and one whose output lacks a number, also keeps the tail
    of its two streams (``output_tail``): what the owner reads to correct the declaration.
    ``taken``: the processors the measurement this run belongs to holds (``processors``), for a
    claim that declares ``cpus``. The run's record says how many it was confined to (``cpus``),
    how many the claim asked for where those are more than there are (``cpus_asked``),
    whether another measurement may have run on them too (``cpus_shared``), and whether one did
    by the time the run was over (``cpus_contended``: ``contended``, looked at after the run, so
    that a measurement whose processors another one came to run on says so from that run on).
    ``side``: the cache side the run writes (check_sandbox.SIDE), where the check declares caches.
    Whose tree it is stands on ``made`` (check_executor.TREE, from a comparison's runs), for the
    record of a run that is started a second time (check_executor.twice_if_stopped).

    A run that printed more than MAX_OUTPUT_BYTES (``output_truncated``) is read for no number: the
    process's output is kept from its beginning, so what the patterns would find is an earlier
    line (a progress figure in the place of the result, on which a criterion was frozen), and a
    chatty error stream alone cuts the result off. Every number of such a run is missing."""
    from . import check_sandbox
    made = {**made, **({"timeout": max(1.0, min(made["timeout"], limit))} if limit is not None else {}),
            **({check_sandbox.SIDE: side} if side and made.get("caches") else {})}
    if any(_PLACEHOLDER.search(argument) for argument in made["argv"]):  # {env:NAME}, {cpus}: as the process is started
        made["argv"] = stated(made["argv"], made.get("env") or {}, cores(command.get("cpus")))
    # A claim that declares processors: this run's process is started on those, and stays there (verification._run_process).
    held = (taken["cpus"] if taken else confined(command["cpus"])) if command.get("cpus") else None
    if held:
        made["_cpus"] = held
    made = core.limited(made, **(command.get("limits") or {}))  # a run is a step under limits (see the module)
    if any("measured" in spec for spec in specs(command)):
        made["_usage"] = True  # a number of the claim is one the verifier measures of the run's process itself
    from . import check_executor
    # A declared command's run that ended as a stopping signal ends one, in a job of a local pair, is started
    # once more before any number is read from it (check_executor.twice_if_stopped).
    result = check_executor.twice_if_stopped(
        made, lambda again: core._run_process(Path(tree), again, output_limit=MAX_OUTPUT_BYTES, stop_on_overflow=False),
        gate="performance")
    passed = result["status"] == "passed"
    met = bool(held and taken and contended(taken))  # another measurement ran on its processors too: looked at now
    stdout, stderr = result.get("stdout", ""), result.get("stderr", "")
    whole = passed and not result.get("output_truncated")
    used = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    # A number is read from what the run printed, or it is what the verifier measured of the run (which no
    # output decides: it is there for every run that passed).
    numbers = {spec["name"]: (_figure(used.get(spec["measured"])) if passed else None) if "measured" in spec else
               extract(spec, stdout, stderr) if whole else None for spec in specs(command)}
    missing = [name for name, figure in numbers.items() if figure is None]
    return {"status": result["status"], "exit_code": result.get("exit_code"),
            "seconds": result.get("duration_seconds"), "numbers": numbers, "missing": missing,
            "output_truncated": bool(result.get("output_truncated")),
            **({"cpus": len(held)} if held else {}),  # how many processors it was confined to
            **({"cpus_asked": command["cpus"]} if held and len(held) < command["cpus"] else {}),  # and of how many it asked for
            **({"cpus_shared": True} if held and taken and (taken["shared"] or met) else {}),  # not its own: others may run there
            **({"cpus_contended": True} if met else {}),  # and another measurement did
            **_ended(result),  # of a run that was ended for a limit: which; and what a run that did not pass left
            **({"output_tail": {"stdout": stdout[-TAIL:], "stderr": stderr[-TAIL:]}} if not passed or missing else {}),
            **({"error": str(result["error"])[:500]} if result.get("error") else {})}


def places(text, tree, benchmark=()):
    """Where ``text``, the output of a build step that ran in ``tree``, places the compiler's
    errors in files of that tree (``diagnosis``'s places)."""
    return diagnosis(text, tree, benchmark)["places"]


def diagnosis(text, tree, benchmark=()):
    """What is read of ``text``, the output of a build step that did not pass in ``tree``:
    {"places": at most MAX_PLACES of {"file", "line", "word"}, in the order the output names them,
    each once; "undefined_references": how many lines say that a name is not defined (a linker's
    failure names no line: _UNDEFINED), where any does; "places_cut": True where the reading was
    ended before the output was}.

    The output is what a candidate's build files and sources make a compiler print, and it is
    read after the step has ended, where no time limit of a step holds: so at most
    MAX_ERROR_LINES error lines are read and for PLACES_SECONDS at most, what was found of a name
    is remembered, and the record says where the reading was ended (as the search for a number
    is bounded, _last_match).

    The lines are a compiler's lines for an error, read as the output of a preparation recipe
    that failed on a candidate is read (job_tools.freeze._DIAGNOSTIC: ``file:line: error`` and
    ``file(line): error``, also ``fatal error``): ``word`` is the compiler's own word, and nothing
    after it is read, so a record holds no message. The file is an ordinary file of the tree, by
    its path from the tree's top, and the line is one of its lines: a path the output gives from
    the top or as an absolute path of the tree, else (a compiler that ran in a build directory
    names ``../src/a.c``) the one file of the tree whose path ends with that name. A place in a
    file of ``benchmark`` (the claim's scripts and the verifier's own files: nobody's code that an
    author wrote) says so (``benchmark``); every other place has the digest of its file
    (``sha256``), by which a reader tells whether the file is one an author wrote (``author_places``)."""
    from .job_tools.freeze import _DIAGNOSTIC
    undefined = min(10 ** 6, sum(1 for _ in _UNDEFINED.finditer(text)))
    said = {"places": [], **({"undefined_references": undefined} if undefined else {})}
    try:
        top = Path(tree).resolve(strict=True)
    except OSError:
        return said
    found, facts, listed, known = said["places"], {}, [], {}
    until = time.monotonic() + PLACES_SECONDS

    def inside(path):
        try:
            real = Path(os.path.realpath(path))
            return real.relative_to(top).as_posix() if real.is_file() and not Path(path).is_symlink() else None
        except (OSError, ValueError):
            return None

    def named(raw):
        path = Path(raw)
        if path.is_absolute():
            return inside(path)
        parts = [part for part in Path(os.path.normpath(raw)).parts if part not in ("..", ".")]
        if not parts:
            return None
        direct = inside(top.joinpath(*parts)) if not os.path.normpath(raw).startswith("..") else None
        if direct is not None:
            return direct
        if not listed:  # the files of the tree, once: what a name from a build directory is looked up in
            for directory, folders, names in os.walk(top):
                folders[:] = [folder for folder in folders if folder != ".git"]
                listed.extend(Path(directory, name).relative_to(top).as_posix() for name in names)
                if len(listed) > 200000:
                    break
            listed.append("")
        tail = "/" + "/".join(parts)
        ending = [name for name in listed if ("/" + name).endswith(tail)]
        return inside(top / ending[0]) if len(ending) == 1 else None

    for number, match in enumerate(_DIAGNOSTIC.finditer(text)):
        if number >= MAX_ERROR_LINES or time.monotonic() > until:
            said["places_cut"] = True
            break
        raw = match.group(1)
        if raw not in known:
            known[raw] = named(raw)  # asked once for a name, however many lines name it
        name, line = known[raw], int(match.group(2) or match.group(3))
        if name is None:
            continue
        if name not in facts:
            try:
                data = (top / name).read_bytes() if (top / name).stat().st_size <= 8 * 1024 * 1024 else None
            except OSError:
                data = None
            facts[name] = None if data is None else (data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0),
                                                     hashlib.sha256(data).hexdigest())
        if facts[name] is None or not 1 <= line <= facts[name][0]:
            continue
        place = {"file": name, "line": line, "word": match.group(4),
                 **({"benchmark": True} if name in benchmark else {"sha256": facts[name][1]})}
        if place not in found:
            found.append(place)
        if len(found) >= MAX_PLACES:
            break
    return said


def error_lines(text):
    """The lines of ``text``, the output of a build step that did not pass, that say what went
    wrong, for the owner: the first line that holds a message of a compiler, a linker or a build
    tool (_ERROR_MESSAGE; where no line holds one, the first that holds the word error) with the
    ERROR_CONTEXT lines behind it (what a compiler shows of the place), and such lines after that,
    at most MAX_ERROR_KEPT lines of MAX_ERROR_LINE characters. The end of the output alone misses
    them where a build goes on beside the step that failed: a parallel build prints the other
    steps' lines behind the error, thousands of characters of them. [] where no line holds it,
    and for an output of more than MAX_ERROR_LINES such lines only what the first of them say."""
    lines = text.splitlines()
    # The lines that hold a message (_ERROR_MESSAGE) where there is one, else the ones that hold the word: in
    # a project whose sources are named after errors (src/error-1.cpp) every progress line of the build holds
    # the word, and the twenty lines kept were progress lines, the compiler's message not among them.
    said, named = [], []
    for index, line in enumerate(lines):
        if len(said) >= MAX_ERROR_KEPT:
            break
        if _ERROR_MESSAGE.search(line):
            said.append(index)
        elif len(named) < MAX_ERROR_KEPT and _ERROR_LINE.search(line):
            named.append(index)
    marked = said or named
    if not marked:
        return []
    first = marked[0]
    kept = lines[first:first + 1 + ERROR_CONTEXT]
    kept += [lines[index] for index in marked[1:] if index > first + ERROR_CONTEXT]
    return [line[:MAX_ERROR_LINE] for line in kept[:MAX_ERROR_KEPT]]


def author_places(build, own):
    """What an author may be told of a candidate's build that did not pass (``build``: what a
    comparison's benchmark keeps of it, ``_judged``): {"step", "places": at most MAX_PLACES of
    {"where": "file:line", "type": the compiler's word}, "benchmark_places": how many more places
    the compiler named in the benchmark's own files}.

    ``own``: the files the candidate's author wrote, each with the digest of its bytes
    (job_tools.freeze._own_files). A place is told only where its file is one of them with the
    bytes the candidate was built from, which is the rule a failed preparation recipe's places are
    told by (job_tools.freeze._places): what the build printed can choose among the author's own
    file names and their line numbers, and nothing else. The places in the benchmark's own files
    (the original's scripts, the verifier's files) are counted and not named: an author is not
    lent those files, and the count says that the benchmark program no longer compiles against
    the candidate, which is what a candidate that dropped an interface the benchmark uses shows.
    ``undefined_references``, where the build's record has it: how many lines of the linker said
    that a name is not defined, and never the name. A linker names no line of a file, and the
    plan's typical failure (a candidate that dropped what only the benchmark calls) is one."""
    listed = [place for place in (build or {}).get("places") or [] if isinstance(place, dict)]
    told = []
    for place in listed:
        name, line, word = place.get("file"), place.get("line"), place.get("word")
        if isinstance(name, str) and type(line) is int and word in ("error", "fatal error") \
                and isinstance(place.get("sha256"), str) and (own or {}).get(name) == place["sha256"]:
            item = {"where": name + ":" + str(line), "type": word}
            if item not in told:
                told.append(item)
    step, undefined = (build or {}).get("step"), (build or {}).get("undefined_references")
    return {**({"step": step} if type(step) is int and 1 <= step <= 1000 else {}), "places": told[:MAX_PLACES],
            "benchmark_places": sum(1 for place in listed if place.get("benchmark") is True),
            **({"undefined_references": undefined} if type(undefined) is int and undefined > 0 else {})}


def author_removed(entry, own):
    """What an author may be told of the files that were taken out of its candidate's tree before
    the build of a command claim (``entry``: a criterion of a comparison that did not pass, with
    ``removed_files`` and ``removed_count``, _taken_out): {"files": at most MAX_REMOVED_TOLD of
    {"file": its path, "reason": one of REMOVED_REASONS}, "more": how many more went}.

    ``own``: the files the candidate's author wrote (job_tools.freeze._own_files). A file is named
    only where it is one of them, by its path: what a record says can choose among the author's
    own file names and the two reasons, and nothing else (the rule of ``author_places``). A file
    that is none of them, and what the bounds leave out, is counted (``more``)."""
    told = []
    for item in entry.get("removed_files") if isinstance(entry.get("removed_files"), list) else ():
        name, reason = (item.get("path"), item.get("reason")) if isinstance(item, dict) else (None, None)
        named = {"file": name, "reason": reason}
        if isinstance(name, str) and name in (own or {}) and reason in REMOVED_REASONS and named not in told:
            told.append(named)
    told, count = told[:MAX_REMOVED_TOLD], entry.get("removed_count")
    return {"files": told, "more": max(0, count - len(told)) if type(count) is int else 0}


def _built(tree, item, name, side, deadline, done):
    """The build of the claim ``item`` (``asked``'s) in ``tree``, the tree of the side ``name``:
    its steps in order until one does not pass, by ``deadline`` (monotonic). {"status": "built",
    "seconds": what the steps took together, "steps": [{"status", "exit_code", "seconds"}]}, or
    with the status ``failed`` (a step's own exit), ``timed_out`` (a step ran to its time limit)
    or ``not_started`` (a step's program could not be started) also ``step`` (which one, from 1),
    its ``exit_code``, the tail of its output (``output_tail``), the lines of it that hold an
    error (``error_lines``) and where the compiler placed its errors (``places``, where it named
    any); ``over_limit`` (a step was ended for a limit, see the module) with which one
    (``limit``). {"reason": "budget_exhausted"} where the batch's time
    ended before or in a step: the build's own limit was not what stopped it.

    A step is one of the verifier's checks (``steps``), started with its placeholders replaced
    (``stated``; a preparation recipe's ``{worktree}`` is the tree) and with its own time limit:
    no run's ``timeout`` counts for it. ``done`` keeps what a tree's build showed, by the side
    and the steps: two claims of a batch with the same steps are built once in a tree, and a
    build that did not pass is not started again for the second."""
    from . import check_executor, check_sandbox
    key = (name, *_build_key(item))  # the same commands in the same tree are one build
    if key in done:
        return done[key]
    record = {"status": "built", "seconds": 0.0, "steps": []}
    for index, step in enumerate(item["build"], 1):
        left = deadline - time.monotonic()
        if left <= 0:
            return {"reason": "budget_exhausted"}
        if item.get("recipes"):
            words = {"argv": [argument.replace("{worktree}", str(tree)) for argument in step["argv"]],
                     **({"env": {key: value.replace("{worktree}", str(tree)) for key, value in step["env"].items()}}
                        if step.get("env") else {})}
        else:
            # ``{cpus}`` in a step is the processors the step has: a step is not confined, whatever the claim's
            # ``cpus`` say of its runs, so ``-j {cpus}`` builds with all the batch has.
            words = {"argv": stated(step["argv"], step.get("env") or {}, cores())}
        made = {**step, **words, "timeout": max(1.0, min(step["timeout"], left)),
                check_executor.TREE: "candidate" if name == "candidate" else "original",
                **({check_sandbox.SIDE: side} if side and step.get("caches") else {})}
        made["_tail_bytes"] = BUILD_TAIL_BYTES  # of a step that prints more than is read: its end is kept too
        made = core.limited(made, **(item.get("limits") or {}))  # a build step is a step under limits (see the module)
        result = check_executor.twice_if_stopped(
            made, lambda again: core._run_process(Path(tree), again, output_limit=MAX_BUILD_OUTPUT_BYTES,
                                                  stop_on_overflow=False), gate="performance")
        took = result.get("duration_seconds")
        took = round(took, 3) if isinstance(took, (int, float)) else 0.0
        record["seconds"] = round(record["seconds"] + took, 3)
        record["steps"].append({"status": result["status"], "exit_code": result.get("exit_code"), "seconds": took})
        if result["status"] == "passed":
            continue
        if result["status"] == "timed_out" and deadline - time.monotonic() <= 0:
            return {"reason": "budget_exhausted"}  # the batch's time ended in it: the step's own limit did not
        stdout, stderr = result.get("stdout", ""), result.get("stderr", "")
        # Of a step that printed more than is read: the start that was kept, and the end, where a build that
        # goes on after an error, and every build that stops at one, says what went wrong.
        ends = {name: result.get(name + "_tail") or "" for name in ("stdout", "stderr")}
        read = diagnosis("\n".join((stderr, ends["stderr"], stdout, ends["stdout"])), tree,
                         {entry["path"] for entry in (*item["scripts"], *item.get("files", ()))})
        said = error_lines("\n".join((stderr, ends["stderr"], stdout, ends["stdout"])))
        record.update({"status": {"timed_out": "timed_out", "execution_failed": "not_started",
                                  core.OVER_LIMIT: "over_limit"}.get(result["status"], "failed"),
                       "step": index, "exit_code": result.get("exit_code"),
                       **_ended(result),
                       "output_tail": {"stdout": (ends["stdout"] or stdout)[-TAIL:], "stderr": (ends["stderr"] or stderr)[-TAIL:]},
                       # And the lines that say what went wrong, wherever they stand: the end alone misses them.
                       **({"error_lines": said} if said else {}),
                       **({"output_truncated": True} if result.get("output_truncated") else {}),
                       **({"error": str(result["error"])[:500]} if result.get("error") else {}),
                       **{key: read[key] for key in ("places", "undefined_references", "places_cut") if read.get(key)}})
        break
    done[key] = record
    return record


def _build_key(item):
    """What makes two builds of a batch the same build: the steps without their names, which say
    whose they are, and whether they are the job's recipes. (whether recipes, the digest)"""
    same = [{key: value for key, value in step.items() if key != "name"} for step in item["build"]]
    return bool(item.get("recipes")), hashlib.sha256(json.dumps(same, sort_keys=True).encode("utf-8")).hexdigest()


def _listed(tree):
    """Every file and link of ``tree`` outside Git's store, by its path: what a build is held
    against (_products)."""
    found, top = set(), str(tree)
    for directory, folders, names in os.walk(top):
        if directory == top and ".git" in folders:
            folders.remove(".git")
        for name in (*names, *(folder for folder in folders if os.path.islink(os.path.join(directory, folder)))):
            found.add(os.path.relpath(os.path.join(directory, name), top).replace(os.sep, "/"))
    return found


def _products(tree, before):
    """The paths a build created in ``tree`` (``before``: _listed, taken before it): the ones the
    tree did not hold. A file the tree held and the build wrote again (a header it stamps, a lock
    file a package tool brings up to date, a generated file that is committed) is the project's
    file, which a candidate has as its author left it, and no product of the build."""
    return sorted(_listed(tree) - set(before))


# Why a file was taken out of a candidate's tree before its build, as the build's record and its author's finding
# say it of a file: it lay at a path the original's build creates (_without), or it is a compiled product by
# its first bytes that the original does not hold with the same bytes at that path (_swept).
REMOVED_REASONS = ("at_a_path_the_build_creates", "compiled_file")
MAX_REMOVED_LISTED = 20  # the files a build's record names of those that were taken out of its tree
MAX_REMOVED_TOLD = 10    # of them, the ones a finding names to the candidate's author
MAX_REMOVED_PATH = 300   # characters of a path that is named (a longer one is counted and not named)


def _without(tree, products, named=None):
    """Take out of ``tree`` what it holds at the paths ``products`` (files and links; a directory
    there is left: no build writes a file through it). {kind: how many}: ``link`` for a link,
    ``other`` for a file (a compiled one went before, _swept: what is left at such a path is a
    file the build writes as text, a generated header or a list). ``named``: a list that the paths
    of what went are added to, MAX_REMOVED_LISTED at most."""
    removed = {}
    for name in products:
        target = Path(tree) / name
        kind = "link" if target.is_symlink() else "other"
        try:
            target.unlink()
        except OSError:
            continue  # nothing there, or a directory
        removed[kind] = removed.get(kind, 0) + 1
        if named is not None and len(named) < MAX_REMOVED_LISTED and len(name) <= MAX_REMOVED_PATH:
            named.append(name)
    return removed


# What a file's first bytes say it is, where it is a compiled product. The numbers by which a Mach-O file
# begins (32 and 64 bit, either byte order, and the two forms of one that holds several architectures), and
# the machines of a COFF object, which begins with its machine and has no other mark.
_MACH_O = (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
           b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca", b"\xbe\xba\xfe\xca")
_COFF_MACHINES = (0x8664, 0x014c, 0xaa64, 0x01c4)
COMPILED_KINDS = ("elf", "archive", "macho", "pe", "coff", "wasm", "class", "jar", "pyc", "gch", "pch", "bitcode")


def compiled_kind(head, name="", at=None):
    """The kind of compiled product a file is by its first bytes ``head`` (COMPILED_HEAD of them),
    one of COMPILED_KINDS, or None for a file that is none: an ELF file (an object, a program, a
    shared object), an ``ar`` archive (a thin one too), a Mach-O file, a PE file (``MZ`` and, where
    its first bytes say, the PE header: ``at(offset, size)`` reads the file there), a COFF object,
    a WebAssembly module, a Java class file, a jar (a zip file whose first entry is the manifest's
    directory or a class), a Python byte-code file, a precompiled header of GCC or of Clang, and
    LLVM bitcode. The bytes decide. ``name`` (the file's own name) counts only for the two kinds
    whose first bytes alone say too little, and only together with them: ``.pyc`` and ``.pyo``
    with the line end that closes a byte-code file's magic number, ``.obj`` with a machine's
    number. No file is a compiled product by its name alone, and none is spared for its name."""
    if head[:4] == b"\x7fELF":
        return "elf"
    if head[:8] in (b"!<arch>\n", b"!<thin>\n"):
        return "archive"
    if head[:4] in _MACH_O:
        return "macho"
    if head[:4] == b"\xca\xfe\xba\xbe" and len(head) >= 8:
        # One number begins both: then follows how many architectures a Mach-O file holds (a few), or a
        # class file's version (45 and more).
        return "macho" if int.from_bytes(head[4:8], "big") < 40 else "class"
    if head[:4] == b"\0asm":
        return "wasm"
    if head[:4] == b"gpch" and head[4:5] in (b"C", b"P", b"O", b"o", b"+") and head[5:8].isdigit():
        return "gch"
    if head[:4] == b"CPCH":
        return "pch"
    if head[:4] in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b"):
        return "bitcode"
    if head[:2] == b"MZ" and len(head) >= 64:
        where = int.from_bytes(head[60:64], "little")
        mark = head[where:where + 4] if where + 4 <= len(head) else at(where, 4) if at is not None else b""
        if mark == b"PE\0\0":
            return "pe"
    if head[:4] == b"PK\x03\x04" and len(head) >= 30:
        first = head[30:30 + int.from_bytes(head[26:28], "little")]
        if first.startswith(b"META-INF/") or first.endswith(b".class"):
            return "jar"
    lower = name.lower()
    if lower.endswith((".pyc", ".pyo")) and head[2:4] == b"\r\n":
        return "pyc"
    if lower.endswith(".obj") and len(head) >= 20 and int.from_bytes(head[:2], "little") in _COFF_MACHINES:
        return "coff"
    return None


def _kind_of(path, name):
    """The kind of compiled product the file at ``path`` is, or None for a file that is none, for
    a link, a directory and a file that cannot be read. COMPILED_HEAD bytes are read, and four
    more where a PE header stands behind them; no link is followed."""
    try:
        opened = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        return compiled_kind(os.read(opened, COMPILED_HEAD), name, lambda offset, size: os.pread(opened, size, offset))
    except OSError:
        return None
    finally:
        os.close(opened)


def _digest(path):
    """The sha256 of the regular file at ``path`` (no link is followed), or None where it cannot be read."""
    digest = hashlib.sha256()
    try:
        opened = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        with os.fdopen(opened, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _compiled(tree, deadline):
    """The compiled products among the files of ``tree`` outside Git's store (compiled_kind):
    [(its path in the tree, where it lies, its kind)]. Every file's first bytes are
    read, no link is followed and no directory that is one is entered, so nothing outside the tree
    is read. What bounds it is the batch's own time: TimeoutError once ``deadline`` (monotonic) has
    passed. (An export writes every file of a tree; reading the start of each takes less.)"""
    found, top = [], str(tree)
    for directory, folders, names in os.walk(top):
        if directory == top and ".git" in folders:
            folders.remove(".git")
        if time.monotonic() >= deadline:
            raise TimeoutError("the batch's time ended while a tree was read for its compiled files")
        for name in names:
            path = os.path.join(directory, name)
            kind = _kind_of(path, name)
            if kind is not None:
                found.append((os.path.relpath(path, top).replace(os.sep, "/"), path, kind))
    return found


def _held(tree, deadline):
    """{path: sha256} of the compiled products ``tree`` holds: of the original's tree as it was
    exported, before anything was built in it, what a candidate may hold too (_swept)."""
    return {name: _digest(path) for name, path, _ in _compiled(tree, deadline)}


def _swept(tree, held, deadline, named=None):
    """Take out of ``tree`` (a candidate's, before its first build) every file that is a compiled
    product by its first bytes, but one the original's tree held with the same bytes at the same
    path (``held``: _held). {kind: how many}; ``named``: a list that the paths of what went are
    added to, the first MAX_REMOVED_LISTED by path. A rewritten edition needs to bring no compiled file
    the original does not have: its build makes them from its source. Without this an object
    under a name the original's build does not write, beside a slower source that a build by
    time stamps then never compiles, or a precompiled header beside a slower header, which a
    compiler takes in the header's place without asking whether the two agree, was built into
    the candidate's program."""
    removed = {}
    for name, path, kind in sorted(_compiled(tree, deadline)):  # by path, so that the same tree names the same files
        if held.get(name) is not None and held[name] == _digest(path):
            continue
        try:
            os.unlink(path)
        except OSError:
            continue
        removed[kind] = removed.get(kind, 0) + 1
        if named is not None and len(named) < MAX_REMOVED_LISTED and len(name) <= MAX_REMOVED_PATH:
            named.append(name)
    return removed


def _absent(tree, paths):
    """Take the files at ``paths`` out of ``tree`` (an export, before its commit): the designed
    performance files of a contract, which a comparison's command claims are measured without
    (measure_here). A path that names the tree itself or leaves it, and one that lies behind a
    link, is refused before anything is removed (ValueError): what is removed is a file of the
    tree at that very path. A path the tree does not hold is passed over, and a directory there
    is left."""
    for name in paths:
        parts = Path(name).parts if isinstance(name, str) else ()
        if not parts or Path(name).is_absolute() or ".." in parts:
            raise ValueError("no path of a file inside the tree: " + repr(name))
        if any((Path(tree).joinpath(*parts[:depth])).is_symlink() for depth in range(1, len(parts))):
            raise ValueError("a designed file's place lies behind a link in the tree: " + repr(name))
    for name in paths:
        target = Path(tree) / name
        if target.is_symlink() or target.is_file():
            target.unlink()


def _left_nothing(item, products):
    """Whether the original's build of the claim ``item`` (``asked``'s) left nothing the claim
    runs in its tree (``products``: the paths it created there): it created none, or the program
    the claim starts, where that is a path of the tree, is not among them (and is no script and
    no file of the claim's, which the verifier writes). Such a build writes elsewhere (a directory
    the claim's environment names), where every side builds into one place and no tree is a
    side's own; the row says so (``build_left_nothing``) for whoever declared the claim."""
    if not products:
        return True
    program = stated(item["check"]["argv"][:1], item["check"].get("env") or {}, cores(item.get("cpus")))[0]
    if os.path.isabs(program) or "/" not in program.replace(os.sep, "/"):
        return False  # a program of the machine, or one found on PATH: no path of the tree
    name = os.path.normpath(program).replace(os.sep, "/")
    if name.startswith("../") or name in {entry["path"] for entry in (*item["scripts"], *item.get("files", ()))}:
        return False
    return name not in set(products)


def _write(tree, files):
    """Write ``files`` ({path: bytes}) into ``tree``, whatever it holds at those paths. A path
    that names the tree itself, or leaves it, is refused before anything is written: what stands
    at a path is removed for the file, and the tree is never what is removed."""
    for name in files:
        parts = Path(name).parts
        if not parts or Path(name).is_absolute() or ".." in parts:
            raise ValueError("no path of a file inside the tree: " + repr(name))
    for name, data in files.items():
        target = Path(tree) / name
        if target.is_dir() and not target.is_symlink():  # whatever a candidate's tree holds at the path
            shutil.rmtree(target)
        elif target.is_symlink() or target.exists():
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def run_once(tree, command, manifest=None, commit=None, seconds=600):
    """Run ``command`` (a claim of a normalized manifest, ``declared``) once on the original, here:
    {"status", "exit_code", "seconds": how long the run took, "numbers": {name: figure, or None
    where the output does not hold it}, "memory": the memory figure (None where the claim names
    none or the output does not hold it), "missing": the names not found, "output_truncated"} and,
    for a run that did not pass or lacks a number, ``output_tail``.

    This is what a trial before a job is submitted calls: it shows whether the declaration finds
    its numbers in the project's output, how long one run takes (a run of many minutes is run
    ``repeats`` times on each side of every comparison, so a smaller configuration may be the
    better claim) and how much memory it reports. It runs as a check of ``manifest`` runs (the
    sandbox, its asset directories, a cache directory of its own that goes with the run).

    ``tree`` is a checkout of the original. With ``commit`` the command runs in an export of that
    commit, made within ``seconds`` and removed afterwards, with the checkout's built native
    binaries, as a measurement runs it: nothing is written into the checkout. A commit that cannot
    be exported gives {"status": "not_exported", "reason"} and no run. Without ``commit`` the
    command runs in ``tree`` itself, and what it writes there stays: for a caller that made the
    tree for it."""
    def read(found):
        numbers = dict(found["numbers"])
        return {**found, "memory": numbers.pop(MEMORY, None), "numbers": numbers}

    made = check(command, manifest)
    carried = {entry["path"]: entry["content"].encode("utf-8") for entry in command.get("files") or ()}

    def ran(where):
        """The command's run in ``where``, after its build where the claim has one (``build``: _built's record;
        a build that did not pass leaves no run, and the status says ``not_built``)."""
        if not command.get("build"):
            with processors(command.get("cpus"), time.monotonic() + PROCESSOR_WAIT) as taken:
                return read(_run(where, command, made, **({"taken": taken} if taken else {})))
        if command["build"] == PREPARE:
            return {"status": "not_built", "reason": "build_not_configured"}  # the recipes are a job's: its freeze has them
        item = {"build": steps(command, manifest), "scripts": [{"path": name} for name in command["scripts"]],
                "files": command.get("files") or [], **{key: command[key] for key in ("cpus", "limits") if command.get(key)}}
        built = _built(where, item, "original", None, time.monotonic() + sum(step["timeout"] for step in item["build"]), {})
        if built.get("status") != "built":
            return {"status": "not_built", "build": built}
        with processors(command.get("cpus"), time.monotonic() + PROCESSOR_WAIT) as taken:
            return {**read(_run(where, command, made, **({"taken": taken} if taken else {}))), "build": built}

    if commit is None:
        _write(tree, carried)
        return ran(tree)
    from . import confinement, leaf_test_validity as validity
    with tempfile.TemporaryDirectory(prefix="nanolize-performance-", dir=confinement.scratch()) as directory:
        export = Path(directory) / "original"
        try:
            reason = validity.export(Path(tree), commit, None, export, time.monotonic() + seconds,
                                     **({"rewrite": lambda made, modules: _write(made, carried)} if carried else {}),
                                     # A claim that is built is built in a tree that is lent nothing (measure_here).
                                     **({"lend": False} if command.get("build") else {}))
        except subprocess.TimeoutExpired:
            reason = "budget_exhausted"
        except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError):
            reason = "export_unavailable"
        return {"status": "not_exported", "reason": reason} if reason else ran(export)


# The trial before a job is submitted.

TRIED = ("passed", "failed", "not_tried")  # how a side of a claim ended in a trial


def tried(rows, found, reduced=False, why=None, error=None):
    """What a trial before a job is submitted says of the command claims ``rows`` (``pending``'s)
    from one batch that ran each of them once (``found``: measure_here's findings by path, of a
    batch asked with one repeat and each side for itself, ``apart``, see _runs; ``why``: the reason
    the batch gave for measuring nothing, or the
    trial's own for sending none): {"claims": [...], "passed", "failed", "not_tried"} and, where
    every claim was timed, ``comparison_seconds``, what one comparison of a candidate will take
    for all of them together.

    The batch is the one a job's freeze and comparisons send, with one run in the place of
    ``repeats``: each side is exported, the original's scripts and the claim's files are written,
    the claim is built where it has a build, and the command runs once. The sides are the
    original and, with ``reduced``, the reduced tree of the plan's selection in the place of a
    candidate (check_trial: the original without what the selection removes, which holds what
    every candidate holds of the files a build reads). So a declaration that finds no number, a
    build that does not pass, and a benchmark target that can be configured on the original and
    in no candidate are found before the Submit, not at the freeze or in the first comparison.

    A claim is {"id", "repeats", "original": side} with ``reduced`` where that tree was tried. A
    side is {"outcome" (TRIED), "reason" where it did not pass (``build_failed``,
    ``command_failed``, ``timed_out``, ``not_started``, ``over_limit``, ``number_not_found``,
    ``output_truncated``; for one that was not tried the batch's reason or
    ``build_not_configured``; of a tree that could not be exported, ``export_unavailable``, also
    ``error``: the words of what kept it, the batch's ``export_error``), "build" (what its
    build showed: status, seconds, and the step, exit code and compiler's places of one that did
    not pass), "run" ({"status", "exit_code", "seconds"}), "numbers" ({name: figure, None for one
    the output does not hold}), "missing", and the tail of the output of what did not pass or
    lacks a number (``output_tail``)}. A claim whose original's build passed and created nothing
    the claim runs in its tree says ``build_left_nothing`` (_left_nothing): its build writes
    elsewhere, where the sides of a comparison are not apart. A claim whose original passed also says what the job will
    spend on it: ``freeze_seconds`` (the original's build and ``repeats`` runs) and
    ``comparison_seconds`` (the builds and ``repeats`` runs of each arm: for a claim with a build
    the original's twice and the candidate's, else each side's once; the reduced tree's times
    stand for a candidate's where it was tried, else the original's)."""
    def side(row, item, name):
        if row.get("build") == PREPARE:
            return {"outcome": "not_tried", "reason": "build_not_configured"}
        if item is None or item.get("reason") is not None:
            reason = (item or {}).get("reason") or why or "not_measured"
            # A tree that could not be exported: with the words of what kept it (``error``: the batch's).
            return {"outcome": "not_tried", "reason": reason, **_export_error({"reason": reason, "error": error})}
        built, runs = (item.get("builds") or {}).get(name), item["runs"].get(name) or []
        said = {"build": _shown(built)} if built is not None else {}
        if built is not None and built["status"] != "built":
            return {"outcome": "failed", "reason": "build_failed", **said, **_tail([built])}
        if not runs:
            return {"outcome": "not_tried", "reason": "not_measured", **said}
        run = runs[0]
        reason = (None if run["status"] == "passed" and not run["missing"] else _unread(runs) if run["status"] == "passed" else
                  {"timed_out": "timed_out", "execution_failed": "not_started",
                   core.OVER_LIMIT: "over_limit"}.get(run["status"], "command_failed"))
        return {"outcome": "failed" if reason else "passed", **({"reason": reason} if reason else {}), **said,
                **_ended(run),
                "run": {"status": run["status"], "exit_code": run.get("exit_code"), "seconds": run.get("seconds")},
                "numbers": dict(run["numbers"]), "missing": list(run["missing"]), **_tail(runs)}

    def took(found, key):
        value = (found.get(key) or {}).get("seconds")
        return value if isinstance(value, (int, float)) else None

    claims = []
    for row in rows:
        item = (found or {}).get(path(row["id"]))
        original = side(row, item, "original")
        claim = {"id": row["id"], "repeats": row["repeats"], "original": original}
        if ((original.get("build") or {}).get("left_nothing")) is True:
            claim["build_left_nothing"] = True  # the original's build created nothing the claim runs in its tree
        if reduced:
            claim["reduced"] = side(row, item, "candidate")
        run, build = took(original, "run"), took(original, "build") or 0.0
        if original["outcome"] == "passed" and run is not None:
            other = claim.get("reduced") or {}
            there = took(other, "run") if other.get("outcome") == "passed" else None
            claim["freeze_seconds"] = round(build + row["repeats"] * run, 1)
            # A claim with a build is compared in three arms: the original is built and run twice.
            twice = 2 if row.get("build") else 1
            claim["comparison_seconds"] = round(
                twice * build + (took(other, "build") if there is not None and "build" in other else build)
                + row["repeats"] * (twice * run + (run if there is None else there)), 1)
        claims.append(claim)
    sides = [claim[name] for claim in claims for name in ("original", "reduced") if name in claim]
    known = [claim.get("comparison_seconds") for claim in claims]
    return {"claims": claims, **{outcome: sum(found["outcome"] == outcome for found in sides) for outcome in TRIED},
            **({"comparison_seconds": round(sum(known), 1)} if claims and all(value is not None for value in known) else {})}


# One batch: every run of every command claim, on one machine.

def path(identifier):
    """How a batch names the command claim ``identifier`` among its files."""
    return PREFIX + identifier


def asked(row, calibrate, apart=False):
    """The command claim ``row`` (a contract's, or ``pending``'s) as a batch is asked for it
    (performance._batch reads ``path``, ``check``, ``device`` and ``batch_seconds``; the executor
    reads the GPUs of the check). ``batch_seconds``: what its runs may take together. A run of the
    original counts with the claim's time limit at the freeze (``calibrate``) and, once the
    original was timed, with twice what it took and a minute, and never more than the limit. A
    run of the candidate counts with the limit itself: how long the candidate takes is what the
    comparison is to find out, and a candidate that stays inside the claim's limit must be measured
    to its end and called worse by its numbers. (Counted with the original's time, a batch on a
    node ended in the run of a candidate four to six times slower, which was still inside its
    limit: the claim came out undecided for want of time, in every comparison, and the worst
    regressions were the ones nothing called one.)

    A claim with a build is compared in three arms (the original built twice, see the module), so
    the original's build and runs count twice in a comparison. ``apart``: the batch of a trial
    before a job is submitted, which asks each side for itself and builds the original once (_runs)."""
    timeout = row["check"]["timeout"]
    took = row.get("run_seconds")
    each = timeout if took is None else min(timeout, 2 * took + 60)
    # The build of each side, where the claim has one, by the same rule and beside the runs: the time limits of
    # its steps for a side that was not timed (the original at the freeze, a candidate always), and for the
    # original once its build was timed, twice what that took and a minute, never more than the limits. No
    # run's time limit counts for a build, and no build's for a run.
    build = row.get("build") or []
    limits = sum(step["timeout"] for step in build)
    built = row.get("build_seconds")
    ours = limits if built is None else min(limits, 2 * built + 60)
    twice = 2 if build and not apart else 1  # the arms of the original in a comparison: two where it is built twice
    return {"path": path(row["id"]), "kind": "command", "id": row["id"], "check": row["check"],
            "repeats": row["repeats"], "numbers": [_spec(number) for number in row["numbers"]],
            "scripts": copy.deepcopy(row["scripts"]),
            **({"build": copy.deepcopy(build), **({"recipes": True} if row.get("build_recipes") else {}),
                # What of ``batch_seconds`` is the builds', and by what a batch tells one build from another:
                # several claims that are built by the same steps are built once (batch_seconds).
                "build_asked": {"key": _build_key({"build": build, "recipes": row.get("build_recipes")})[1],
                                "seconds": ours if calibrate else twice * ours + limits}} if build else {}),
            **({"files": copy.deepcopy(row["files"])} if row.get("files") else {}),
            **({"cpus": row["cpus"]} if row.get("cpus") else {}), **({"apart": True} if apart else {}),
            **({"limits": dict(row["limits"])} if row.get("limits") else {}),
            "batch_seconds": (ours if calibrate else twice * ours + limits)
            + row["repeats"] * (each if calibrate else twice * each + timeout),
            **({"device": "gpu"} if row["gpus"] else {})}


def batch_seconds(items):
    """What the command claims ``items`` (``asked``'s) may take together in one batch: the sum of
    what each asks for its runs, and each distinct build once (``build_asked``: claims that are
    built by the same steps are built once in a tree, _built; the longest any of them asks for
    it counts). Counted for every claim, eight claims that run one program with other arguments
    asked for eight builds and more time than a job may have."""
    runs = sum(item["batch_seconds"] - (item.get("build_asked") or {}).get("seconds", 0) for item in items)
    builds = {}
    for item in items:
        asked = item.get("build_asked")
        if asked:
            builds[asked["key"]] = max(builds.get(asked["key"], 0), asked["seconds"])
    return runs + sum(builds.values())


def _spec(number):
    return {key: number[key] for key in ("name", "regex", "json", "measured") if key in number}


def measure_here(root, original, third, files, deadline, calibrate, snapshot):
    """One batch of command claims where this process runs it (performance._measure_here hands a
    batch whose files are command claims to this): {"node", "seconds", "reason", "files": {path:
    found}}.

    ``files`` are the claims as ``asked`` gives them. ``original`` is {"root", "commit"}: one
    export of it is the original's side. With ``calibrate`` (the freeze) that is the only side;
    otherwise ``third`` is {"commit"}, the candidate's commit of the repository at ``root``, and
    its export is the other side, with the original's bytes of every script of every claim written
    into it before its commit: both sides run the same benchmark files, whatever the candidate's
    tree holds at those paths.

    A claim's ``found`` is {"reason": None, "runs": {"original": [run], "candidate": [run]}}
    (``_run``'s records, in the order they ran) or why nothing of it ran. The sides run in turns,
    another one first in every repeat, never two at once. A command that fails or does not end is
    not run again: the runs up to that one are the answer. Each side writes cache directories of
    its own, removed when the batch ends. ``reason`` says why nothing was measured at all: no GPU
    device here for claims that declare one (``no_gpu_available``), an export that could not be
    made (``export_unavailable``, and the answer then says in ``export_error`` what kept it: the
    error's kind and words, one line of at most MAX_EXPORT_ERROR characters), or a script that is
    not the file the contract froze (``contract_files_changed``; the
    same for a file of the verifier's own whose content is not the one the contract froze).

    A claim that carries files of the verifier's own (``files``) has them written into the tree
    of every side before its commit, and a claim with a ``build`` is built in the tree of each
    side before its first run (_runs): after the export, after the scripts and the files are in
    place, here, where the runs are timed. ``found`` then also says what each side's build showed
    (``builds``), and holds no run where one of them did not pass.

    The claims that are built have trees of their own, which are lent nothing: neither what the
    original's preparation left (``prepared``) nor the native binaries of a checkout, on either
    side. Their build is what prepares them. The claims without a build are measured in trees
    that are lent what main lends, the original's at the freeze too.

    ``original`` may name ``without``: paths that every tree of the batch is exported without,
    on both sides (_absent). A comparison names the designed performance files of its contract
    so (performance.compare). The freeze measures a command claim before any designer has run, so
    what it froze are the numbers of trees without those files; the comparison's original is the
    commit that holds them, and a candidate's tree may lack them: a project's own benchmark
    command that takes every file of a directory would see them on one side alone, or fail on
    them where it froze without. A path that leaves the tree, or lies behind a link in it, makes
    the export one that could not be made."""
    from . import check_executor, check_sandbox, confinement, leaf_test_validity as validity, performance
    started, gpu = time.monotonic(), performance._on_gpu(files)
    answer = {"node": performance._node(gpu), "seconds": 0.0, "reason": None, "files": {}}
    if gpu and not check_executor.gpu_here():
        answer["reason"] = "no_gpu_available"
        return answer
    held = {}  # path -> the original's bytes of a script
    carried = {}  # path -> the bytes of a file of the verifier's own that a claim carries (``files``)
    for item in files:
        for entry in item.get("files") or ():
            data = entry["content"].encode("utf-8")
            if entry.get("sha256") not in (None, hashlib.sha256(data).hexdigest()) or carried.setdefault(entry["path"], data) != data:
                answer["reason"] = "contract_files_changed"
    if answer["reason"] is not None:
        return answer

    def made(directory, name, source, commit, frozen, rewrite=None, prepared=None, lend=True):
        tree = directory / name
        try:
            reason = validity.export(Path(source), commit, frozen, tree, deadline, rewrite=rewrite,
                                     **({"prepared": prepared} if prepared else {}), **({} if lend else {"lend": False}))
        except subprocess.TimeoutExpired:
            reason = "budget_exhausted"
        except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError) as error:
            # Why the tree could not be exported, in the error's own words (one line, bounded): the reason alone
            # told nobody what to look at (a repository whose store lacks a file of the commit read the same
            # as a disk that is full).
            reason = performance.UNAVAILABLE
            answer.setdefault("export_error", (type(error).__name__ + ": " + " ".join(str(error).split()))[:MAX_EXPORT_ERROR])
        return tree, reason

    absent = [name for name in original.get("without") or ()]  # what every tree of this batch is exported without

    def staged(tree, modules):
        # Before the candidate's tree is committed, and so before anything is built or run in it: the
        # original's bytes of every script, and the verifier's own files. What a candidate's side compiles
        # into the benchmark program is the original's benchmark source, whatever its author wrote there.
        _absent(tree, absent)
        _write(tree, {**held, **carried})
        return None

    def placed(tree, modules):
        _absent(tree, absent)
        _write(tree, carried)  # the verifier's own files, on the original's side too
        return None

    with tempfile.TemporaryDirectory(prefix="nanolize-performance-", dir=confinement.scratch()) as directory:
        directory = Path(directory)
        # Two sets of trees. ``lent``: for the claims without a build, the original's side with what its
        # preparation left beside the source, where the job recorded it (``prepared`` of ``original``:
        # performance._measure_here), and with the native binaries of its checkout, as on main. ``clean``: for
        # the claims that are built, exports that are lent nothing at all, on either side: the claim's build is
        # what prepares such a tree, here, in this batch. Lent the preparation's files, a build that goes by
        # time stamps did nothing on the original, which then ran a program compiled where the worker is, and
        # a build that keeps a cache of its configuration failed on the lent one.
        lent, clean = {}, {}
        builds = [item for item in files if item.get("build")]
        plain = [item for item in files if not item.get("build")] or not builds  # a batch without claims exports as it did

        def export(trees, name, source, commit, frozen, **more):
            if answer["reason"] is None:
                trees[name], answer["reason"] = made(directory / "built" if trees is clean else directory, name, source, commit,
                                                     frozen, **more, **({"lend": False} if trees is clean else {}))
        written = {"rewrite": placed} if carried or absent else {}
        if plain:
            export(lent, "original", original["root"], original["commit"], snapshot, prepared=original.get("prepared"), **written)
        if builds:
            (directory / "built").mkdir()
            export(clean, "original", original["root"], original["commit"], snapshot, **written)
        first = lent.get("original") or clean.get("original")
        for item in files if answer["reason"] is None else ():
            for script in item["scripts"]:
                try:
                    held[script["path"]] = (first / script["path"]).read_bytes()
                except OSError:
                    answer["reason"] = "contract_files_changed"
                    break
                if script.get("sha256") not in (None, hashlib.sha256(held[script["path"]]).hexdigest()):
                    answer["reason"] = "contract_files_changed"
        if not calibrate and any(not item.get("apart") for item in builds):
            # A second tree of the original, for the claims that are built: the original is built twice, and
            # what its two programs differ by is the noise of the comparison (_judged).
            export(clean, "original_again", original["root"], original["commit"], snapshot, **written)
        if not calibrate and plain:
            export(lent, "candidate", root, third["commit"], None, rewrite=staged)
        if not calibrate and builds:
            export(clean, "candidate", root, third["commit"], None, rewrite=staged)
        if answer["reason"] is None:
            scope = "call-" + uuid.uuid4().hex
            sides = {name: check_sandbox.side(scope, name) for name in ("original", "original_again", "candidate")}
            built = {}  # what the build of a tree showed, by its side and its steps (_built), and what it made (_runs)
            try:
                if "candidate" in clean:
                    # The compiled files the original's tree holds as it was exported, before anything is built
                    # in it: what a candidate's tree may hold of them (_runs).
                    try:
                        built[("held",)] = _held(clean["original"], deadline)
                    except TimeoutError:
                        answer["reason"] = "budget_exhausted"
                for item in files if answer["reason"] is None else ():
                    answer["files"][item["path"]] = ({"reason": "budget_exhausted"} if deadline - time.monotonic() <= 0
                                                     else _runs(clean if item.get("build") else lent, item, sides, deadline, built))
            finally:
                check_sandbox.release(sorted({name for item in files for name in item["check"].get("caches", ())}), scope)
    answer["seconds"] = round(time.monotonic() - started, 3)
    return answer


def _runs(trees, item, sides, deadline, built=None):
    """The runs of one command claim in ``trees`` ({"original": tree} and, for a comparison,
    "candidate"), by ``deadline`` (monotonic): measure_here's ``found`` for it.

    A claim with a build is built first, in the tree of each side, the original's before the
    candidate's (``built``: what the builds of this batch showed so far, _built), and ``found``
    then says what each build showed (``builds``: {side: _built's record}). Where a side's build
    did not pass nothing is run, on either side, and no later side is built: a comparison needs
    both programs, and a freeze the original's.

    The original is built first, and the paths its build created in its tree are the build's
    products (_products). Before the candidate's build two things are taken out of its tree: once
    for the tree, every file that is a compiled product by its first bytes and that the
    original's tree did not hold with the same bytes when it was exported (_swept; ``built`` holds
    what the original held, from measure_here), and what it holds at the paths of the build's
    products (_without). Its build then says how many files went and of which kinds
    (``products_removed``, ``products_removed_kinds``), and which (``products_removed_files``:
    MAX_REMOVED_LISTED at most, each with its path in the candidate's tree and why it went, one of
    REMOVED_REASONS; the ones at a path the build creates first): a candidate that commits a product is
    built from its own source all the same. Where the time of the batch ends while its tree is
    read, nothing of the claim is measured (``budget_exhausted``). The original's build says
    ``left_nothing`` where it created nothing the claim runs (_left_nothing).

    A trial before a job is submitted asks each side for itself (``apart`` on the claim: ``tried``
    reads the answer; it asks for one run): every side is built whatever another side's build
    showed, and each side that built is run whatever the other side's run showed. What it is to
    find is a claim that builds and runs on the original and not in a candidate's tree, and then
    it has to say both."""
    builds, apart = {}, bool(item.get("apart"))
    built = {} if built is None else built
    # The arms of this claim: the original, its second tree where the claim is built and the batch made one
    # (a comparison of a job: the original is built twice), and the candidate.
    order = [name for name in ("original", "original_again", "candidate")
             if name in trees and (name != "original_again" or item.get("build") and not apart)]
    runs = {name: [] for name in order}
    key = _build_key(item) if item.get("build") else None
    for name in order if item.get("build") else ():
        first = (name, *key) not in built  # these steps were not run in this tree yet
        if name == "candidate" and ("swept",) not in built:
            # Once for the candidate's tree, before anything is built in it: no compiled file but one the
            # original's tree held with the same bytes. (An object under a name the original's build does not
            # write, a precompiled header beside a slower header: a build takes them for its own work.)
            try:
                went = []
                built[("swept",)] = _swept(trees[name], built.get(("held",)) or {}, deadline, went)
                built[("named",)] = [{"path": path, "reason": "compiled_file"} for path in went]
            except TimeoutError:
                return {"reason": "budget_exhausted"}
        if name == "candidate" and first and ("products", *key) in built:
            # What the original's build created in its tree is a product of the build. A candidate that holds
            # something at such a path (a generated file, a link to a finished program) is built without it.
            went = []
            built[("removed", *key)] = _without(trees[name], built[("products", *key)], went)
            built[("named", *key)] = [{"path": path, "reason": "at_a_path_the_build_creates"} for path in went]
        before = _listed(trees[name]) if name == "original" and first else None
        builds[name] = _built(trees[name], item, name, sides[name], deadline, built)
        if "reason" in builds[name]:
            return {"reason": builds[name]["reason"]}
        if before is not None and builds[name]["status"] == "built":
            built[("products", *key)] = _products(trees[name], before)
        if name == "original" and builds[name]["status"] == "built" and ("products", *key) in built \
                and _left_nothing(item, built[("products", *key)]):
            builds[name] = {**builds[name], "left_nothing": True}
        if name == "candidate":
            kinds = {}
            for removed in (built.get(("swept",)), built.get(("removed", *key))):
                for kind, count in (removed or {}).items():
                    kinds[kind] = kinds.get(kind, 0) + count
            if kinds:
                files = [*(built.get(("named", *key)) or ()), *(built.get(("named",)) or ())][:MAX_REMOVED_LISTED]
                builds[name] = {**builds[name], "products_removed": sum(kinds.values()), "products_removed_kinds": kinds,
                                **({"products_removed_files": files} if files else {})}
        if builds[name]["status"] != "built" and not apart:
            return {"reason": None, "runs": runs, "builds": builds}
    order = [name for name in order if name not in builds or builds[name]["status"] == "built"]
    found = {"reason": None, "runs": runs, **({"builds": builds} if builds else {})}
    # A claim that declares processors holds them for its runs, every arm's (``processors``): it waits for
    # processors of its own for as long as the batch can spare beside what the runs themselves may take.
    spare = deadline - time.monotonic() - item["repeats"] * len(order) * item["check"]["timeout"]
    with processors(item.get("cpus"), time.monotonic() + max(0.0, min(PROCESSOR_WAIT, spare))) as taken:
        for number in range(item["repeats"]):
            first = number % len(order) if order else 0  # in turns, another arm first in every repeat
            for name in order[first:] + order[:first]:
                left = deadline - time.monotonic()
                if left <= 0:
                    return {"reason": "budget_exhausted"}
                from . import check_executor
                run = _run(trees[name], item,
                           {**item["check"], check_executor.TREE: "candidate" if name == "candidate" else "original"},
                           left, sides[name], **({"taken": taken} if taken else {}))
                if run["status"] == "timed_out" and deadline - time.monotonic() <= 0:
                    return {"reason": "budget_exhausted"}  # the batch's time ended in it: the command's own run was not too slow
                runs[name].append(run)
                if run["status"] != "passed" and not apart:
                    return found
    return found


# The statistic.

def steady(figures):
    """The repeats of one number that its spread is taken of: all of them, and from
    STEADY_REPEATS on all but the one farthest from their median (the first such, where two are
    as far). A multi-threaded run on a busy machine is slow once in eight or ten times; with
    three repeats the median does not see it, and with five the spread of all would make the
    number unsteady for that one run."""
    if len(figures) < STEADY_REPEATS:
        return list(figures)
    middle = statistics.median(figures)
    farthest = max(range(len(figures)), key=lambda index: abs(figures[index] - middle))
    return [figure for index, figure in enumerate(figures) if index != farthest]


def spread_percent(figures):
    """The relative spread of the repeats of one number: (largest - smallest) / median, as a
    percentage, of the repeats that count for it (``steady``: from STEADY_REPEATS on, without the
    farthest one; the median is of all of them); None where the median is not positive (no
    figure to hold another against)."""
    middle, kept = statistics.median(figures), steady(figures)
    return round(100 * (max(kept) - min(kept)) / middle, 2) if middle > 0 else None


def worse_percent(original, candidate, direction):
    """By how much the candidate's figure is worse than the original's (both positive), as a
    percentage of what the better figure would be: for a number where lower is better,
    candidate / original - 1; where higher is better, original / candidate - 1, so that a
    throughput that halves reads as the time that doubles, 100% worse. Negative: better."""
    ratio = candidate / original if direction == "lower" else original / candidate
    return round(100 * (ratio - 1), 1) + 0.0


def better_build(first, second, direction):
    """Which of the original's two builds a candidate is held against, from the figure of each (both
    positive): (``original`` or ``original_again``, that build's figure, by how much the other build's is
    worse, as worse_percent says it). The better one, whichever was built first: the two are the same
    code and neither is the true one. The one rule for every comparison whose arms are builds: a built
    command claim's numbers (_judged) and a designed benchmark file of a compiled language
    (performance.statistic)."""
    held = "original_again" if worse_percent(first, second, direction) < 0 else "original"
    better, other = (second, first) if held == "original_again" else (first, second)
    return held, better, worse_percent(better, other, direction)


def _ended(result):
    """What a record keeps of a run or a build step that did not end as a program does by itself, from
    its result (verification._run_process) or from a record that kept it: which limit it passed
    (``limit``: processes, memory, or the seconds of a run whose processes outlived its time), and
    the files of the memory file system that were removed with a step the verifier ended
    (``memory_files_removed``) or that a step which did not pass left there
    (``memory_files_left``: named for the owner, who is the one to remove them)."""
    return {key: copy.deepcopy(result[key]) for key in ("limit", "memory_files_removed", "memory_files_left") if result.get(key)}


def _tail(runs):
    """What a record keeps of the first of ``runs`` that says something went wrong: its exit code
    and the tail of its output; of a build that did not pass also the lines of its output that
    hold an error (``error_lines``). All of it is the owner's."""
    run = next((run for run in runs if "output_tail" in run), None)
    return {} if run is None else {"exit_code": run.get("exit_code"), "output_tail": run["output_tail"],
                                   **({"error_lines": run["error_lines"]} if run.get("error_lines") else {}),
                                   **({"output_truncated": True} if run.get("output_truncated") else {})}


# The freeze side.

def pending(commands, manifest, tolerance, tree=None, reason="freeze_not_run", recipes=None):
    """The command claims of a manifest as a contract lists them before any of them ran: each with
    its check, its scripts (with the digest of the file in ``tree``, the original's checkout,
    where that is given) and its numbers with the tolerance and the spread each is held to
    (``tolerance``: the owner's, for a number that names none; half a number's tolerance for a
    spread it does not name), ``not_measured`` with ``reason``, and no number a criterion. What
    ``frozen`` fills in.

    A claim that says how its program is built also has its ``build`` (the steps as checks of the
    verifier's, ``steps``; ``recipes``: the job's preparation recipes, for a claim whose build
    they are, which then says ``build_recipes``), a claim with files of the verifier's own its
    ``files`` (each with its content and the digest of it), and a claim that names capabilities
    its ``capabilities``. A claim whose build is the job's preparation recipes in a job that has
    none cannot be built: its ``build`` stays the word (PREPARE) and ``freeze`` leaves it
    ``build_not_configured``. A claim without these fields has none of the keys."""
    rows = []
    for command in commands:
        numbers = []
        for spec in specs(command):
            allowed = spec.get("tolerance_percent", tolerance)
            numbers.append({**{key: spec[key] for key in ("name", "regex", "json", "measured", "direction") if key in spec},
                            **({"memory": True} if spec.get("memory") else {}), "tolerance_percent": allowed,
                            "max_spread_percent": spec.get("max_spread_percent", allowed / 2),
                            "criterion": False, "reason": reason})
        scripts = [{"path": name, **({"sha256": hashlib.sha256((Path(tree) / name).read_bytes()).hexdigest()}
                                     if tree is not None and (Path(tree) / name).is_file() else {})}
                   for name in command["scripts"]]
        build = steps(command, manifest, recipes)
        carried = [{"path": entry["path"], "sha256": hashlib.sha256(entry["content"].encode("utf-8")).hexdigest(),
                    "content": entry["content"]} for entry in command.get("files") or ()]
        rows.append({"id": command["id"], "measures": command["measures"], "check": check(command, manifest),
                     "gpus": command["gpus"], "repeats": command["repeats"], "scripts": scripts,
                     **({"build": PREPARE if build is None else build} if build != [] else {}),
                     **({"build_recipes": True} if build and command["build"] == PREPARE else {}),
                     **({"files": carried} if carried else {}),
                     **({"capabilities": list(command["capabilities"])} if command.get("capabilities") else {}),
                     **({"cpus": command["cpus"]} if command.get("cpus") else {}),
                     **({"limits": dict(command["limits"])} if command.get("limits") else {}),
                     "status": "not_measured", "reason": reason, "numbers": numbers})
    return rows


def _export_error(found):
    """{"error": the words of what kept a tree from being exported} for a finding that says them, else {}."""
    said = found.get("error")
    return {"error": said[:MAX_EXPORT_ERROR]} if isinstance(said, str) and said and found.get("reason") == "export_unavailable" else {}


def frozen(row, found):
    """The command claim ``row`` (``pending``'s) with what its runs on the original showed
    (``found``: measure_here's for it, or {"reason"} of a batch that gave none): ``measured`` when
    every repeat passed, with ``run_seconds`` (the median of what a run took), else
    ``not_measured`` with why (``fails_on_original`` with the exit code and the output's tail,
    ``too_slow`` for a run stopped at its time limit, ``not_started`` for a command that could not
    be started, ``over_limit`` for a run that was ended for a limit of processes, of memory or of time, with
    which one (``limit``), or the batch's reason, with the words of what kept a tree from being
    exported where that is it, ``error``). Each number of a measured claim has its ``samples``, their
    median (``original``) and their ``spread_percent``, and is a criterion when the spread is
    within its ``max_spread_percent``; else it says ``not_stable``, or ``number_not_found`` (with
    the output's tail, on the claim) where a run's output did not hold it (``output_truncated``
    where a run printed more than is read), or ``not_positive``.

    A claim with a build whose build did not pass on the original is ``not_measured`` with
    ``build_failed_on_original`` and keeps what the build showed (``built``: its status, the step,
    the exit code, what the steps took, the places the compiler named) and the tail of the step's
    output, for the owner; a measured one keeps what the original's build took (``build_seconds``),
    by which a later batch asks for its time (``asked``). A claim whose build passed and created
    nothing the claim runs in its tree says ``build_left_nothing`` (_left_nothing), measured or not."""
    def unmeasured(reason, **more):
        return {**row, "status": "not_measured", "reason": reason if reason in REASONS else "trial_unavailable", **more,
                "numbers": [{**number, "criterion": False, "reason": reason if reason in REASONS else "trial_unavailable"}
                            for number in row["numbers"]]}

    if found.get("reason") is not None:
        return unmeasured({"contract_files_changed": "script_missing"}.get(found["reason"], found["reason"]), **_export_error(found))
    built = (found.get("builds") or {}).get("original")
    if built is not None and built["status"] != "built":
        return unmeasured("build_failed_on_original", built=_shown(built), **_tail([built]))
    # Of a build that passed and created nothing the claim runs in its tree (_left_nothing): said on the row.
    noted = {"build_left_nothing": True} if built is not None and built.get("left_nothing") is True else {}
    runs = found["runs"]["original"]
    failed = next((run for run in runs if run["status"] != "passed"), None)
    if failed is not None:
        return unmeasured({"timed_out": "too_slow", "execution_failed": "not_started",
                           core.OVER_LIMIT: "over_limit"}.get(failed["status"], "fails_on_original"),
                          **_ended(failed), **noted, **_tail(runs))
    numbers = []
    for number in row["numbers"]:
        kept = {key: value for key, value in number.items() if key != "reason"}
        figures = [run["numbers"].get(number["name"]) for run in runs]
        if any(figure is None for figure in figures):
            numbers.append({**kept, "criterion": False, "reason": _unread(runs)})
            continue
        spread, middle = spread_percent(figures), statistics.median(figures)
        steady = spread is not None and spread <= number["max_spread_percent"]
        numbers.append({**kept, "criterion": steady, **({} if steady else {"reason": "not_stable" if spread is not None
                                                                              else "not_positive"}),
                        "samples": figures, "original": middle, **({"spread_percent": spread} if spread is not None else {}),
                        **({"spread_without_farthest": True} if spread is not None and len(figures) >= STEADY_REPEATS else {})})
    took = [run["seconds"] for run in runs if isinstance(run.get("seconds"), (int, float))]
    measured = {key: value for key, value in row.items() if key != "reason"}
    return {**measured, "status": "measured", **({"run_seconds": round(statistics.median(took), 3)} if took else {}),
            **({"build_seconds": built["seconds"]} if built is not None else {}), **noted,
            "numbers": numbers, **_tail(runs)}


def _shown(built):
    """What a record keeps of a side's build (_built's record) beside the tail of its output: its
    status, what its steps took, and for one that did not pass the step, its exit code and the
    places the compiler named."""
    return {key: copy.deepcopy(built[key]) for key in ("status", "seconds", "steps", "step", "exit_code", "places", "limit",
                                                       "memory_files_removed", "memory_files_left",
                                                       "undefined_references", "places_cut", "products_removed",
                                                       "products_removed_kinds", "products_removed_files",
                                                       "left_nothing", "error")
            if key in built}


def _unread(runs):
    """Why a number is in none of ``runs``' output: one of them printed more than is read
    (``output_truncated``), else the output does not hold it (``number_not_found``)."""
    return "output_truncated" if any(run.get("output_truncated") for run in runs) else "number_not_found"


def freeze(root, head, rows, settings, deadline, snapshot=None, prepared=None):
    """Run the command claims ``rows`` (``pending``'s) on the original, ``repeats`` times each,
    where the job's comparisons will run, by ``deadline`` (epoch seconds): {"rows": each as
    ``frozen`` gives it, "place": where the batch ran (None where none did), "seconds"}, and what
    was said of a GPU batch that measured nothing (performance._batches: ``gpu_not_had``,
    ``unavailable``).

    ``root`` is the original's checkout and ``head`` the commit that is exported. The claims that
    declare GPUs are one batch and the others another, as benchmark files of the two devices are;
    a GPU batch that cannot be had leaves its claims ``no_gpu_available``, one that failed
    ``trial_unavailable``, and what the other batch measured stands.

    ``prepared``: what the job's baseline recorded of the entries the original's preparation left
    beside its source (baseline_guard._prepared). The original's export is lent them, as it is in
    every comparison (performance.compare): before, a command that needs a file a build generated
    failed at the freeze and would have run in the comparisons, which then never came. A claim
    whose build is the job's preparation recipes in a job without any (``pending``) is not run:
    ``build_not_configured``."""
    from . import performance
    started = time.time()
    running = [row for row in rows if row.get("build") != PREPARE]
    found, places, reason, said = performance._batches(
        Path(root), {"root": str(root), "commit": head, **({"prepared": prepared} if prepared else {})}, {},
        [asked(row, True) for row in running], {}, settings, deadline, True, snapshot, apart=True) if running else ({}, {}, None, {})
    return {"rows": [frozen(row, {"reason": "build_not_configured"} if row.get("build") == PREPARE else
                            found.get(path(row["id"])) or {"reason": reason or "budget_exhausted"}) for row in rows],
            "place": places.get("gpu") or places.get("cpu"), **said, "seconds": round(time.time() - started, 3)}


def criteria(contract):
    """How many numbers of the command claims of ``contract`` (a job's performance contract, None
    for none) are criteria: what a comparison of the command claims alone would decide by."""
    return sum(1 for row in (contract or {}).get("commands") or [] for number in row["numbers"] if number["criterion"])


# The evidence side.

def compared(row, found):
    """What a comparison's record says of the numbers of the command claim ``row`` (a contract's),
    one benchmark for each (performance.compare lists them with the designed ones): its id, kind
    ``command``, the claim, the number's name and direction, whether it is a criterion, and its
    outcome from ``found`` (measure_here's for the claim, or {"reason"} where its batch gave none).
    It names no capability (the command runs the project as a whole) and holds no sentence: the
    claim's is in the record's ``commands`` (results), and none of a command claim goes to an author.

    A criterion ends ``passed`` or ``slower`` (worse than its tolerance in its direction: the word
    every failed criterion has), with the medians of both sides (``original``, ``candidate``), how
    much worse the candidate is (``slower_percent``, worse_percent), what it was allowed
    (``allowed_percent``), the spread of each side's repeats and their samples; ``error`` where the
    candidate's command failed (``command_failed``), its output does not hold the number
    (``number_not_found``; ``output_truncated`` where it printed more than is read), each with the
    exit code and the output's tail, or the candidate's figure is not positive (``not_positive``:
    no time, rate or memory is zero, so it is no measurement, in either direction); ``timed_out`` where the
    candidate's run was stopped at the time limit; ``inconclusive`` where the original's side says
    nothing in this batch (``original_failed``, ``too_noisy``: its repeats differ by more than the
    number's ``max_spread_percent``, ``not_positive``) or the batch did not run the claim (its
    reason). A number that is no criterion is ``measured`` with the same figures, or
    ``not_measured``.

    Of a claim with a build, which a job's comparison builds twice on the original's side: the
    candidate is held against the better of the original's two builds (``held_against``:
    ``original`` or ``original_again``; ``slower_percent`` is of that one's figure), the noise is
    by how much the other build is worse than it (``noise_percent``), and either build's repeats
    that differ by more than ``max_spread_percent`` decide nothing (``too_noisy``).

    Where the candidate's build did not pass, every criterion ends
    ``error`` with ``build_failed`` and keeps what the build showed (``build``: its status, the
    step, the exit code, the places the compiler named) and the tail of the step's output; that
    is no measurement of a number, and it is the candidate's all the same (one that passed its
    behavior checks and no longer compiles the project's own benchmark program has most often
    dropped what only the benchmark uses). Where the original's build did not pass in this batch,
    which it did at the freeze, nothing is decided (``original_build_failed``). A claim that names
    capabilities has them on each entry (``capabilities``).

    Two things of the batch are said on a criterion beside its outcome. One that did not pass
    (``error``, ``slower``, ``timed_out``) keeps the files that were taken out of the candidate's
    tree before its build, where any were (``removed_files``, ``removed_count``: _taken_out), for
    the candidate's author to be told its own of them. And one that reads ``slower`` while another
    measurement ran on the processors of the claim's runs decides nothing (``too_noisy``, with
    ``cpus_contended``: _disturbed)."""
    entries = []
    for number in row["numbers"]:
        entry = {"id": number["id"], "kind": "command", "capability": None, "criterion": number["criterion"],
                 "command": row["id"], "name": number["name"], "direction": number["direction"],
                 **({"capabilities": list(row["capabilities"])} if row.get("capabilities") else {}),
                 **({} if number["criterion"] else {"reason": number.get("reason") or "not_reported"})}
        entry.update(_judged(number, found))
        entry.update(_disturbed(entry, found))
        entry.update(_taken_out(entry, found))
        entries.append(entry)
    return entries


def _disturbed(entry, found):
    """What the criterion ``entry`` (as _judged left it) is where another live measurement of the
    account ran on the processors of its claim's runs (a run of the batch says ``cpus_contended``:
    this measurement could not have enough of its own and ran on another's, or another ran on
    this one's): one that reads ``slower`` decides nothing, ``inconclusive`` with ``too_noisy``
    and ``cpus_contended``, and keeps its figures. What the candidate lost may be what the other
    measurement took, on either side's runs; a comparison that decided nothing is made again,
    where a failure would have sent an author to repair what may not be slow. Every other outcome
    stands as it is (a pass too: the claim's row says that its processors were shared), and so
    does every criterion of runs that say only that their processors may have been shared
    (``cpus_shared`` where the place has no locks: nothing is known there)."""
    if entry.get("status") != "slower":
        return {}
    runs = [run for made in (found.get("runs") or {}).values() for run in made if isinstance(run, dict)]
    if not any(run.get("cpus_contended") is True for run in runs):
        return {}
    return {"status": "inconclusive", "reason": "too_noisy", "cpus_contended": True}


def _taken_out(entry, found):
    """{"removed_files", "removed_count"} for a criterion ``entry`` that did not pass (``error``,
    ``slower``, ``timed_out``) of a claim before whose build files were taken out of the
    candidate's tree (_runs: ``products_removed_files`` and ``products_removed`` of the candidate's
    build): which went, each with why, and how many went in all. A candidate that keeps as source
    a file the original's build generates, or that brings a compiled file as data, loses it there,
    and its build or its run then fails for a file that its author's own workspace holds: the
    finding has to say which files went (author_removed). {} for every other entry."""
    built = (found.get("builds") or {}).get("candidate") or {}
    files = built.get("products_removed_files")
    if not files or entry.get("status") not in ("error", "slower", "timed_out"):
        return {}
    return {"removed_files": copy.deepcopy(files), "removed_count": built["products_removed"]}


def _judged(number, found):
    criterion = number["criterion"]

    def undecided(reason, **more):
        return {"status": "inconclusive", "reason": reason, **more} if criterion else {"status": "not_measured"}

    if found.get("reason") is not None:
        return undecided(found["reason"])
    builds = found.get("builds") or {}
    for side, built in builds.items():
        if built["status"] == "built":
            continue
        if side != "candidate":
            return undecided("original_build_failed", build=_shown(built), **_tail([built]))
        return ({"status": "error", "reason": "build_failed", "build": _shown(built), **_tail([built])} if criterion
                else {"status": "not_measured"})
    original, candidate = found["runs"].get("original") or [], found["runs"].get("candidate") or []
    failed = next((run for run in candidate if run["status"] != "passed"), None)
    if failed is not None:
        if not criterion:
            return {"status": "not_measured"}
        if failed["status"] == "timed_out":
            return {"status": "timed_out"}
        if failed["status"] == core.OVER_LIMIT:  # ended for a limit of processes, of memory or of time: the candidate's run, and which
            return {"status": "error", "reason": "over_limit", **_ended(failed),
                    **_tail([failed])}
        return {"status": "error", "reason": "command_failed", **_tail([failed])}
    if not original or not candidate or any(run["status"] != "passed" for run in original):
        return undecided("original_failed", **_tail(original))
    theirs = [run["numbers"].get(number["name"]) for run in candidate]
    ours = [run["numbers"].get(number["name"]) for run in original]
    if any(figure is None for figure in theirs):
        return {"status": "error", "reason": _unread(candidate), **_tail(candidate)} if criterion else {"status": "not_measured"}
    if any(figure is None for figure in ours):
        return undecided("original_failed", **_tail(original))
    before, after = statistics.median(ours), statistics.median(theirs)
    spread, other = spread_percent(ours), spread_percent(theirs)
    allowed = number["tolerance_percent"]
    figures = {"original": before, "candidate": after, "allowed_percent": allowed,
               **({"spread_percent": spread} if spread is not None else {}),
               **({"candidate_spread_percent": other} if other is not None else {}),
               **({"spread_without_farthest": True} if len(ours) >= STEADY_REPEATS else {}),
               "repeats": len(theirs), "samples": {"original": ours, "candidate": theirs}}
    if before <= 0:
        return undecided("not_positive", **figures)
    again = found["runs"].get("original_again")
    if again is not None:
        # The original's second build (a claim with a build, in a job's comparison): what the figures of its
        # two builds differ by is noise, and the allowed difference is widened by it as a designed benchmark
        # file's is by what its two runs of the original differ by (performance.statistic).
        from .performance import MAX_ALLOWED_PERCENT, WIDEN
        twice = [run["numbers"].get(number["name"]) for run in again]
        if not again or any(run["status"] != "passed" for run in again) or any(figure is None for figure in twice):
            return undecided("original_failed", **_tail(again))
        second = statistics.median(twice)
        if second <= 0:
            return undecided("not_positive", **figures)
        # The two builds are the same code, and neither is the true one: the candidate is held against the
        # BETTER of them, and the noise is by how much the other is worse than that one, whichever was built
        # first. (Held against the first build alone, with the noise read from the first to the second, a
        # first build that happened to be the slower one gave the candidate a slower original to be held
        # against and a wider allowance on top: with builds 40% apart a candidate 90% slower passed.)
        held, better, noise = better_build(before, second, number["direction"])
        allowed = allowed if noise <= allowed else math.ceil(WIDEN * noise)
        unsteady = spread_percent(twice)
        figures.update({"original_again": second, "held_against": held, "noise_percent": noise, "allowed_percent": allowed,
                        "original_again_spread_percent": unsteady,
                        **({"widened": True} if allowed > number["tolerance_percent"] else {}),
                        "samples": {**figures["samples"], "original_again": twice}})
        # From here on the original's figure is the better build's, and its repeats are steady only where
        # both builds' are: either could have been the one the candidate is held against.
        before, spread = better, max(spread, unsteady)
        if criterion and after > 0 and allowed > max(number["tolerance_percent"], MAX_ALLOWED_PERCENT):
            return {"status": "inconclusive", "reason": "too_noisy", **figures,
                    "slower_percent": worse_percent(before, after, number["direction"])}
    if after <= 0:
        # No time, rate or memory is zero: "peak memory: 0.0 MiB" is what a candidate prints that never reached
        # the device, and where lower is better it read as 100% better and passed. It is no measurement, in
        # either direction, and the candidate's code printed it: a failure of the criterion that says so.
        return {"status": "error", "reason": "not_positive", **figures} if criterion else {"status": "measured", **figures}
    worse = figures["slower_percent"] = worse_percent(before, after, number["direction"])
    if not criterion:
        return {"status": "measured", **figures}
    if spread > number["max_spread_percent"]:
        return {"status": "inconclusive", "reason": "too_noisy", **figures}
    return {"status": "passed" if worse <= allowed else "slower", **figures}


_WORST = ("error", "timed_out", "slower", "inconclusive", "passed")  # a claim's outcome: the first its criteria show


def _had(cpus, batch):
    """What the runs of a batch's claim that declares ``cpus`` processors had of them, where it is less
    than the claim says: ``cpus_had`` (the fewest a run was confined to, where that is fewer than asked
    for: the place had no more), ``cpus_shared`` (a run's processors were not the measurement's own:
    none could be had in its time, or the place has no locks to take them with) and ``cpus_contended``
    (another measurement ran on a run's processors too, ``contended``). {} for runs that had what was
    asked, and for a claim the batch did not run."""
    made = [run for runs in ((batch or {}).get("runs") or {}).values() for run in runs if isinstance(run, dict)]
    counted = [run["cpus"] for run in made if type(run.get("cpus")) is int]
    return {**({"cpus_had": min(counted)} if counted and min(counted) < cpus else {}),
            **({"cpus_shared": True} if any(run.get("cpus_shared") is True for run in made) else {}),
            **({"cpus_contended": True} if any(run.get("cpus_contended") is True for run in made) else {})}


def results(contract, benchmarks, found=None):
    """The command claims of ``contract`` as a comparison's record lists them (``commands``), from
    the record's ``benchmarks``: for each claim its id and sentence, the ``status`` it was frozen
    with (``measured``: every repeat on the original passed when the contract was frozen) and the
    reason where it has one, the GPUs and repeats it declares, whether this comparison ran it
    (``compared``; ``found``: the batch's findings by path, none for a record that ran nothing),
    the worst its criteria showed here (``outcome``) or why it was not run (``uncompared``, and
    ``error`` of a tree that could not be exported: the words of what kept it), and
    its ``numbers``: each with its id, name, direction, tolerance and allowed spread, whether it is
    a criterion, and either what this comparison showed (the benchmark's outcome and figures) or,
    for a claim that was not compared, what the freeze showed (``original``, ``spread_percent``,
    the reason it is no criterion). A claim that declares processors says them (``cpus``) and,
    of a comparison that ran it, what its runs had where that is less (_had: ``cpus_had``,
    ``cpus_shared``). These rows are the owner's: the sentence goes to no author."""
    shown = {item["id"]: item for item in benchmarks if item.get("kind") == "command"}
    rows = []
    for row in (contract or {}).get("commands") or []:
        batch = (found or {}).get(path(row["id"]))
        ran = batch is not None and batch.get("reason") is None
        numbers = []
        for number in row["numbers"]:
            kept = {key: number[key] for key in ("id", "name", "direction", "tolerance_percent", "max_spread_percent",
                                                 "criterion", "memory") if key in number}
            item = shown.get(number["id"]) if ran else None
            if item is not None:
                kept.update({key: item[key] for key in ("status", "reason", "original", "candidate", "slower_percent",
                                                        "spread_percent", "candidate_spread_percent", "repeats",
                                                        "original_again", "held_against", "original_again_spread_percent",
                                                        "noise_percent", "allowed_percent", "widened",
                                                        "spread_without_farthest")
                             if key in item})
            else:
                kept.update({key: number[key] for key in ("reason", "original", "spread_percent") if key in number})
            numbers.append(kept)
        decided = [number.get("status") for number in numbers if number["criterion"]]
        outcome = next((status for status in _WORST if status in decided), None)
        rows.append({"id": row["id"], "measures": row["measures"], "status": row["status"],
                     **({"reason": row["reason"]} if row.get("reason") else {}),
                     "gpus": row["gpus"], "repeats": row["repeats"],
                     "criteria": sum(1 for number in row["numbers"] if number["criterion"]), "compared": ran,
                     # Of a claim with a build: what each side's build showed in this comparison.
                     **({"builds": {side: _shown(built) for side, built in batch["builds"].items()}}
                        if ran and batch.get("builds") else {}),
                     **({"capabilities": list(row["capabilities"])} if row.get("capabilities") else {}),
                     **({"cpus": row["cpus"], **_had(row["cpus"], batch if ran else None)} if row.get("cpus") else {}),
                     # Of a claim whose original's build created nothing the claim runs in its tree (the freeze).
                     **({"build_left_nothing": True} if row.get("build_left_nothing") is True else {}),
                     **({"outcome": outcome} if ran and outcome is not None else {}),
                     **({"uncompared": batch["reason"], **_export_error(batch)}
                        if batch is not None and isinstance(batch.get("reason"), str) else {}),
                     "numbers": numbers})
    return rows
