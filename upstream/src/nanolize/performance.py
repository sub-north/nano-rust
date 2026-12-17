# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance: the owner's switch, the frozen benchmarks and the measurement.

A job whose owner turns this on holds the rewritten project to the original's speed as well as to
its behaviour. The switch is ``performance`` in the job's configuration. A job without the key does
nothing of what this module describes: no file, no record, no sentence an agent reads (every hook
asks ``enabled(config)`` first).

What is measured is written by the job's test designers while the contract is frozen, beside the
leaf's designed tests: benchmark files (``bench_<name>.py``: functions that only run a workload and
are timed) and count files (``count_<name>.py``: ordinary pytest files that assert how much work
the leaf does). They live in a record of their own, the performance contract
(``performance-contract.json`` in the job directory, sealed with the contract), and a comparison is
an evidence record of its own kind.

A benchmark file is no check of the manifest. A count file is one, marked ``count``
(capabilities.count_checks), because it needs no timing: it runs with the behavior checks, on the
original when the baseline is captured and on a candidate in every full behavior comparison (a
targeted one runs those it names or screens), which
keeps its result apart from theirs (a report's ``count_checks``). It is no behavior check: no
capability is covered by it and its failure fails no comparison. What its tests show stays what
it was, performance criteria: a comparison here reads them from the behavior comparison of the
same code (``counted``) and runs no count file itself. (A contract frozen before count files were
checks of a manifest has them in none; a comparison still runs those, as it did.)

How a time is compared:

- No stored time is ever compared with a later one. Every measurement is one batch on one machine
  with three arms, each a fresh export: A is the original, B is the original again, X is what is
  judged (a candidate; at freeze the original with one leaf made slower). The arms run in turns
  (A B X, B X A, X A B, ...), one process for each run of a file, never several at once.
- For one function and one run the time is the median of its timed calls. How often a function is
  called in a run is fixed once, on the original at freeze, and kept in the contract, so that every
  later run repeats it equally often in every arm.
- Two clocks time every call: the seconds that pass, and the processor time the process uses. The
  first is what a user waits for and decides wherever it is steady. On a machine that others load,
  or that limits processor time in short periods, a process is held up for longer than a call
  takes, and two runs of the same code differ by several times in the seconds that pass while they
  use the same processor time. So where the first clock's noise exceeds the owner's tolerance and
  the processor clock's is smaller, the processor clock decides, and the record says so
  (``clock``). A workload that waits instead of working (a sleep, a lock, the network) is then not
  held to its waiting.
- The noise of a measurement is the largest difference B showed against A in any round, or the
  most that one arm's time differed between two rounds, whichever is larger: what runs of the same
  code differ by, here and now. How much slower X is, is the median over the
  rounds of X against A. The owner's tolerance is the allowed difference; where the noise is larger
  the allowed difference is widened above it and the record says so, and where it would have to be
  wider than MAX_ALLOWED_PERCENT the measurement says nothing about that benchmark (inconclusive).
- A benchmark that is slower than allowed is measured a second time in the same batch and counts
  as slower only when both measurements say so.

A benchmark becomes a criterion only after it noticed a slowdown: at freeze its leaf's functions
are made to take twice as long (leaf_test_validity._Slowdown), and a benchmark that does not get
slower by more than its allowed difference spends its time elsewhere and is kept as a measurement
only. A count file is validated as a designed test is.

What a job measures is its scope (``scope``). Under "declared", the default, it is the performance
the project itself declares: the claims of the owner's setting (``claims``), each a sentence of
the project's own documents or a task of its own benchmark code, with the capability its
workload enters through. Only those capabilities get benchmark files, every benchmark function
names the claim it measures, no count file is written, and a job accepts at most
``max_benchmarks`` timed functions. A project that declares nothing (no claim) has nothing to be
held to: such a job designs no file, measures nothing and says ``not_declared``, which is neither
passed nor a gap (``undeclared``). Under "leaves" every selected leaf with source of its
own gets performance files, as every job did before there were claims; a contract or a
configuration from then names no scope and is read as that.

A claim may say that its workload runs on a GPU (``device``). Its benchmark file is then measured
with one GPU, whatever number the project's own statement names: the file's check asks for one
(``benchmark_check``), the files of the two devices are measured in batches of their own (a batch
is one machine, and only one of them needs a GPU), the runner waits for the device around every
timed call (benchmark_runner), and the seconds that pass decide alone: what a device computes is
no processor time of the process. A claim that cannot be measured so (no GPU can be had, the file
fails or is too slow with one) is not measured, and the contract says why (``NOT_MEASURED``).
How a time is measured and judged is the same for every scope and device.

Beside the designers' files a job may measure the project's own benchmark command (a command claim,
performance_commands), which the manifest declares: the original and the candidate both run that
command, with the original's version of the benchmark's files, and the numbers it prints are
compared. Such a claim needs no designer and is under every scope. It is frozen with the contract
(``commands``: each number a criterion when the original's repeats are steady, no leaf is slowed
for it), every comparison measures it in a batch of its own (``compare``), and its numbers are
benchmarks of the comparison's record like the designed ones (kind ``command``). It alone is
measured for a candidate whose behavior comparison left gaps; the record then says so
(``behavior``: UNVERIFIED) and is information: its status is ``inconclusive`` whatever the numbers
showed, so it is never an acceptance of the candidate's performance and never a failure of it.

Names, paths and the designers' sentences stay in the contract and in the comparison records, which
are the owner's. What a job does with a finished record (the tool's answer, the gap, what an author
is told, the public views) is performance_evidence.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from . import benchmark_runner
from . import prompts
from . import verification as core

CONTRACT = "performance-contract.json"
# What the submission said of each of the project's claims: how the job will measure it, or why not, for the
# selection that was submitted (performance_claims.ways of the submitted plan). Written once, when the job is
# made, in the job's directory: the answer every later step of the job holds a claim's ``way`` to, whatever the
# job itself does to the claim's capability afterwards (submitted_ways).
WAYS_FILE = "performance-ways.json"
KINDS = ("time", "count")
PREFIXES = {"time": "bench_", "count": "count_"}  # of a file's name; "bench_" also of a timed function's

TOLERANCE_PERCENT = 20   # how much slower than the original a candidate may be on a timed benchmark
REPETITIONS = 5          # rounds of one measurement, each a run of every arm
MAX_REPAIRS = 2          # author calls spent on performance repair
_RANGES = {"tolerance_percent": (1, 500), "repetitions": (3, 15), "max_repairs": (0, 10)}
_DEFAULTS = {"tolerance_percent": TOLERANCE_PERCENT, "repetitions": REPETITIONS, "max_repairs": MAX_REPAIRS}
SCOPES = ("declared", "leaves")  # what a job measures (normalize); the first is the default
MAX_BENCHMARKS = 20      # timed benchmark functions a job accepts under scope "declared"
MAX_CLAIMS = 10          # claims a list may hold unless the owner names another number (at most max_benchmarks)
MOST_BENCHMARKS = 200    # the most an owner may set that to

MIN_CALL_SECONDS = 0.001   # what a designer is asked to make one call of a workload take at least
MAX_CALL_SECONDS = 5.0     # a call that takes longer on the original is no benchmark (too_slow)
SAMPLE_SECONDS = 0.2       # a function is called so often in one run that its timed calls take about this long
MAX_CASES = 8              # functions in one benchmark file
MAX_FILES = 3              # performance files of a leaf in one answer
SLOWDOWN_FACTOR = 1.0      # at freeze a leaf's functions take this much longer again: twice as long
WIDEN = 1.25               # the allowed difference, where the noise exceeds the tolerance, as a multiple of the noise
MAX_ALLOWED_PERCENT = 100  # a wider allowed difference decides nothing: the benchmark is inconclusive
EARLY_ROUNDS = 3           # rounds after which a file whose functions are all well within their limit is done
MAX_REPORT_BYTES = 8 * 1024 * 1024  # a runner's report beyond this is not read
RUN_SECONDS = 30           # what one run of a benchmark file is expected to take at most, to ask a node for time
# A benchmark file of a compiled language (C/C++, Rust, Go: nanolize.compiled). Its check is the words of the
# toolkit's command, which name the language, the build shell and the file; REPORT stands in them where each
# run's own report goes (command). The verifier builds the file against each arm before the arm's first run,
# outside the run's time (verification's compiled checks), and BUILD_SECONDS is what a node is asked for a
# build of one arm. The arm of a trial that is the original with the leaf slowed is the original with the
# leaf's own files slowed by its toolkit (benchmark_generators.Compiled: C/C++ compiled without optimisation,
# Go and Rust with every function taking its time again). By how much the first slows a run is no number
# anybody chose, and the second costs at every call into those files, so such an arm's runs may take
# UNOPTIMISED_TIMES as long as the original's.
REPORT = "{benchmark_report}"
BUILD_SECONDS = 600
UNOPTIMISED_TIMES = 20
# The three arms of such a file are three BUILDS, and two builds of one source are not one program: where the
# compiler put the code differs, and with it the time of a short workload (measured on a large C++ project with
# a CMake shell: the two builds of the original 10% to 56% apart on four workloads, the same from file to
# file). Neither build is the true one. So a file whose arms are builds is judged as a built command claim is
# (performance_commands.better_build): the judged arm is held against the BETTER of the original's two builds,
# and the noise is by how much the other is worse than that one, whichever was built first. (Held against the
# first build, a first build that happened to be the slower one let a candidate that does 1.9 times the work
# pass.) And its allowed difference is never under BUILT_TOLERANCE_PERCENT, whatever the owner's tolerance
# says: a candidate of equal code is another build too.
BUILT_TOLERANCE_PERCENT = 20
# The first job that designed benchmarks for a C project measured them as a Python file is measured: a sample
# of SAMPLE_SECONDS (six calls of a workload of some tens of milliseconds), wherever the node's scheduler put
# the process. On a node that other jobs loaded the two arms of the original read 19% to 32% apart, and five of
# six allowed differences were widened to 34% to 40%, while the same job's command claims held the same leaves
# to 20% with a noise of 1%: their runs have processors of their own and run for seconds. So a file that is
# built is measured as a command claim's step is: its measurement holds BUILT_CPUS processors that no other
# measurement of the account runs on, every run of every arm is confined to them (performance_commands.
# processors, verification's ``_cpus``; a build is not: it has the batch's processors), and a workload is called
# so often in a run that its timed calls take about BUILT_SAMPLE_SECONDS. Measured on that project with the
# job's own files, on a node other jobs loaded (twelve workloads each way): 0.2 s and no processor of its own,
# the noise 5.7% in the middle and 23.9% at most, two allowed differences widened; 0.5 s on a processor of its
# own, 1.0% and 4.2%, none widened; either of the two alone, 1.4% to 1.6% and 2.4% to 2.9%. The two builds'
# medians were 0.3% apart: what varies is a build's own time from round to round.
#
# A run is confined only where this process's processors were allotted to it (_allotted: fewer than the
# machine has: a scheduler's allocation, a cpuset). On a machine whose every processor is open to every
# process, a run that is confined to one cannot leave it when another process is put there, and the same
# measurement read up to 52% noise where the scheduler's own placing read 7%: there the sample is the longer
# one and the runs are placed as they always were.
BUILT_SAMPLE_SECONDS = 0.5
BUILT_CPUS = 1
# Where a leaf is slowed by how the compiler is asked to build its files (C/C++), the slowed arm is a build of
# another kind again, and a file the workload never enters, compiled without optimisation, moved a workload by
# 26% (the same project), which is more than a candidate is allowed. A leaf's own workloads read 125% to 1042%
# there. So such a workload measures its leaf only where the slowed build is slower than the better build of
# the original by SLOWED_BUILD_PERCENT at least, and by twice the allowed difference and what the two builds
# of the original differ by, where that is more (benchmark_generators.Compiled.needed).
SLOWED_BUILD_PERCENT = 50
# The marks of a slowdown by statement (Go, Rust) cost at every call into the leaf's files, at a factor of zero
# too: a marked program takes M times the plain one's time (measured: 3 to 8 for a Go package, 36 to 80 for two
# Rust crates; a workload of tiny calls has no bound). What a comparison later runs is the plain program, so a
# contract is calibrated on the plain original, as every contract is: whether a call is short enough, how often
# a function is called in a run, what one call takes. The arms of the trial carry the marks, and are calibrated
# by one run of their own (_time_file): it may take MARKED_RUN_TIMES the plain run's time, and a marked call
# MARKED_CALL_SECONDS, beyond which a trial of the workload would not end in a design step's time.
MARKED_RUN_TIMES = 200
MARKED_CALL_SECONDS = 60.0
ARMS = ("original", "original_again", "candidate")
DEVICES = ("cpu", "gpu")         # what a claim's workload runs on; a file holds functions of one device
NOT_DECLARED = "not_declared"    # a comparison's status, and a job's: the project declares no performance
# A comparison's ``behavior`` where it measured the command claims alone, for a candidate whose behavior
# comparison showed no failure and left gaps: what it measured is not the performance of verified behavior.
# Such a record is information. Its status is ``inconclusive`` (compare), so nothing reads it as passed or failed.
UNVERIFIED = "not_fully_verified"
# Why a claim is not measured: every code a contract may give, in three classes (reason_class).
# NOT_APPLICABLE: there is nothing of the claim to measure in this job. Its capability is not in the edition,
# or the job keeps that capability's code and everything it depends on as the original's, so no rewrite could
# have made it slower.
NOT_APPLICABLE = ("capability_not_selected", "kept_as_original")
# CANNOT_MEASURE: the job has no way to measure a claim on this capability. The plan alone shows most of
# these (leaf_test_design.performance_targets), and then the review's receipt says so before a job is
# submitted; a trial may find one from the tree after that. The class is the reason's. Whether a claim was
# said to be unmeasurable before the job was submitted is another question, which its row answers (its way
# "none": the plan's answer, kept with the job), and only that makes it one that was owed no measurement
# (performance_evidence.unsettled). The last code is what every such leaf was called before a leaf was
# asked for its language: a trial and a contract frozen then still say it.
CANNOT_MEASURE = ("language_without_designed_benchmark", "no_exclusive_source", "no_build_shell",
                  "no_own_compile_unit", "no_node_test_runner", "no_exclusive_python_source",
                  # A trial's finding: the original with the leaf slowed gives no program (a leaf that links only
                  # as the project builds it), so no workload can be shown to measure the leaf.
                  "slowed_build_failed")
# Every other code says of a claim that it should have been measured and was not: what its capability is in
# the plan (the next four; ``capability_questioned``: the capability the claim names would excuse it, and the
# claim's own source file belongs to, or imports, code of another capability that an author writes), what the
# design left (the five after them), a trial's own reasons for the claim's benchmark, and a build of the
# original that failed where a benchmark is built.
NOT_MEASURED = (
    *NOT_APPLICABLE, *CANNOT_MEASURE,
    "internal_capability", "exempted", "capability_groups_others", "capability_questioned", "no_gpu_available",
    "designer_declined", "no_accepted_file", "beyond_max_benchmarks", "design_not_run", "trial_unavailable",
    "fails_on_original", "too_slow", "not_reported", "no_function_bodies", "fails_when_slowed",
    "slowed_run_stopped", "original_failed", "checks_modified_inputs", "runtime_audit", "budget_exhausted",
    "export_unavailable", "symlink_escapes_export", "frozen_tree_mismatch", "symlinked_source",
    "slowdown_not_detected", "too_noisy", "build_failed_on_original",
    # A benchmark file's run on the original was ended for a limit of a step (verification.limited: the
    # processes it started, the memory they held).
    "over_limit",
    # A benchmark of a leaf whose slowdown counts its calls (Go, Rust) made none into the leaf's own files.
    "leaf_not_entered",
    # Of a claim that names a command claim (its ``command``): that command was not measured on the original
    # when the contract was frozen, or was and none of its numbers is a criterion. The command's own row says why.
    "command_not_measured", "command_without_criterion")
REASON_CLASSES = ("not_applicable", "cannot_measure", "not_measured")
# How a claim is measured (a contract's and a record's ``way``): by a benchmark file a test designer writes for
# its capability, by a command claim of the manifest that it names, or not at all: the plan showed, before any
# designer ran, why it cannot be (its ``reason``).
WAYS = ("designed", "command", "none")
_WORST = ("error", "timed_out", "slower", "inconclusive", "passed")  # a claim's outcome: the first its criteria show
UNAVAILABLE = "export_unavailable"  # why nothing was measured: an arm could not be exported (the knockout's word)
# Why a run of an arm gave no times, by what its process ended as.
_UNUSABLE = {"timed_out": "timed_out", "runtime_violation": "runtime_audit", "runtime_audit_failed": "runtime_audit"}


def reason_class(reason):
    """The class of ``reason``, a code that says why a claim or a leaf is not measured (REASON_CLASSES):
    "not_applicable" (nothing of it is to be measured in this job), "cannot_measure" (the job has no way
    to, and its plan shows that before it is submitted), else "not_measured": it should have been
    measured and was not, which is also what an unknown code and no code say."""
    return (REASON_CLASSES[0] if reason in NOT_APPLICABLE else REASON_CLASSES[1] if reason in CANNOT_MEASURE
            else REASON_CLASSES[2])


def normalize(value):
    """An owner's ``performance`` setting, checked: None when it is off (None, False, "off", or an
    object whose ``enabled`` is false), else the complete settings: True, "on", or an object that
    names any of them (an object without ``enabled`` is on).

        {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2,
         "scope": "declared",      # what is measured: what the project itself declares (``claims``); or
                                   # "leaves": every selected leaf a benchmark can be designed for
         "max_benchmarks": 20,     # 1..200: timed benchmark functions a job accepts under scope "declared"
         "max_claims": 10,         # 1..max_benchmarks: claims the list may hold (the smaller of 10 and
                                   # max_benchmarks unless the owner names it)
         "claims": [...]}          # the project's performance claims (performance_claims.listed), [] when
                                   # it declares none, and never more of them than max_claims; under
                                   # scope "leaves" they are checked for their shape and not kept

    The result is what a job's configuration keeps, and only for a job that has it on. Whether the
    repository holds what a claim quotes is checked where the reviewed commit is known
    (performance_claims.require, when a review starts)."""
    if value is None or value is False or value == "off":
        return None
    if value is True or value == "on":
        value = {}
    if not isinstance(value, dict) or set(value) - {"enabled", *_DEFAULTS, "scope", "max_benchmarks", "max_claims",
                                                    "claims"}:
        raise ValueError('performance is true, false, "on", "off" or {enabled, tolerance_percent, repetitions, '
                         "max_repairs, scope, max_benchmarks, max_claims, claims}")
    if "enabled" in value and not isinstance(value["enabled"], bool):
        raise ValueError("performance enabled must be true or false")
    settings = {}
    for name, default in _DEFAULTS.items():
        chosen, (least, most) = value.get(name, default), _RANGES[name]
        whole = name != "tolerance_percent"
        if isinstance(chosen, bool) or not isinstance(chosen, int if whole else (int, float)) \
                or not least <= chosen <= most:  # a NaN is in no range
            raise ValueError(f"performance {name} must be {'an integer' if whole else 'a number'} "
                             f"from {least} to {most}")
        settings[name] = chosen
    chosen = value.get("scope", SCOPES[0])
    if not isinstance(chosen, str) or chosen not in SCOPES:
        raise ValueError('performance scope must be "declared" or "leaves"')
    most = value.get("max_benchmarks", MAX_BENCHMARKS)
    if type(most) is not int or not 1 <= most <= MOST_BENCHMARKS:
        raise ValueError(f"performance max_benchmarks must be an integer from 1 to {MOST_BENCHMARKS}")
    held = value.get("max_claims", min(MAX_CLAIMS, most))
    if type(held) is not int or not 1 <= held <= most:
        raise ValueError(f"performance max_claims must be an integer from 1 to max_benchmarks ({most})")
    from .performance_claims import listed
    declared = listed(value.get("claims", []))
    if chosen == SCOPES[0] and value.get("enabled", True) and len(declared) > held:
        # A claim is one workload of the project. A list longer than a handful has a claim for each place
        # that times an operation, or for each task of a suite, or lists code that is no benchmark of the
        # project's: what the claims step of the run skill says to merge and to leave out. A setting that
        # is off is not held to it: nothing is measured.
        raise ValueError(
            f"performance claims: {len(declared)} claims are more than max_claims ({held}). A claim is one workload "
            "of the project, not one place that times it: put the places that time one operation into one claim, "
            "a statement into the claim of the benchmark task that measures it and, where the project's benchmark "
            "code has more than five tasks, write one claim for each capability it measures; leave out what is no "
            f"benchmark of the project's own. A higher max_claims (at most max_benchmarks, {most}) is for a user "
            "who asked for more claims than that")
    settings.update(scope=chosen, max_benchmarks=most, max_claims=held, claims=declared if chosen == SCOPES[0] else [])
    return settings if value.get("enabled", True) else None


def enabled(config):
    """Whether the job with this configuration has performance acceptance on."""
    return isinstance((config or {}).get("performance"), dict)


def settings(config):
    """The job's performance settings as its configuration keeps them (normalize), or None for a
    job that has it off. A copy: the job's configuration is not what a reader changes. A job that
    was submitted before a setting had a scope keeps the three numbers alone (see ``scope``)."""
    return copy.deepcopy(config["performance"]) if enabled(config) else None


def scope(config):
    """What the job measures: "declared" (what the project itself declares: ``claims``), "leaves"
    (every selected leaf a benchmark can be designed for), or None for a job that has performance
    acceptance off. A job whose configuration names no scope was submitted before there was one,
    when every job measured its leaves: "leaves"."""
    return config["performance"].get("scope", SCOPES[1]) if enabled(config) else None


def claims(config):
    """The project's performance claims the job holds (performance_claims), as its configuration
    keeps them: [] where the project declares none, under scope "leaves", and for a job that has
    performance acceptance off. A copy."""
    return copy.deepcopy(config["performance"].get("claims") or []) if scope(config) == SCOPES[0] else []


def commands(config):
    """The command claims the job measures (performance_commands): the ones its manifest declares,
    [] where it declares none and for a job that has performance acceptance off. They are under
    every scope: the project's own benchmark command needs no designer and no leaf."""
    from . import performance_commands
    return copy.deepcopy(performance_commands.declared(config.get("manifest"))) if enabled(config) else []


def undeclared(config):
    """Whether the job has performance acceptance on for a project that declares no performance:
    scope "declared", no claim, and no command claim in its manifest. Nothing is held then: the job
    designs no performance file, no comparison measures anything, and its result says
    ``not_declared``, which is neither passed nor a gap. (A job whose claims all turn out not
    measurable is another case: the project declares performance and the job could not hold it,
    which is the gap it always was.)"""
    return scope(config) == "declared" and not claims(config) and not commands(config)


def held(config):
    """Whether the job holds its candidates to the original's performance: it has performance
    acceptance on and its project declares performance (see ``undeclared``). What an author and a
    controller are told about performance, the tool that measures and every step that asks for a
    measurement are for such a job alone: a job whose project declares nothing reads to its agents
    as one without performance acceptance, and only its result says why nothing was held."""
    return enabled(config) and not undeclared(config)


def told(config):
    """What the job's authors are told of timing: None where nothing is said, else {"designed": whether a
    benchmark that a designer wrote is a criterion, "commands": [{"id", "numbers": [{"name",
    "direction"}]}]: the numbers of the project's own benchmark commands that are criteria}.

    An author is told that its implementation is timed only where the job's frozen contract holds
    a criterion: a job whose owner listed claims of which none can be measured tells its authors
    nothing, since nothing will be held against them. Nothing is said either by a job that has
    performance acceptance off, by one whose project declares none (``held``), or where the
    contract cannot be read (nothing is measured against it).

    The draft job of a pair freezes no contract: its authors write the first implementation of
    its main job, so its main job's contract is read. Where that is not written yet (the two jobs
    start together), or its design has not ended, the job says what it always said wherever
    something can still become a criterion (``_measurable``, by the job's plan), and nothing
    where the plan already shows that nothing can."""
    if not held(config):
        return None
    from . import pair
    owner = pair.partner(config) if pair.role(config) == "draft" else None
    directory = owner["job_dir"] if owner else config.get("job_dir")
    try:
        frozen = contract(directory) if directory is not None else None
    except (OSError, ValueError):
        return None
    if frozen is None or undesigned(frozen):
        return {"designed": True, "commands": []} if _measurable(config) else None
    # A command's id and its numbers' names go into the prompt as the contract has them: the manifest's check gave
    # them their form (performance_commands: an id of small letters, digits and dashes, a name of small letters,
    # digits and underscores), and ``contract`` read the file whole.
    numbers = [{"id": row["id"], "numbers": [{"name": number["name"], "direction": number["direction"]}
                                             for number in row["numbers"] if number["criterion"]]}
               for row in frozen.get("commands") or []]
    numbers = [row for row in numbers if row["numbers"]]
    if isinstance(frozen.get("files"), list):
        designed = any(case.get("criterion") is True for item in frozen["files"] for case in item.get("cases") or [])
    else:
        # A contract that lists no file says how many criteria it has in its summary, which is what a
        # controller's context goes by (performance_evidence.controller_context): those beyond the commands' numbers.
        # (``contract`` refuses a file without ``files``, so only a stand-in a test hands over comes this way.)
        counted = (frozen.get("summary") or {}).get("criteria")
        designed = type(counted) is int and counted > sum(len(row["numbers"]) for row in numbers)
    return {"designed": designed, "commands": numbers} if designed or numbers else None


def _measurable(config):
    """Whether, by the job's plan, something of what the job measures can still become a criterion: a
    command claim of its manifest, a claim that a designer or a command measures
    (performance_claims.review_ways), under scope "leaves" a leaf that gets performance files
    (leaf_test_design.performance_targets). True where the job's plan cannot be read: nothing shows
    that nothing can."""
    if commands(config):
        return True
    try:
        plan = json.loads((Path(config["job_dir"]) / "plan.json").read_text(encoding="utf-8"))
        if scope(config) == SCOPES[0]:
            from .performance_claims import review_ways
            return any(row["way"] != WAYS[2] for row in review_ways(config, plan))
        from .leaf_test_design import performance_targets
        return bool(performance_targets(plan, config.get("check_validation") or {})[0])
    except (OSError, ValueError, KeyError, TypeError):
        return True


def measures(config):
    """Whether the job itself measures its candidates against the original: it holds them to the
    original's performance (``held``) and is not the draft job of a pair. A draft job keeps its
    owner's setting, which its authors' policy reads (they write the first implementation of a job
    that will be held to it), and it freezes no performance contract: only its main job designs
    benchmarks and measures. So nothing of a measurement is a draft job's to read or to wait for.
    Its controller's context has no performance of a candidate or of a repair, its advice misses no
    comparison and it has no gap of one, as in a job without the option."""
    from . import pair
    return held(config) and pair.role(config) != "draft"


def numbers(settings):
    """The three numbers of a job's performance ``settings`` (the tolerance, the rounds, the
    repairs): what a measurement is given and what a contract keeps as its settings. The claims
    and the scope of the setting are kept where they belong, not with every batch."""
    return {key: settings[key] for key in ("tolerance_percent", "repetitions", "max_repairs")}


def benchmark_check(template, launch, name, leaf, path, device=None, compiled=None):
    """The check of one benchmark file: the owner's template's environment, limits and audit, the
    file as the only thing the command names (``launch`` is what starts the interpreter, see
    leaf_test_design.scenario_launch), compared by exit. It is run by nanolize's benchmark runner
    (command) and is never a check of a manifest; ``leaf`` is the file's capability, kept by the
    caller with the file.

    ``device`` is the device of the claims the file measures (scope "declared"; None under
    "leaves", where the check is the template's in this too). A file of device "gpu" declares one
    GPU, whatever the template says and however many the project's own statement names: its batch
    asks the scheduler for exactly one (check_executor reads the checks of a batch). A file of
    device "cpu" declares no GPU of its own: the command for one designed test file, which the
    template is, can declare none (leaf_test_validity.validate_policy; a template taken from a
    retained check keeps its command, environment and time limit alone). What its batch asks the
    scheduler for is the executor's rule for a measurement of processor files, and it may run in
    an allocation that holds GPUs. What keeps a workload of the processor off a GPU is its
    environment: the devices are hidden from its process (HIDDEN_DEVICES), whatever the
    allocation holds and whatever the template's own environment says of them.

    ``compiled`` ({"language", "shell"}; None for a file the one command starts): the file is of a
    compiled language, and its check is the toolkit's command for a benchmark file of that language
    with the leaf's build shell (nanolize.compiled.command: words alone, nothing of a machine in
    them). ``template`` is then the command for one designed test file of that language, of which
    the check keeps the environment (the toolchain's) and the time limit of a run; it has no audit
    of where Python modules come from, and nothing starts an interpreter (``launch`` is not read)."""
    if compiled is not None:
        from . import compiled as toolkit
        check = {key: copy.deepcopy(value) for key, value in (template or {}).items() if key in ("env", "timeout")}
        if device == "cpu":
            check["env"] = {**check.get("env", {}), **HIDDEN_DEVICES}
        return {**check, "name": name, "argv": toolkit.command(compiled["language"], "benchmark", compiled["shell"],
                                                               [path], REPORT),
                "inputs": [path], "compare": "exit", **({"gpus": 1} if device == "gpu" else {})}
    check = {key: copy.deepcopy(value) for key, value in template.items()
             if key != "argv" and (device != "gpu" or key != "gpus")}
    if device == "cpu":
        check["env"] = {**check.get("env", {}), **HIDDEN_DEVICES}
    return {**check, "name": name, "argv": [*launch, path], "inputs": sorted({*template.get("inputs", []), path}),
            "compare": "exit", **({"gpus": 1} if device == "gpu" else {})}


# The environment of a benchmark of device "cpu": no CUDA device is visible to its process.
HIDDEN_DEVICES = {"CUDA_VISIBLE_DEVICES": ""}


def command(check, report, options):
    """The command of one run of a benchmark file: the check's own up to the file, then nanolize's
    runner as the program, the file, where the runner writes its report and the runner's options
    (benchmark_runner: ``calls`` by function, ``only`` the functions to run, the limits).

    Of a compiled language's file: the words of its check again, with the options the toolkit's
    programs take of the runner's (``calls``, ``only``, ``sample_seconds``, ``max_call_seconds``; a
    compiled workload on a GPU waits for its device itself, so ``device`` is not among them). The
    report stays the word the check stores: the toolkit takes no path of a machine in a command. The
    verifier builds for those words and runs the program with this run's report in the word's place,
    which the run's check names (``_benchmark_report``: benchmark_generators, verification)."""
    if core.is_compiled(check):
        from . import compiled
        said = compiled.parse_command(check["argv"])
        return compiled.command(said["language"], said["kind"], said["shell"], said["files"], said["report"],
                                calls=options.get("calls"), only=options.get("only"),
                                sample_seconds=options.get("sample_seconds"),
                                max_call_seconds=options.get("max_call_seconds"),
                                jobs=said["options"].get("jobs"), timeout=said["options"].get("timeout"))
    source = Path(benchmark_runner.__file__).read_text(encoding="utf-8")
    return [*check["argv"][:-1], "-c", source, check["argv"][-1], str(report), json.dumps(options, sort_keys=True)]


def read(path):
    """What a benchmark runner's report says: {"loaded", "complete", "error", "cases": {function:
    case}}. The process under test wrote it, so its shape is checked field by field and a report
    that is anything else says nothing (not loaded, no case)."""
    nothing = {"loaded": False, "complete": False, "error": None, "cases": {}}
    try:
        if Path(path).stat().st_size > MAX_REPORT_BYTES:
            return nothing
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return nothing
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("cases"), list):
        return nothing
    cases = {}
    for case in value["cases"]:
        if not _case(case) or case["name"] in cases:
            return nothing
        cases[case["name"]] = case
    error = value.get("error")
    if error is not None and not _error(error):
        return nothing
    return {"loaded": value.get("loaded") is True, "complete": value.get("complete") is True, "error": error,
            "cases": cases}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _error(value):
    return isinstance(value, dict) and set(value) == {"type", "importing"} and isinstance(value["type"], str) \
        and len(value["type"]) <= 200 and isinstance(value["importing"], bool)


def _case(case):
    """Whether ``case`` is one function's record as benchmark_runner writes it."""
    if not isinstance(case, dict) or not isinstance(case.get("name"), str) \
            or not case["name"].startswith(benchmark_runner.PREFIX) or len(case["name"]) > 200:
        return False
    rest = {key: value for key, value in case.items() if key != "name"}
    if set(rest) == {"error"}:
        return _error(rest["error"])
    if set(rest) == {"too_slow"}:
        return _number(rest["too_slow"])
    return (set(rest) == {"calls", "seconds", "processor_seconds", "first_seconds"} and type(rest["calls"]) is int
            and 1 <= rest["calls"] <= benchmark_runner.MAX_CALLS
            and all(isinstance(rest[key], list) and len(rest[key]) == rest["calls"] and all(_number(item) for item in rest[key])
                    for key in ("seconds", "processor_seconds"))
            and _number(rest["first_seconds"]))


# The statistic: what one measurement says about one function.

def statistic(rounds, tolerance, builds=False):
    """What the ``rounds`` of one measurement say about one function. Each round is the function's
    time in the three arms, (original, original again, candidate), each the median of the timed
    calls of one run.

    ``builds``: each arm is a build of its own (a file of a compiled language). The two arms of the
    original are then read with the better build first, whichever was built first: the one whose
    median over the rounds is the smaller (performance_commands.better_build, the rule of a built
    command claim). Everything below is said of the rounds in that order, so the judged arm is held
    against the better build and the noise is what the other differs from it by. ``held_against``
    names that arm (``original`` or ``original_again``), ``builds_percent`` says by how much the
    other build's median is worse, and ``tolerance_percent`` the tolerance the file was held to.

    ``noise_percent``: the largest difference the original showed against itself in a round, or
    the most that one arm's time differed between two rounds, whichever is larger. (The second
    sees what the first can miss with few rounds: both runs of the original held up alike while
    the candidate's were not, or the other way round, which would read as a steady measurement of
    code that got faster or slower.) ``ratio``: the median over the rounds of candidate against
    original, and ``slower_percent`` the same as a percentage above the original.
    ``allowed_percent``: ``tolerance`` (the owner's percentage), or WIDEN times the noise, rounded
    up, where the noise is larger (``widened``).

    One case is read before the noise is. Where the two runs of the original are steady (what they
    differ by in a round, and each one's own variation between rounds, within ``tolerance``) and the
    candidate is slower than ``tolerance`` allows in every round, it is slower, however much its
    own time varies from round to round: the noise is then the originals' alone, and
    ``every_round`` says so. A candidate that is slower by a varying amount would otherwise read
    as a machine that is not steady, and get a wider allowance for it, or the other clock."""
    built = {}
    if builds:
        from . import performance_commands
        first, again = (max(statistics.median(arm), 1e-12) for arm in list(zip(*rounds))[:2])
        held, _, apart = performance_commands.better_build(first, again, "lower")
        if held == "original_again":
            rounds = [(again, first, candidate) for first, again, candidate in rounds]
        built = {"held_against": held, "builds_percent": apart, "tolerance_percent": tolerance}
    between = max(abs(again / max(first, 1e-12) - 1) for first, again, _ in rounds)
    own = [max(arm) / max(min(arm), 1e-12) - 1 for arm in zip(*rounds)]
    ratios = [candidate / max(first, 1e-12) for first, _, candidate in rounds]
    ratio, originals = statistics.median(ratios), 100 * max(between, own[0], own[1])
    every = originals <= tolerance and min(ratios) > 1 + tolerance / 100
    noise = originals if every else 100 * max(between, *own)
    allowed = tolerance if noise <= tolerance else math.ceil(WIDEN * noise)
    # "+ 0.0": a ratio a hair under one is 0.0% slower, not -0.0%.
    return {"ratio": round(ratio, 4), "slower_percent": round(100 * (ratio - 1), 1) + 0.0, "noise_percent": round(noise, 1),
            "allowed_percent": allowed, "widened": allowed > tolerance, "rounds": len(rounds),
            **({"every_round": True} if every else {}), **built}


def decided(wall, processor, tolerance, wall_only=False, builds=False):
    """The statistic of one function in one measurement, from its rounds on the two clocks (each as
    ``statistic`` takes them): the seconds that passed, unless their noise exceeds ``tolerance`` and
    the processor time's is smaller; then the processor time's. The noise of a clock on which the
    originals are steady and the candidate is slower in every round is the originals' alone
    (statistic), so a candidate that waits longer, by a varying amount, does not make the seconds
    count as unsteady and is held to its waiting. ``clock`` says which clock it is (``wall`` or
    ``processor``), and ``clocks`` keeps what each showed (ratio and noise), so that a record tells
    a machine that was busy from a workload that waits.

    ``wall_only``: the function's workload runs on a GPU. The seconds that passed decide then,
    whatever their noise: the work the device does is no processor time of the process, so the
    other clock would time the part of the workload that only feeds the device.

    ``builds``: statistic's, for a file whose arms are builds. Each clock says for itself which
    build of the original is the better one on it."""
    both = {"wall": statistic(wall, tolerance, builds), "processor": statistic(processor, tolerance, builds)}
    clock = "processor" if not wall_only and both["wall"]["noise_percent"] > tolerance \
        and both["processor"]["noise_percent"] < both["wall"]["noise_percent"] else "wall"
    return {**{key: value for key, value in both[clock].items() if key != "every_round"}, "clock": clock,
            "clocks": {name: {"ratio": found["ratio"], "noise_percent": found["noise_percent"]} for name, found in both.items()}}


def within(found):
    """How a statistic reads against its own allowed difference: ``passed`` (not slower than
    allowed), ``over`` (slower), or ``too_noisy`` (the noise widened the allowed difference beyond
    MAX_ALLOWED_PERCENT: the measurement decides nothing about this function). The owner's own
    tolerance is never too wide to decide by."""
    if found["widened"] and found["allowed_percent"] > MAX_ALLOWED_PERCENT:
        return "too_noisy"
    return "passed" if found["slower_percent"] <= found["allowed_percent"] else "over"


def settled(wall, processor, tolerance, wall_only=False, builds=False):
    """Whether the rounds so far already show a function well within its limit: on the clock that
    decides (``wall_only``: decided's), every round's candidate is less than half the allowed
    difference slower than its original (``builds``: than the build of the original it is held
    against, statistic's). Such a function needs no further round."""
    found = decided(wall, processor, tolerance, wall_only, builds)
    rounds, allowed = (wall if found["clock"] == "wall" else processor), found["allowed_percent"]
    held = 1 if found.get("held_against") == "original_again" else 0
    return within(found) != "too_noisy" and all(
        turn[2] / max(turn[held], 1e-12) < 1 + allowed / 200 for turn in rounds)


def judged(first, second=None):
    """The outcome of a criterion from its measurement and, where one ran, the confirming one:
    (status, the statistic that is reported, whether it was confirmed or None). A function is
    ``slower`` only when both measurements say so, and then the smaller of the two ratios is the one
    reported. Otherwise the measurement that cleared it is reported: the one in which it was within
    its limit (``passed``), or else the one whose noise decides nothing (``inconclusive``)."""
    if second is None:
        state = within(first)
        return {"passed": "passed", "over": "slower", "too_noisy": "inconclusive"}[state], first, None
    both = [(within(found), found) for found in (first, second)]
    if all(state == "over" for state, _ in both):
        return "slower", min((found for _, found in both), key=lambda found: found["ratio"]), True
    cleared = [found for state, found in both if state == "passed"]
    if cleared:
        return "passed", min(cleared, key=lambda found: found["ratio"]), False
    return "inconclusive", next(found for state, found in both if state == "too_noisy"), False


def slowdown_factor(settings):
    """By how much a leaf is slowed at freeze: its functions take this much longer again. Twice as
    long (SLOWDOWN_FACTOR); where the owner's tolerance is so wide that twice as long would lie
    within it or near it, twice the tolerance, so that a benchmark is a criterion when it notices a
    slowdown of twice what the owner allows. (With one factor for every tolerance, no benchmark
    could be a criterion from a tolerance of about 100% on.)"""
    return max(SLOWDOWN_FACTOR, 2 * settings["tolerance_percent"] / 100)


# One file, measured.

def _run(tree, check, options, limit):
    """One run of a benchmark file in ``tree``, as any check's (sandbox, limits, runtime audit):
    the check's result and what the runner reported. Whose tree it is stands on ``check``
    (check_executor.TREE, from the measurement), for the record of a run that is started a second
    time: a candidate that stops its own measurement is then seen as the candidate's."""
    from . import confinement
    with tempfile.TemporaryDirectory(prefix="nanolize-benchmark-", dir=confinement.scratch()) as directory:
        report = Path(directory) / "times.json"
        from . import check_executor
        # A benchmark file's run is what another job's kill by name hits first (the project's own benchmark
        # file runs in both jobs of a local pair): one that ended so is started once more, as a check's is.
        from . import benchmark_generators
        row = benchmark_generators.for_check(check)
        with row.around(tree, check):  # what the file's generator has in the tree for one run (its runner's own file)
            result = check_executor.twice_if_stopped(
                {**check, **row.run(check, report, options), "timeout": max(1.0, limit),
                 "_writable": [*check.get("_writable", []), directory]},
                lambda again: core._run_check_once(Path(tree), again), gate="performance")
        if options.get("counts"):
            # What the leaf's slowdown counted in this run (a generator that keeps counts; None otherwise),
            # read while the run's directory is there.
            result = {**result, "counted": row.counted(check, report)}
        return result, read(report)


def _candidate_limit(check, original_seconds):
    """What a run may take on the judged arm: three times the original's run and ten seconds, the
    rule of a candidate's check (verification.candidate_timeouts), and never less than ten."""
    if original_seconds is None:
        return check["timeout"]
    return min(core.MAX_CANDIDATE_TIMEOUT, 3 * original_seconds + 10)


def _time_file(arms, check, functions, calls, settings, deadline, limit, calibrate, decisive, confirm, slowed=None,
               device=None, marks=None):
    """Measure one benchmark file: {"reason", "run_seconds", "cases": {function: found}}.

    ``arms`` are the three trees by name (ARMS). ``functions`` are the ones asked for, in order;
    ``calls`` how often each is called in a run ({} with ``calibrate``: one run on the original
    fixes them first, and says which functions are no benchmark at all). ``limit`` is what one run
    on the original may take, ``deadline`` the end of the batch (monotonic). ``decisive`` names the
    functions whose outcome counts: with ``confirm``, each of them that a measurement finds slower
    than allowed is measured a second time. ``slowed``: the factor by which the judged arm is the
    original slowed on purpose (a trial), else None; such an arm is no candidate, and its run may
    take that much longer. ``device`` "gpu": the file's workloads run on a GPU, so every run's runner
    waits for the device around its timed calls and the seconds that pass decide alone (decided).

    A function's ``found`` has ``status``: ``measured`` (with ``calls``, ``first``, a statistic
    with its clock, and ``second`` when a confirming measurement ran; each statistic carries its
    ``seconds`` by arm, the seconds that passed whatever clock decided, and its ``samples`` by arm,
    each round's time on the clock that decided), or why it has no statistic:
    ``fails_on_original``, ``too_slow``, ``not_reported`` (calibration); ``error`` (it raised on the
    judged arm in some round, or that arm's process ended in it: ``error_type``), ``timed_out``
    (that arm's run was stopped in it), ``original_failed`` (the same on an original arm),
    ``runtime_audit``.

    A run that ends before it has called every function (stopped at its limit, or its process
    ended) names the function it ended in: the first one its report lacks. That function alone is
    what the run's end says of (``timed_out``, ``error``, ``original_failed``), and the file is
    measured again without it, so that a function that hangs decides nothing about the ones behind
    it, and none is judged from the rounds that happened to be over. One run that was stopped at
    its limit says that only when a second one is: a machine that holds processes up stops a run
    of equal code now and then, so the same functions are measured once more first, and the
    function is set aside when a run is stopped in it again. A measurement that the batch's
    time cuts short says nothing about the file: its ``reason`` is ``budget_exhausted`` and it has
    no case, so that it is measured again where there is time.

    A file of a compiled language (its check is the toolkit's command) is built against an arm
    before that arm's first run, by the verifier and outside the run's time and limit
    (verification's compiled checks); the batch's end ends a build too. A build that gives no
    program is no run that failed: on the original, the file's ``reason`` is
    ``build_failed_on_original`` (``build``: the status and the compiler's places, for whoever wrote
    the file), ``trial_unavailable`` where the toolchain is not there, or ``over_limit`` where a
    program of the build was ended for a limit of a step (``limit``, with ``step`` "build"). On the
    judged arm every function asked for has ``error`` with ``error_type`` ``build_failed`` or
    ``build_timed_out`` (a candidate that does not build passes no criterion; ``build_told`` is what
    its author may be told of the compiler's places, _author_told). Where no program is no doing of
    that arm's code, the function is undecided instead, as it is for an arm of the original:
    ``toolchain_unavailable`` (the toolchain was not there for that arm's build), ``over_limit`` (a
    program of the build was ended for a limit), and, in a trial, ``slowed_build_failed`` (the
    original with the leaf slowed gives no program: ``build`` has the places). In a trial
    the judged arm is the original with the leaf's own files slowed by its toolkit (_measure_here,
    which names them on the check: ``_units``): its runs may take UNOPTIMISED_TIMES as long, and
    where its build slowed none of them (the result's ``build`` says which it did), nothing of the
    leaf was slowed and every function says ``no_own_compile_unit``: a time measured there would be
    the original's a third time, which shows nothing.

    A run is a step under limits (verification.limited). One that was ended for a limit (the
    processes it started, the memory they held) is no run that gave no report: on the original at
    calibration the file's ``reason`` is ``over_limit`` (``limit``: which, with what was allowed
    and seen); in a measurement no function of the file ran to its end there, so each says
    ``original_failed`` (an original arm) or ``over_limit`` with the ``limit`` (the judged arm,
    undecided there too: a limit of the step decides nothing of the code, on whichever arm it ended
    a run, so no criterion fails for it and none passes).

    A file whose arms are builds (the generator's ``builds``) is judged with the better build of the
    original first (statistic), and held to the generator's ``tolerance``: the owner's, and never
    under the floor of such a file. In a trial of a language whose slowed arm is a build of another
    kind, a function's statistic also says from how much slower on the workload counts as one that
    measures its leaf (``needed_percent``: the generator's ``needed``).

    Where the slowdown of a trial's judged arm counts its calls (a Go or Rust file: the generator's
    ``counts``), each function that was measured is run once more there alone, with the counts kept:
    one whose run made no call into the leaf's slowed files has ``entered`` False. That is decided,
    not measured: such a workload cannot be a criterion of the leaf, whatever its times said on a
    machine that others load. A run that says nothing (it failed, the batch's time ended, the
    program kept no counts, or what it builds before the workload called into the leaf) leaves the
    function as its times have it.

    ``marks`` (a trial whose arms carry a slowdown's marks, which cost at every call: the generator's
    ``trial_arms``; None for every other measurement): the calibration above runs on the original
    as it is, so the max-call rule, ``calls``, ``run_seconds`` and each function's
    ``original_seconds`` are the plain program's, which a comparison will run. Then the two arms of
    the original are marked (``marks.on()``), and one more run of the original, now marked, fixes
    the trial's own calls (``trial_calls``) and what a run of its arms may take: three times that
    run and ten seconds, as a candidate's is held against the original's. The file's answer has
    ``marked_seconds``, what that run took, also where the batch's time then ended, so that the
    next request for the file can ask a node for the marked arms' time. A function whose marked
    call takes longer than ``marks.max_call_seconds``, or a marked run that does not end in
    ``marks.run_times`` the plain run's time, is ``too_slow`` with ``marked`` true: a trial of it
    would not end, and its designer is told what the marks cost. One that fails only with the marks
    is ``original_failed``. The marks are taken off again when the file is done (``marks.off()``),
    so that the next file's calibration finds the original as it is."""
    answer = {"reason": None, "run_seconds": None, "cases": {}}
    calls, last = dict(calls), {"original": None}
    from . import benchmark_generators
    generator = benchmark_generators.for_check(check)  # what differs for the file's language (the native one: nothing)
    # The allowed difference the file is held to (the owner's; never under a floor where its arms are builds),
    # and whether its arms are builds, which the statistic then reads with the better one first.
    tolerance, builds = generator.tolerance(settings), generator.builds
    if generator.builds:
        check = {**check, "_until": deadline}  # a build ends where the batch ends
    gpu = device == "gpu"
    on_device = {"device": "gpu"} if gpu else {}  # the runner's option; a file of the processor is run as it always was

    def left():
        return deadline - time.monotonic()

    def every(names, status, **more):
        answer["cases"].update({name: {"status": status, **more} for name in names})

    def out_of_time():
        return {"reason": "budget_exhausted", "run_seconds": answer["run_seconds"], "cases": {},
                **({"marked_seconds": answer["marked_seconds"]} if "marked_seconds" in answer else {})}

    plain = {}  # function -> what one call took in the calibration run (the original as it is)

    if calibrate:
        if left() <= 0:
            return out_of_time()
        result, report = _run(arms["original"], check, {"calls": None, "sample_seconds": generator.sample_seconds,
                                                         "max_call_seconds": MAX_CALL_SECONDS, **on_device},
                              min(limit, left()))
        answer["run_seconds"] = result.get("duration_seconds")
        if result["status"] == "timed_out" and left() <= 0:
            return out_of_time()  # the batch's time ended in it: the file's own run was not too slow
        if core.build_outcome(result) is not None:
            over = _build_over(result)
            if over is not None:
                # A program of the build was ended for a limit of a step: no toolchain is missing, and no
                # compiler said anything of the file.
                answer["reason"], answer["limit"] = OVER_LIMIT, over
            else:
                answer["reason"] = ("trial_unavailable" if core.build_outcome(result) == "unavailable"
                                    else "build_failed_on_original")
                answer["build"] = _build_said(result)
            return answer
        if result["status"] == core.OVER_LIMIT:
            answer["reason"] = OVER_LIMIT
            if isinstance(result.get("limit"), dict):
                answer["limit"] = result["limit"]
            return answer
        if result["status"] in _UNUSABLE:
            answer["reason"] = "too_slow" if result["status"] == "timed_out" else _UNUSABLE[result["status"]]
            return answer
        if not report["loaded"]:
            answer["reason"] = "fails_on_original"
            if report["error"]:
                answer["error_type"] = report["error"]["type"]
            return answer
        for name in functions:
            case = report["cases"].get(name)
            if case is None:
                every([name], "not_reported")
            elif "error" in case:
                every([name], "fails_on_original", error_type=case["error"]["type"])
            elif "too_slow" in case:
                every([name], "too_slow", call_seconds=round(case["too_slow"], 3))
            else:
                calls[name] = case["calls"]
                if case.get("seconds"):
                    plain[name] = round(statistics.median(case["seconds"]), 9)
        last["original"] = result.get("duration_seconds")
    measured = [name for name in functions if name in calls]
    trial_calls = {}  # function -> its calls in a run of arms that carry marks (``marks``), where they differ
    bounds = {"original": limit}  # what a run of an arm of the original may take

    def marked_calibration():
        """One run of the original with the trial's marks on it: the calls and the limits of the trial's
        arms. Returns the answer where the file ends here (the batch's time), else None."""
        if left() <= 0:
            return out_of_time()
        allowed = min(core.MAX_CANDIDATE_TIMEOUT, marks.run_times * max(last["original"] or 0.0, 1.0) + 10)
        result, report = _run(arms["original"], check, {"calls": None, "only": list(measured),
                                                         "sample_seconds": generator.sample_seconds,
                                                         "max_call_seconds": marks.max_call_seconds, **on_device},
                              min(allowed, left()))
        if result["status"] == "timed_out" and left() <= 0:
            return out_of_time()
        if result["status"] == "timed_out" and core.build_outcome(result) is None:
            # (A build of the marked original that ran out of its own time ran no workload: it is told below.)
            for name in measured:  # the marked run did not end in its time: no trial of the file would
                every([name], "too_slow", calls=calls[name], marked=True)
            del measured[:]
            return None
        if core.build_outcome(result) is not None or result["status"] in _UNUSABLE or result["status"] == core.OVER_LIMIT \
                or not report["loaded"]:
            # The original ran as it is and does not with the marks: nothing is wrong with the file.
            for name in measured:
                every([name], "original_failed", calls=calls[name])
            del measured[:]
            return None
        for name in list(measured):
            case = report["cases"].get(name)
            if case is None or "error" in case:
                every([name], "original_failed", calls=calls[name])
                measured.remove(name)
            elif "too_slow" in case:
                every([name], "too_slow", calls=calls[name], call_seconds=round(case["too_slow"], 3), marked=True)
                measured.remove(name)
            else:
                trial_calls[name] = case["calls"]
        took = result.get("duration_seconds")
        if took is not None:
            answer["marked_seconds"] = took
            last["original"] = took
            bounds["original"] = min(core.MAX_CANDIDATE_TIMEOUT, max(limit, 3 * took + 10))
        return None

    def rest():
        """The measurement itself, of the functions that are left to measure."""
        def judged_limit():
            """What a run of the judged arm may take: a candidate's limit; for the original slowed on
            purpose, the limit of an original that takes the factor's share longer, and never less than
            an original's own."""
            if slowed is None:
                return _candidate_limit(check, last["original"])
            return generator.slowed_limit(check, bounds["original"], last["original"], slowed)

        def measurement(names):
            """One measurement of ``names``: up to ``repetitions`` rounds. Returns the complete rounds
            (each {arm: the cases its run reported}) and how it ended: None (every round),
            ``settled``, ``budget_exhausted``, ``runtime_audit``, (function, arm, the run's status,
            the report's error, whether the file loaded) for a run that ended before it had called
            every function, or, of a compiled file, (_NOT_BUILT, arm, why) for an arm whose build gave
            no program and (_NOT_SLOWED,) for a slowed arm whose build slowed nothing of the leaf."""
            options = {"calls": {name: trial_calls.get(name, calls[name]) for name in names}, "only": list(names), **on_device}
            rounds = []
            for number in range(settings["repetitions"]):
                turn, order = {}, ARMS[number % 3:] + ARMS[:number % 3]
                for arm in order:
                    if left() <= 0:
                        return rounds, "budget_exhausted"
                    from . import check_executor
                    result, report = _run(arms[arm], {**check, check_executor.TREE: "candidate" if arm == "candidate" else "original"},
                                          options, min(judged_limit() if arm == "candidate" else bounds["original"], left()))
                    if result["status"] == "timed_out" and left() <= 0:
                        return rounds, "budget_exhausted"
                    if core.build_outcome(result) is not None:
                        return rounds, (_NOT_BUILT, arm, core.build_outcome(result), result)
                    if slowed is not None and arm == "candidate" and not generator.evidence(check, result):
                        return rounds, (_NOT_SLOWED,)
                    if _UNUSABLE.get(result["status"]) == "runtime_audit":
                        return rounds, "runtime_audit"
                    if result["status"] == core.OVER_LIMIT:
                        # The step was ended for a limit: the file's whole run, whichever function was next.
                        return rounds, (names[0], arm, result["status"], {"type": OVER_LIMIT, "limit": result.get("limit")}, False)
                    if arm != "candidate" and result["status"] in {"passed", "failed"}:
                        last["original"] = result.get("duration_seconds")
                        if answer["run_seconds"] is None:
                            answer["run_seconds"] = last["original"]
                    absent = [name for name in names if name not in report["cases"]]
                    if absent:
                        return rounds, (absent[0], arm, result["status"], report["error"], report["loaded"])
                    turn[arm] = report["cases"]
                rounds.append(turn)
                times = [_times(rounds, name) for name in names]
                if number + 1 >= EARLY_ROUNDS and all(
                        len(wall) == number + 1 and settled(wall, processor, tolerance, gpu, builds)
                        for wall, processor in times):
                    return rounds, "settled"
            return rounds, None

        def set_aside(name, arm, status, error):
            """What a run's end says of the function it ended in."""
            if arm != "candidate":
                every([name], "original_failed", calls=calls[name])
            elif status == core.OVER_LIMIT:
                # The run was ended for a limit of a step. That decides nothing of the judged arm's code, as it
                # decides nothing on an arm of the original: no criterion fails for it, and none passes.
                limit = (error or {}).get("limit")
                every([name], OVER_LIMIT, calls=calls[name], **({"limit": limit} if isinstance(limit, dict) else {}))
            elif status == "timed_out":
                every([name], "timed_out", calls=calls[name])
            else:
                every([name], "error", calls=calls[name], error_type=(error or {}).get("type") or "not_reported")

        def measure(names, key):
            """Measure ``names`` and keep each one's statistic under ``key``; False when the batch's
            time ended first."""
            names, stopped = list(names), set()
            while names:
                rounds, ended = measurement(names)
                if ended == "budget_exhausted":
                    return False
                if ended == "runtime_audit":
                    for name in names:
                        every([name], "runtime_audit", calls=calls[name])
                    return True
                if isinstance(ended, tuple) and ended[0] is _NOT_SLOWED:
                    for name in names:
                        every([name], generator.no_unit, calls=calls[name])
                    return True
                if isinstance(ended, tuple) and ended[0] is _NOT_BUILT:
                    # No program of that arm: nothing of the file ran there, whichever function was next.
                    _, arm, outcome, result = ended
                    over = _build_over(result)
                    for name in names:
                        if arm != "candidate":
                            every([name], "original_failed", calls=calls[name])
                        elif over is not None:
                            # A program of the build was ended for a limit of a step: undecided, with which.
                            every([name], OVER_LIMIT, calls=calls[name], limit=over)
                        elif outcome == "unavailable":
                            # The toolchain is not there for this arm (a program of the build that could not be
                            # started under the node's load): nobody's failure, and no measurement.
                            every([name], NO_TOOLCHAIN, calls=calls[name])
                        elif slowed is not None:
                            # The original with the leaf slowed gives no program: the slowdown cannot be
                            # applied to this leaf, which is no fault of the file and nothing its designer
                            # can change (a leaf that links only as the project builds it).
                            every([name], SLOWED_NOT_BUILT, calls=calls[name], build=_build_said(result))
                        else:
                            every([name], "error", calls=calls[name], error_type=_BUILD_ERRORS[outcome],
                                  **_author_told(result))
                    return True
                if isinstance(ended, tuple):
                    name, arm, status, error, loaded = ended
                    if not loaded and status != "timed_out":
                        # The file did not load there: no function of it ran, and each says so.
                        for other in names:
                            set_aside(other, arm, status, error)
                        return True
                    if status == "timed_out" and name not in stopped:
                        # A run stopped at its limit, in seconds that pass on a machine that may have held
                        # it up: like a function that came out slower, it is believed only the second
                        # time. The same functions once more, from their first round.
                        stopped.add(name)
                        continue
                    set_aside(name, arm, status, error)
                    names.remove(name)
                    continue  # the others once more, without it
                for name in names:
                    raised = [(arm, turn[arm][name]["error"]["type"]) for turn in rounds for arm in ARMS
                              if "error" in turn[arm][name]]
                    if any(arm != "candidate" for arm, _ in raised):
                        every([name], "original_failed", calls=calls[name])
                    elif raised:  # in whatever round: a function that raises on the judged arm did not run
                        every([name], "error", calls=calls[name], error_type=raised[0][1])
                    elif not _times(rounds, name)[0]:
                        # No round has its time in every arm: a run reported something else of it than a
                        # time (no measuring run of the runner does). It was not measured.
                        if any("seconds" not in turn[arm][name] for turn in rounds for arm in ARMS if arm != "candidate"):
                            every([name], "original_failed", calls=calls[name])
                        else:
                            every([name], "error", calls=calls[name], error_type="not_reported")
                    else:
                        wall, processor = _times(rounds, name)
                        found = answer["cases"].setdefault(name, {"status": "measured", "calls": calls[name], **(
                            {"trial_calls": trial_calls[name], **({"original_seconds": plain[name]} if name in plain else {})}
                            if name in trial_calls else {})})
                        read = decided(wall, processor, tolerance, gpu, builds)
                        if slowed is not None:
                            # By how much the slowed arm must be slower for the workload to count as one that
                            # measures its leaf, where the row asks more than the allowed difference.
                            needed = generator.needed(check, read)
                            if needed is not None:
                                read["needed_percent"] = needed
                        times = wall if read["clock"] == "wall" else processor
                        found[key] = {**read,
                                      "seconds": {arm: round(statistics.median(item[index] for item in wall), 9)
                                                  for index, arm in enumerate(ARMS)},
                                      "samples": {arm: [round(item[index], 9) for item in times] for index, arm in enumerate(ARMS)}}
                return True
            return True

        if not measure(measured, "first"):
            return out_of_time()
        over = [name for name in measured if name in decisive and answer["cases"][name]["status"] == "measured"
                and within(answer["cases"][name]["first"]) == "over"]
        if confirm and over:
            # Slower than allowed: measured once more in the same batch, and slower only when both say so.
            if not measure(over, "second"):
                return out_of_time()
        if slowed is not None and generator.counts(check):
            from . import check_executor
            for name in measured:
                if answer["cases"][name]["status"] != "measured" or left() <= 0:
                    continue
                result, report = _run(arms["candidate"], {**check, check_executor.TREE: "candidate"},
                                      {"calls": {name: 1}, "only": [name], "counts": True, **on_device},
                                      min(judged_limit(), left()))
                counted, case = result.get("counted"), report["cases"].get(name)
                if (result["status"] == "passed" and core.build_outcome(result) is None and generator.evidence(check, result)
                        and case is not None and "seconds" in case
                        and isinstance(counted, dict) and counted.get("calls") == 0):
                    answer["cases"][name]["entered"] = False
        return answer

    if not (calibrate and marks is not None and measured):
        return rest()
    try:
        try:
            refused = marks.on()
        except (OSError, ValueError):
            refused = UNAVAILABLE  # an arm could not be marked: the three would differ by more than the slowdown
        if refused is not None:
            return {"reason": refused, "run_seconds": answer["run_seconds"], "cases": {}}
        ended = marked_calibration()
        return ended if ended is not None else rest()
    finally:
        with contextlib.suppress(OSError, ValueError):
            marks.off()


# How a measurement of a compiled file ended without a run (_time_file), and what an arm whose build gave no
# program says of every function, as the type of its error: words of the form an author is told
# (performance_evidence), never a compiler's sentence.
_NOT_BUILT, _NOT_SLOWED = object(), object()
# A run that was ended for a limit of a step (verification.OVER_LIMIT): a file's reason where it was the
# original's run, the type of a function's error where it was the judged arm's. The word a command claim has.
OVER_LIMIT = "over_limit"
# What every function of a file says where the judged arm's build gave no program for no doing of that arm's
# code: the toolchain was not there for it (NO_TOOLCHAIN: undecided in a comparison, as on an arm of the
# original; a trial calls it trial_unavailable), or, in a trial, the original with the leaf slowed does not
# build (SLOWED_NOT_BUILT: the slowdown cannot be applied to the leaf, a reason of the class CANNOT_MEASURE).
NO_TOOLCHAIN, SLOWED_NOT_BUILT = "toolchain_unavailable", "slowed_build_failed"
_BUILD_ERRORS = {"failed": "build_failed", "timed_out": "build_timed_out"}  # of a candidate's own build
MAX_PLACES = 5  # places of a failed build that a designer's line names
MAX_BUILD_SAID = 400  # characters kept of what a build said where it named no place


def _build_over(result):
    """The limit of a step for which a program of the build of the compiled check's ``result`` was ended
    (verification keeps it in the build's record: ``over_limit``), as a run's ``limit`` is said, with
    ``step`` "build"; None for a build that no limit ended. Such a build is recorded as one that could not
    be made here: read without this, it was a toolchain that is not there."""
    over = (result.get(core.BUILD) or {}).get("over_limit") if isinstance(result, dict) else None
    return {**{key: over.get(key) for key in ("kind", "allowed", "seen")}, "step": "build"} if isinstance(over, dict) else None


def _author_told(result):
    """What an author may be told of a candidate's build that failed for a benchmark file, from the
    result of its compiled check (verification._not_built's ``output_errors``: closed words, no sentence of
    a compiler): {"build_told": {"places", "benchmark_places", "undefined_references"}} in the form a
    command claim's failed build has (performance_evidence._build_told): the places in files the author
    wrote ({"where": file:line, "type": "error"}, at most MAX_PLACES), how many more the compiler placed
    in the benchmark's own files, which an author is not shown, and how many lines of the linker said
    that a name is defined nowhere (a candidate that dropped what only the benchmark calls). {} where the
    result says none of it."""
    errors = [error for error in result.get("output_errors") or [] if isinstance(error, dict)]
    places = [{"where": error["where"], "type": "error"} for error in errors
              if error.get("origin") == "candidate" and isinstance(error.get("where"), str)]
    others = sum(1 for error in errors if error.get("origin") == "verifier")
    undefined = max((error["undefined_references"] for error in errors if type(error.get("undefined_references")) is int),
                    default=0)
    if not (places or others or undefined):
        return {}
    return {"build_told": {"places": places[:MAX_PLACES], "benchmark_places": others,
                           **({"undefined_references": undefined} if undefined else {})}}


def _build_said(result):
    """What the result of a compiled check says of a build that gave no program, as a trial keeps it for the
    file's designer: the status and, of a failed build, its first places ({"file", "line", "word"}), or,
    where it named none, what was said of it: the toolkit's own sentence of the tree (``error``: a target the
    project does not define), else the end of what the build printed (``said``: a toolchain that could not
    choose a compiler in the home directory a confined check has says so there, and nowhere else). Both
    are without the tree's place (verification._not_built). A record that said ``failed`` and nothing else
    gave a host of a run under a sandbox nothing to act on."""
    build = result.get(core.BUILD) or {}
    return {"status": build.get("status"),
            **({"places": [{key: place.get(key) for key in ("file", "line", "word")} for place in build["places"][:MAX_PLACES]]}
               if build.get("places") else {"error": str(build["error"])[:MAX_BUILD_SAID]} if build.get("error")
               else {"said": str(build["said"])[-MAX_BUILD_SAID:]} if build.get("said") else {}),
            **({"limit": build["limit"]} if build.get("limit") is not None else {})}


def _times(rounds, name):
    """One function's time in each arm on the two clocks, for the rounds in which every arm has one:
    two lists of (original, original again, candidate), the seconds that passed and the processor
    seconds, each the median of that run's timed calls."""
    wall, processor = [], []
    for turn in rounds:
        cases = [turn.get(arm, {}).get(name) for arm in ARMS]
        if all(case is not None and "seconds" in case for case in cases):
            wall.append(tuple(statistics.median(case["seconds"]) for case in cases))
            processor.append(tuple(statistics.median(case["processor_seconds"]) for case in cases))
    return wall, processor


def _count_file(arms, check, deadline):
    """Run a count file on the original and on the judged arm, each with its case report:
    {"reason", "original": result, "candidate": result} (reason: why the pair says nothing)."""
    def left():
        return deadline - time.monotonic()

    if left() <= 0:
        return {"reason": "budget_exhausted"}
    original = core._run_check(Path(arms["original"]), {**check, "timeout": max(1.0, min(check["timeout"], left())),
                                                        "_until": deadline})
    if left() <= 0:
        return {"reason": "budget_exhausted"}
    allowed = _candidate_limit(check, original.get("duration_seconds"))
    # "fresh": the judged arm's run carries the verifier's own cases whatever an earlier run of this
    # check showed, and leaves nothing behind for a later one (verification._run_check_once).
    candidate = core._run_check(Path(arms["candidate"]), {**check, "_verifier_cases": "fresh", "_until": deadline,
                                                          "timeout": max(1.0, min(max(allowed, check["timeout"]), left()))})
    if candidate["status"] == "timed_out" and left() <= 0:
        return {"reason": "budget_exhausted"}
    keep = ("status", "exit_code", "case_status", "case_errors", "duration_seconds", "tripwire")
    return {"reason": None, "original": {key: original.get(key) for key in keep},
            "candidate": {key: candidate.get(key) for key in keep}}


# One batch: every arm of every file, on one machine.

def measure(root, original, third, files, sources, settings, budget, calibrate=False, snapshot=None, checks=None):
    """One batch (check_worker's ``measure``): every arm of every file, here, in ``budget`` seconds.
    None on a machine that cannot export a commit (no git): the job then measures where its own
    process runs. ``checks`` repeats the files' checks for the scheduler, which reads there how
    many GPUs the most demanding one declares; nothing here reads it. A file of device "gpu"
    (its ``device``) is in a batch with files of that device alone (_batches)."""
    if shutil.which("git") is None:
        return None
    return _measure_here(Path(root), original, third, files, sources or {}, settings, time.monotonic() + budget,
                         calibrate, snapshot)


def _node(gpu=False):
    """The machine this process measures on. With ``gpu`` (the batch measures files of device
    "gpu") also the models of the GPUs it was given (check_executor.gpu_models: [] without one,
    None when they cannot be asked): a record of such a measurement says what it ran on."""
    from . import check_executor
    return {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "cpu": check_executor.cpu_model(), **({"gpu": check_executor.gpu_models()} if gpu else {})}


def _on_gpu(files):
    """Whether ``files`` (a batch's) are of device "gpu"."""
    return any(item.get("device") == "gpu" for item in files)


def _measure_here(root, original, third, files, sources, settings, deadline, calibrate, snapshot):
    """``measure`` where this process runs it: {"node", "seconds", "reason", "files": {path: found}}.

    ``original`` is {"root", "commit"}, with ``prepared`` where the job's baseline recorded entries
    that the original's preparation left beside its source (baseline_guard._prepared): arms A and B
    are two exports of it, each lent those entries. ``third`` says what the
    judged arm X is: {"commit"}, an export of that commit of the repository at ``root`` (a
    candidate), or {"slow": factor}, the original with the functions of a file's leaf slowed
    (``sources``: leaf -> its own Python files, and the files it shares in which functions are
    its own; ``only`` in ``third``, where there are such files: {leaf: {file: those functions}},
    leaf_test_validity.contract_functions), one export for each leaf. A leaf of a compiled
    language is slowed otherwise (``units`` in ``third``: {leaf: {"language", "slow"}}, from trial):
    no source of its export is changed; the export is marked, and the verifier then builds the
    leaf's own files (``slow``, which ``sources`` repeats) slowed as its toolkit slows them
    (nanolize.compiled.mark); where that is by a factor, the two exports of the original are
    marked for the leaf at a factor of zero while one of its files is tried, after the file's
    contract was calibrated on them as they are (benchmark_generators' ``trial_arms``, which
    _time_file is handed as ``marks``). Every export is a
    repository of its own with the built native binaries of the checkout it came from. The
    original's version of every measured file is written into the judged arm before its commit, so
    every arm runs the same benchmark code whatever a candidate's tree holds at those paths.

    Files run one after another, and so do the runs of a file: nothing else of this batch runs
    beside a timed run. ``reason`` says why nothing was measured (an export could not be made, a
    measured file is not the one the contract froze: ``contract_files_changed``); a file's own
    ``reason`` why that file was not. A file the batch's time did not reach, or ended in, has
    ``budget_exhausted``; the caller may send it again. A file whose runs changed an arm other
    files are measured in has ``checks_modified_inputs``; what was measured before it stands, and
    the files behind it come back as not reached.

    Files of device "gpu" (a batch holds files of one device, _batches) are measured only where
    this process has a GPU device: without one nothing runs and the ``reason`` is
    ``no_gpu_available``. A workload of a claim that runs on a GPU is never timed on a processor
    instead, whatever the place that was asked for one gave."""
    from . import check_executor, leaf_test_validity as validity
    if any(item.get("kind") == "command" for item in files):
        # A batch of command claims (performance_commands), which is sent apart from the files: two sides
        # and the project's own command, not three arms and the runner.
        from . import performance_commands
        return performance_commands.measure_here(root, original, third, files, deadline, calibrate, snapshot)
    started = time.monotonic()
    answer = {"node": _node(_on_gpu(files)), "seconds": 0.0, "reason": None, "files": {}}
    if _on_gpu(files) and not check_executor.gpu_here():
        answer["reason"] = "no_gpu_available"
        return answer
    # A designed benchmark's run is a step under limits (verification.limited): what it starts is the project's
    # code, on a node other jobs share.
    prepared = {item["path"]: core.limited(core._checks([_plain(item["check"])])[0]) for item in files}
    # The generator of each file's language (benchmark_generators): the native one's files are measured as
    # they always were; another says itself on the prepared check and has hooks of its own for the arms.
    from . import benchmark_generators
    generators = {item["path"]: benchmark_generators.for_file(item) for item in files}
    prepared = {path: check if generators[path].native else {**check, "_generator": generators[path].name, "_file": path}
                for path, check in prepared.items()}
    hooked = sorted({row.name: row for row in generators.values() if not row.native}.items())
    built_files = any(row.builds for row in generators.values())  # a file the verifier builds against each arm
    products = {}  # "held": the compiled files of the original's commit; "removed": what went out of the candidate's
    units = third.get("units") or {}  # leaf -> what a trial slows of it, for a leaf that is not Python's
    held = {}  # path -> the original's bytes of a measured file
    from . import check_sandbox
    placed = []  # the exports that were given a side (made)

    def made(directory, name, source, commit, frozen, rewrite=None, changed=(), prepared=None):
        tree = directory / name
        try:
            reason = validity.export(Path(source), commit, frozen, tree, deadline, rewrite=rewrite, files=changed,
                                     **({"prepared": prepared} if prepared else {}))
        except subprocess.TimeoutExpired:
            reason = "budget_exhausted"
        except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError):
            reason = UNAVAILABLE
        # The arm's side, where a cache directory is declared: the two exports of the original have the
        # original's, a candidate its own and a slowed original one nobody else has (check_sandbox.place).
        check_sandbox.place(tree, "original" if name.startswith("original") else "candidate" if name == "candidate" else "slowed")
        placed.append(tree)
        return tree, reason, (None if reason else (validity._signature(tree), validity._directories(tree)))

    def staged(tree, modules):
        for name, data in held.items():
            target = tree / name
            if target.is_dir() and not target.is_symlink():  # whatever a candidate's tree holds at the path
                shutil.rmtree(target)
            elif target.is_symlink() or target.exists():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if built_files:
            # What says how a tree is built, and what was built of it, is the verifier's in every arm: a
            # candidate's commit that holds something at that place is not believed, whatever it is (a
            # directory, a link to one elsewhere in the tree, a file), and an export that still has the place
            # afterwards does not stand.
            runtime = tree / core.COMPILED_RUNTIME
            if runtime.is_symlink() or runtime.is_file():
                runtime.unlink()
            elif runtime.exists():
                shutil.rmtree(runtime)
            if os.path.lexists(runtime):
                return UNAVAILABLE
            # Nor does a candidate bring a compiled file the original's commit does not hold with the same bytes
            # at the same path: the verifier's build makes them from the candidate's source. (An object of the
            # original's source, committed and linked by the candidate's own build file, measured the original.)
            # The rule and the function of a built command claim (performance_commands._swept).
            from . import performance_commands
            try:
                removed = performance_commands._swept(tree, products.get("held") or {}, deadline)
            except TimeoutError:
                return "budget_exhausted"
            if removed:
                products["removed"] = removed
        return placing(tree)

    def placing(tree, modules=None):
        """What every arm gets before its commit from the generators of its files (a runner's own file)."""
        for _, row in hooked:
            row.arm(tree, [item for item in files if generators[item["path"]] is row])
        return None

    def original_arm(tree, modules):
        """An arm of the original: at a trial, what the generators of the slowed leaves give it beside the
        export (so that it differs from the slowed arm by the slowdown alone), then what every arm gets."""
        if "slow" in third:
            for _, row in hooked:
                reason = row.original(tree, {leaf: unit for leaf, unit in units.items() if by_leaf.get(leaf) is row}, third)
                if reason is not None:
                    return reason
        if built_files and "commit" in third and "held" not in products:
            # The compiled files the original's commit holds, read before anything is lent to the export or
            # built in it: what a candidate's commit may hold too (staged).
            from . import performance_commands
            try:
                products["held"] = performance_commands._held(tree, deadline)
            except TimeoutError:
                return "budget_exhausted"
        return placing(tree)

    def slowed_arm(tree, modules, leaf):
        """The export that is the original with ``leaf`` slowed, by the leaf's generator."""
        row = by_leaf[leaf]
        reason = row.slow(tree, modules, leaf, {name: unit for name, unit in units.items() if by_leaf.get(name) is row}, third)
        return reason if reason is not None else placing(tree)

    by_leaf = {item["capability"]: generators[item["path"]] for item in files}

    def slowing(tree, modules, leaf=None):
        slowdown = validity._Slowdown(third["slow"])
        # In a file the leaf shares with another capability, only the functions that are the leaf's (``only``).
        only = (third.get("only") or {}).get(leaf) or {}
        for name, module in modules.items():
            chosen = validity._named_functions(module, only[name]) if name in only else None
            (tree / name).write_text(validity.written(slowdown.slow(module, chosen)), encoding="utf-8")
        return None if slowdown.bodies else "no_function_bodies"

    @contextlib.contextmanager
    def left():
        """However the measurement ends, also by an error that is raised out of it, no export keeps its side
        (check_sandbox.leave). They are left here once the directory of the exports has been removed (or could
        not be); a measurement that ends early with a reason has left them before that, while the directory
        stands, and is passed here once more, which finds nothing to leave. Before, an error left them placed in
        this process for as long as it lived."""
        try:
            yield
        finally:
            for tree in placed:
                check_sandbox.leave(tree)

    from . import confinement
    with left(), tempfile.TemporaryDirectory(prefix="nanolize-performance-", dir=confinement.scratch()) as directory, \
            _processors(generators.values(), deadline) as taken:
        directory = Path(directory)
        trees, altered = {}, set()
        if taken:
            # The processors this measurement holds: every run of a file whose generator asks for some is
            # confined to them, in every arm (a build has the batch's processors).
            prepared = {path: {**check, "_cpus": taken["cpus"][:generators[path].cpus]} if generators[path].cpus else check
                        for path, check in prepared.items()}
        for name in ("original", "original_again"):
            # With what the job's baseline recorded of the entries the original's preparation left beside its
            # source (``prepared``: a module a build generated), as a knockout's export is lent them: before, a
            # benchmark that imports such a module passed as a check and failed in its arms.
            trees[name], reason, before = made(directory, name, original["root"], original["commit"], snapshot,
                                               prepared=original.get("prepared"),
                                               **({"rewrite": original_arm} if hooked else {}))
            if reason:
                answer["reason"] = reason
                break
            trees[name + "/before"] = before
        if answer["reason"] is None:
            for item in files:
                try:
                    held[item["path"]] = (trees["original"] / item["path"]).read_bytes()
                except OSError:
                    answer["reason"] = "contract_files_changed"
                    break
                if item.get("sha256") not in (None, hashlib.sha256(held[item["path"]]).hexdigest()):
                    answer["reason"] = "contract_files_changed"
                    break
        if answer["reason"] is None and "commit" in third:
            trees["candidate"], reason, trees["candidate/before"] = made(
                directory, "candidate", root, third["commit"], None, rewrite=staged)
            answer["reason"] = reason
        if answer["reason"] is not None:
            for tree in placed:
                check_sandbox.leave(tree)
            answer["seconds"] = round(time.monotonic() - started, 3)
            return answer
        leaves = list(dict.fromkeys(item["capability"] for item in files)) if "slow" in third else [None]
        for index, leaf in enumerate(leaves):
            mine = [item for item in files if leaf is None or item["capability"] == leaf]
            reason = None
            if leaf is not None:
                own = sources.get(leaf) or []
                unit = units.get(leaf)  # of a leaf whose generator is not the native one
                if not own:
                    # Nothing of the leaf can be slowed alone; or its generator could not be asked what can.
                    reason, before = ("trial_unavailable" if unit and unit.get("unasked") else by_leaf[leaf].no_unit), None
                elif deadline - time.monotonic() <= 0 or answer.get("stopped"):
                    reason, before = "budget_exhausted", None  # no export is made for files that are not measured now
                elif not by_leaf[leaf].native:
                    trees["candidate"], reason, before = made(
                        directory, f"slowed-{index}", original["root"], original["commit"], snapshot,
                        rewrite=lambda tree, modules, leaf=leaf: slowed_arm(tree, modules, leaf),
                        changed=by_leaf[leaf].changed(unit), prepared=original.get("prepared"))
                else:
                    trees["candidate"], reason, before = made(
                        directory, f"slowed-{index}", original["root"], original["commit"], snapshot,
                        rewrite=lambda tree, modules, leaf=leaf: slowing(tree, modules, leaf), changed=own,
                        prepared=original.get("prepared"))
                trees["candidate/before"] = before
            # How the arms of this leaf's trial are calibrated: None (as they are measured), or what marks the
            # two arms of the original for the leaf while one of its files is tried (benchmark_generators).
            marks = by_leaf[leaf].trial_arms(trees, leaf, unit, third) if leaf is not None and reason is None \
                and not by_leaf[leaf].native else None
            for item in mine:
                if reason is not None:
                    answer["files"][item["path"]] = {"reason": reason}
                elif deadline - time.monotonic() <= 0 or answer.get("stopped"):
                    answer["files"][item["path"]] = {"reason": "budget_exhausted"}
                elif item["kind"] == "count":
                    answer["files"][item["path"]] = _count_file(trees, prepared[item["path"]], deadline)
                else:
                    answer["files"][item["path"]] = _time_file(
                        trees, {**prepared[item["path"]], **({"_units": list(unit["slow"])} if leaf is not None and unit else {})},
                        item["functions"], item.get("calls") or {}, settings, deadline,
                        min(prepared[item["path"]]["timeout"], item.get("limit") or math.inf), calibrate,
                        set(item.get("decisive") or ()), "commit" in third, slowed=third.get("slow"),
                        device=item.get("device"), marks=marks)
                if reason is None and not answer.get("stopped") and any(
                        validity._altered(trees[name], *trees[name + "/before"]) for name in ("original", "original_again")):
                    # This file's runs changed an arm of the original, which every file is measured in: it
                    # is the one that says so, and the files behind it are measured in a batch of their
                    # own arms (they come back as not reached).
                    answer["files"][item["path"]] = {"reason": "checks_modified_inputs"}
                    answer["stopped"] = True
            if reason is None and validity._altered(trees["candidate"], *trees["candidate/before"]):
                altered.update(item["path"] for item in mine)
            if leaf is not None and reason is None:
                shutil.rmtree(trees["candidate"], ignore_errors=True)  # one slowed export at a time
        for name in altered:
            if answer["files"][name].get("reason") is None:
                answer["files"][name] = {"reason": "checks_modified_inputs"}
        answer.pop("stopped", None)
        if taken and taken["shared"]:
            # The processors were not this measurement's own (none could be had in time, or no lock can be
            # taken here): another measurement of the account may have run on them. Each file says so.
            for path, found in answer["files"].items():
                if generators[path].cpus:
                    found["cpus_shared"] = True
        if products.get("removed"):
            # The compiled files that went out of the candidate's export before anything was built ({kind: how
            # many}), on every file that was measured in it: the owner's record says so (compare).
            for found in answer["files"].values():
                found["products_removed"] = dict(products["removed"])
    answer["seconds"] = round(time.monotonic() - started, 3)
    return answer


def _allotted():
    """Whether the processors this process may use were allotted to it: they are fewer than the machine
    has (a scheduler's allocation, a cpuset), so no process of another job is put on them. Only such a
    processor can be a measurement's own; False also where the system cannot say."""
    try:
        return len(os.sched_getaffinity(0)) < (os.cpu_count() or 0)
    except (AttributeError, OSError):
        return False


@contextlib.contextmanager
def _processors(rows, deadline):
    """The processors one batch's measurement of designed files holds, for as long as the block lasts:
    {"cpus": [processors], "shared"}, performance_commands.processors' answer, for the most that the
    generator of a file of the batch asks for (``rows``: their rows; ``cpus``); None where none asks for
    any (nothing is read or locked: the native generator's files are measured where the scheduler puts
    them, as they always were), where this process's processors were not allotted to it (_allotted: on a
    machine that every process shares a run confined to one processor is held up by whatever else is
    put there), and where the system cannot say which processors this process may use. A
    measurement waits for processors of its own as a command claim's does, and never longer than a tenth
    of what the batch has left (``deadline``, monotonic)."""
    wanted = max((row.cpus or 0 for row in rows), default=0)
    if not wanted or not _allotted():
        yield None
        return
    from . import performance_commands
    now = time.monotonic()
    with performance_commands.processors(
            wanted, now + max(0.0, min(performance_commands.PROCESSOR_WAIT, (deadline - now) / 10))) as taken:
        yield taken


def _language(check):
    """The language of a compiled benchmark file, from the words of its ``check``."""
    from . import compiled
    return compiled.parse_command(check["argv"])["language"]


def language(check):
    """The compiled language of the benchmark file whose check is ``check``, or None for a file that the
    one command for a designed test file starts (Python's)."""
    return _language(check) if core.is_compiled(check) else None


def _spoken(item):
    """The language of a measured file ``item`` that is not Python's (it names it, or its check's words
    do), or None: what a contract's record of the file keeps."""
    said = item.get("language") if isinstance(item.get("language"), str) else language(item["check"])
    return None if said in (None, "python") else said


def _plain(check):
    """A file's check as the verifier takes one: without what only a manifest says of a check."""
    from .capabilities import CHECK_META
    return {key: value for key, value in check.items() if key not in CHECK_META}


def _batch(root, original, third, files, sources, settings, deadline, calibrate, snapshot):
    """Measure ``files`` where the job's checks run (a compute node as one batch, or here), by
    ``deadline`` (epoch seconds): (the files' findings by path, the place, why nothing ran or None).

    A node is asked for the time the files are expected to need, never more than the job has left;
    the batch is told how long it has, and a file its time did not reach is sent again in a batch
    of its own arms, while the job's time lasts and each batch measured something. An arm is never
    split between two batches. A node that cannot export a commit (no git) measures nothing: the
    measurement then runs in this process and its place says so (``worker``).

    The time asked for is that of all the files together. Where the partition for GPU measurements
    lets no job run that long, the executor does not send the request (``measurement_not_sent``):
    fewer of the files are then asked for, half as many each time, down to one, and the others
    follow in batches of their own. Only a file that alone needs longer than the partition lets a
    job run is not measured: its finding is ``no_gpu_available``, with what the executor said
    (``not_had``, which _batches takes out for the record). The place is None where no batch ran.

    So GPU files are often measured by several requests, and an error of a later one does not take
    away what the ones before it found. Such an error does not leave this function: the files that
    have no finding yet (those of the request that raised and those not yet asked for) carry it
    (``raised``, which _batches takes out and reads as it reads an error of the first request), and
    the place is that of the last batch that measured. An error of the first request, and any error
    for files of the processor, is raised as it is."""
    from . import check_executor
    found, pending, place, node = {}, list(files), None, None
    try:
        while pending:
            budget = deadline - time.time()
            if budget <= 0:
                break
            remote = check_executor.remote()
            value, asked = None, pending
            if remote is not None:
                runs = (1 if calibrate else 0) + 6 * settings["repetitions"]
                while True:
                    # A command claim says itself what its runs may take together (performance_commands.asked).
                    from . import performance_commands
                    wanted = 300 + performance_commands.batch_seconds([item for item in asked if "batch_seconds" in item]) + sum(
                        runs * (item.get("run_seconds") or RUN_SECONDS) * (1 if calibrate else 3)
                        for item in asked if "batch_seconds" not in item) + _build_seconds(asked, calibrate)
                    seconds = min(budget, wanted)
                    # What the batch is told it has is never more than what it asked the node for: an allocation
                    # that stays for the job's next batch takes a request by the time it asked for.
                    allowed = max(0.0, min(seconds, remote.batch_seconds(seconds) - 120))
                    try:
                        value = remote.call("measure", seconds, root=str(root), original=original, third=third, files=asked,
                                            sources=sources, settings=numbers(settings), budget=allowed, calibrate=calibrate,
                                            snapshot=snapshot, checks=[item["check"] for item in asked])
                    except check_executor.CheckExecutorUnavailable as error:
                        if error.cause != check_executor.NOT_SENT or not _on_gpu(asked):
                            raise
                        if len(asked) > 1:
                            asked = asked[:len(asked) // 2]  # not sent, so nothing was spent: fewer files, and ask again
                            continue
                        found[asked[0]["path"]] = {"reason": "no_gpu_available",
                                                   "not_had": {"cause": error.cause, "said": str(error)[:500]}}
                        pending, asked = [item for item in pending if item is not asked[0]], None
                    break
                if asked is None:
                    continue  # that file alone needs longer than the partition lets a job run: the next ones
                kind = "slurm" if value is not None else "worker"
            else:
                kind = "local"
            if value is None:
                if shutil.which("git") is None:
                    return found, {"kind": kind, "node": _node(_on_gpu(files))}, UNAVAILABLE
                # The time that is left now: a node that answered "not here" took some of it in the queue.
                value = _measure_here(Path(root), original, third, asked, sources, settings,
                                      time.monotonic() + max(0.0, deadline - time.time()), calibrate, snapshot)
            place, node = kind, value["node"]  # of one and the same batch: the last one that measured
            if value["reason"] is not None:
                if isinstance(value.get("export_error"), str):
                    # A tree of a batch of command claims could not be exported (performance_commands.measure_here):
                    # the files it left without a finding say the reason with the error's own words.
                    found.update({item["path"]: {"reason": value["reason"], "error": value["export_error"]} for item in asked})
                return found, {"kind": place, "node": node}, value["reason"]
            reached = {name: item for name, item in value["files"].items() if item.get("reason") != "budget_exhausted"}
            found.update(reached)
            # A file whose arms carry marks (a Go or Rust trial) and that the batch's time did not finish says what
            # a run of its marked original took: the next request asks for its runs by that, where it is more than
            # what was asked for it. That is something learned, so the file is sent once more.
            learned = {name: item["marked_seconds"] for name, item in value["files"].items()
                       if name not in reached and _number(item.get("marked_seconds"))}
            again, progress = [], bool(reached)
            for item in pending:
                if item["path"] in reached:
                    continue
                if learned.get(item["path"], 0) > (item.get("run_seconds") or RUN_SECONDS):
                    item, progress = {**item, "run_seconds": learned[item["path"]]}, True
                again.append(item)
            pending = again
            if not progress:
                break  # the time allowed measured nothing and taught nothing: asking again shows the same
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if not found or not _on_gpu(files):
            raise
        # A later request of GPU files raised. What the requests before it found is not lost with it: the
        # files that have no finding carry the error, and _batches says what it means for them.
        found.update({item["path"]: {"raised": error} for item in pending})
        return found, {"kind": place, "node": node} if place else None, None
    found.update({item["path"]: {"reason": "budget_exhausted"} for item in pending})
    if place is None and found and all("not_had" in item for item in found.values()):
        return found, None, None  # no request was sent: no batch ran anywhere
    return found, {"kind": place or "local", "node": node or _node(_on_gpu(files))}, None


def _build_seconds(files, calibrate):
    """What a batch asks a node for beside its runs: what the generators of its files need before a run (a
    compiled language's builds of the arms), which is no part of a run."""
    from . import benchmark_generators
    rows = {}
    for item in files:
        if item.get("kind") != "command":
            row = benchmark_generators.for_file(item)
            rows.setdefault(row.name, (row, []))[1].append(item)
    return sum(row.build_seconds(items, calibrate) for row, items in rows.values())


def _batches(root, original, third, files, sources, settings, deadline, calibrate, snapshot, apart=False):
    """``_batch`` for files of both devices: (the files' findings by path, the places by device,
    why nothing ran or None, what was said of a GPU batch that measured nothing: {} or
    ``gpu_not_had`` and ``unavailable``, below).

    The files whose workloads run on the processor are one batch and the files of device "gpu"
    another, measured after them: a batch is one machine, and only the second asks for a GPU (its
    checks declare one, benchmark_check), so no file of the processor waits for a node that has one
    or is timed beside a device's work. The places are {"cpu": place, "gpu": place}, each for a
    device that has files and whose batch ran. Where a batch says why nothing of it ran, its files
    that have no finding get that reason, and the first such reason is returned too: a caller that
    reads one reason for the whole measurement reads what it read of one batch. A measured file
    that is not the one the contract froze (``contract_files_changed``) ends the measurement: no
    further batch is sent for a record that says nothing, and that reason is the one returned,
    whatever a batch before it said.

    A GPU that cannot be had is no error of the job. When the scheduler gave the batch of the GPU
    files no GPU (``gpu_not_had``: it refused the request, did not start it in its time in the
    queue, did not answer, or the request was not sent), its files end ``no_gpu_available``, as
    where the batch ran and found no device (_measure_here), and what the batch of the processor
    measured stands. Any other failure of that batch is no statement about GPUs: a batch that
    started and ended without a result, ran out of its time or lost its allocation, or whose
    scheduler stopped answering while it waited or ran, may have had its GPU, and what went wrong
    may be the measurement's own. In a comparison it leaves as the same failure of the processor's
    batch does, with its words: the job's place cannot be used.

    Nor does an error take away what an earlier request of the GPU files measured (_batch: where
    the partition lets no job run long enough for all of them, they are measured by several). The
    files that request left without a finding get the reason; the measured ones keep their findings
    and their place.

    A failure of one device's batch never takes away what the other device's batch measured. A
    trial asks for that (``apart``): a failure of the GPU batch then ends the GPU files alone
    ``trial_unavailable``, so that their designers are asked again as after any trial that could
    not run, and the processor's findings stand. Not in a job that is bound to its compute node
    (check_executor.bound: a pair's main job), where a node that cannot be used goes up as it does
    from the processor's batch; and never for a worker's stop, which always passes.

    What was said of a request for GPU files that measured nothing is the fourth value, for the
    record of a trial and of a comparison: ``gpu_not_had``, {"cause": the executor's cause or None,
    "said": its sentence} of a batch (or of one file's request) that was given no GPU, so that a
    partition that lets no job run long enough for the measurement reads apart from a queue that
    gave none;
    and ``unavailable``, {"type", "message", "place"} of the failure that left the GPU files
    ``trial_unavailable`` (``place``: an error of the place and not of the measurement)."""
    from . import check_executor
    found, places, why, said = {}, {}, None, {}
    for device in DEVICES:
        mine = [item for item in files if (item.get("device") or "cpu") == device]
        if not mine:
            continue
        measured, place, reason, error = {}, None, None, None
        try:
            measured, place, reason = _batch(root, original, third, mine, sources, settings, deadline, calibrate, snapshot)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as raised:
            if device != "gpu":
                raise
            error = raised  # of the first request: nothing of the batch was measured
        for name in [name for name, item in measured.items() if "raised" in item]:
            error = measured.pop(name)["raised"]  # of a later request (_batch): what was measured before it stands
        for item in measured.values():  # a file whose own request was not sent for its time (_batch)
            if "not_had" in item:
                said.setdefault("gpu_not_had", item.pop("not_had"))
        if error is not None:
            unusable_place = isinstance(error, check_executor.CheckExecutorUnavailable)
            if unusable_place and gpu_not_had(error):
                ended = "no_gpu_available"
                said.setdefault("gpu_not_had", {"cause": error.cause, "said": str(error)[:500]})
            else:
                from .execution import WORKER_STOPS
                if not apart or isinstance(error, WORKER_STOPS) or unusable_place and check_executor.bound():
                    raise error
                ended = "trial_unavailable"
                said["unavailable"] = {"type": type(error).__name__, "message": str(error)[:2000],
                                       "place": unusable_place or isinstance(error, OSError)}
            measured.update({item["path"]: {"reason": ended} for item in mine if item["path"] not in measured})
        if place is not None:
            places[device] = place
        found.update(measured)
        if reason is not None:
            found.update({item["path"]: {"reason": reason} for item in mine if item["path"] not in measured})
            if reason == "contract_files_changed":
                return found, places, reason, said
            why = why or reason
    return found, places, why, said


def gpu_not_had(error):
    """Whether ``error``, a check_executor.CheckExecutorUnavailable of a batch that asked for a GPU,
    means that the scheduler gave the batch none: nothing of the batch ran, so nothing can be said
    against the measurement. That is what the error itself carries: it is the executor's error of
    a batch that did not start (check_executor._NotStarted), with a cause the executor knows. The
    scheduler refused the request (``submission_refused``), did not start it within its time in
    the queue (``queue_limit``), gave its submission no answer and then showed no job of it, or
    several, or stopped answering (``submission_unanswered``, ``several_jobs``,
    ``scheduler_silent``), or the request was not sent because the partition for GPU measurements
    lets no job run that long (``measurement_not_sent``). And a machine that has no GPU where the
    checks run on it (NoGpuHere).

    Not: a batch that ended on its node without a result (``no_result``: whatever the measurement
    raised there arrives so), ran out of the time it asked for (``ran_out``), was ended by the
    scheduler for its memory (``out_of_memory``), or whose allocation ended under it
    (``allocation_ended``); nor a scheduler that stopped answering while a batch
    waited or ran (``scheduler_silent`` again, on an error that is none of a batch that did not
    start: whether that batch had started the error does not say, so it is no "no GPU"); nor an
    error without a cause (a batch that could not be written, a submission that failed in words
    the executor does not know). Those had, or may have had, their GPU."""
    from . import check_executor
    return isinstance(error, check_executor.NoGpuHere) or (
        isinstance(error, check_executor._NotStarted) and error.cause is not None)


def _head(tree):
    from .repository import run_git
    done = run_git(Path(tree), "rev-parse", "--verify", "HEAD^{commit}")
    if done.returncode:
        raise RuntimeError("The tree has no commit to export")
    return done.stdout.decode().strip()


# The freeze side: which benchmarks are criteria, and the contract.

def trial(tree, plan, files, settings, policy, deadline, snapshot=None, prepared=None):
    """Whether the benchmark files of one design round are criteria (see the module).

    ``tree`` is a repository whose HEAD holds ``files``, each {"path", "capability", "check",
    "functions": [{"name", "measures"}]} (timed files only). Each file is measured on the original,
    on the original again and on the original with its leaf's functions slowed, in one batch where
    the job's checks run, by ``deadline`` (epoch seconds); one run on the original first fixes how
    often each function is called. Returns {"files": [the file with "reason", "run_seconds" and
    "cases"], "place", "seconds"}; a case has the function, its sentence, ``criterion`` and, when
    it is none, the ``reason``.

    A file may name its ``device`` (scope "declared": the device of the claims it measures). The
    files of device "gpu" are tried in a batch of their own, with one GPU (_batches); the answer
    then has ``gpu_place``, where that batch ran, and ``place`` is where the files of the processor
    were tried (the GPU batch's place when there are no others).

    ``prepared``: what the job's baseline recorded of the entries its original's preparation left
    beside the source, which ``tree`` was lent (a design's tree): the exports the files are
    measured in are lent them from it."""
    from . import leaf_test_validity as validity
    started, tree = time.time(), Path(tree)
    # What a slowdown of a leaf slows is what a knockout of it replaces: the files that are the leaf's alone
    # and, for a graph-contract manifest, the functions the contract assigns to it in a file it shares
    # (``only``, which travels with the factor; no key where no leaf of these files has such a function).
    # A leaf without a file of its own is not slowed at all, though a knockout replaces its functions in
    # the files it shares: no session writes a benchmark for it (leaf_test_design.performance_targets,
    # which reads the plan alone), and a file of it that reached this place some other way gets the
    # answer every other place gives (no_exclusive_python_source).
    sources, own = validity.knockout_sources(plan, tree), validity.exclusive_sources(plan)
    leaves = {item["capability"] for item in files}
    slowed = {leaf: list(sources.get(leaf, [])) if own.get(leaf) else [] for leaf in leaves}
    only = {leaf: sources[leaf].only for leaf in sorted(leaves) if slowed[leaf] and sources[leaf].only}
    # A leaf whose files are of a compiled language (their checks say so): what is slowed of it is what its
    # toolkit can slow alone, of the source files the leaf alone owns. The toolkit is asked here, where the
    # design's tree is; none (headers alone, files without a function body) says no_own_compile_unit for the
    # leaf's files, and no export is made for them.
    units = _units(tree, plan, files)
    slowed.update({leaf: list(unit["slow"]) for leaf, unit in units.items()})
    asked = [{"path": item["path"], "kind": "time", "capability": item["capability"], "check": _plain(item["check"]),
              "functions": [function["name"] for function in item["functions"]], "limit": policy["light_seconds"],
              **({"device": "gpu"} if item.get("device") == "gpu" else {}),
              **({"language": item["language"]} if isinstance(item.get("language"), str) else {})}
             for item in files]
    found, places, reason, said = _batches(
        tree, {"root": str(tree), "commit": _head(tree), **({"prepared": prepared} if prepared else {})},
        {"slow": slowdown_factor(settings), **({"only": only} if only else {}), **({"units": units} if units else {})},
        asked, slowed,
        settings, deadline, True, snapshot, apart=True) if files else ({}, {"cpu": {"kind": "local", "node": _node()}}, None, {})
    answer = []
    for item in files:
        measured = found.get(item["path"]) or {"reason": reason or "budget_exhausted"}
        why = measured.get("reason")
        cases = []
        for function in item["functions"]:
            case = {"function": function["name"], "measures": function["measures"]}
            case.update(_criterion((measured.get("cases") or {}).get(function["name"]), why))
            if isinstance(measured.get("limit"), dict):
                case["limit"] = measured["limit"]  # of a run that was ended for a limit: which (explained)
            if item["capability"] in units:
                # For the sentence a designer reads of it (explained); a contract keeps neither.
                case["language"] = units[item["capability"]]["language"]
                if measured.get("build"):
                    case["build"] = measured["build"]
            cases.append(case)
        answer.append({**item, "reason": why, "run_seconds": measured.get("run_seconds"), "cases": cases})
    return {"files": answer, "place": places.get("cpu") or places.get("gpu"),
            **({"gpu_place": places["gpu"]} if "gpu" in places else {}),
            # What was said of a batch of GPU files that measured nothing (_batches): no GPU could be had for
            # it (gpu_not_had), or it failed and its files are to be tried again (unavailable).
            **said, "seconds": round(time.time() - started, 3)}


def _units(tree, plan, files):
    """leaf -> what a trial slows of it ({"language", "slow": [...]}), for the leaves of the benchmark
    ``files`` whose generator is not the native one (benchmark_generators: the row says what it can slow of
    a leaf alone, asked here, where the design's tree is). An empty ``slow`` says that nothing of the leaf
    can be slowed alone; no export is then made for its files."""
    from . import benchmark_generators
    found = {}
    for item in files:
        row = benchmark_generators.for_file(item)
        if not row.native and item["capability"] not in found:
            found[item["capability"]] = row.units(tree, plan, item["capability"],
                                                  [other for other in files if other["capability"] == item["capability"]])
    return found


def _criterion(found, why):
    """A case's fields from what the trial found for its function: ``criterion`` and, when it is
    none, the ``reason``, with the numbers that were measured."""
    if why is not None or found is None:
        return {"criterion": False, "reason": why or "not_reported"}
    if found["status"] != "measured":
        more = {key: found[key] for key in ("calls", "call_seconds", "error_type", "marked", "limit", "build")
                if found.get(key) is not None}
        # On the arm that is the original slowed: it raised there, or that arm's run did not end in its time;
        # the toolchain was not there for its build (the trial could not be made). Every other status is the
        # reason itself (a run or a build that a limit ended, a slowed arm that does not build).
        return {"criterion": False, "reason": {"error": "fails_when_slowed", "timed_out": "slowed_run_stopped",
                                                NO_TOOLCHAIN: "trial_unavailable"}.get(found["status"], found["status"]),
                **more}
    first = found["first"]
    # (A trial whose arms carried marks measured them with calls of their own: the contract's calls and what one
    # call takes on the original are the plain program's, from the calibration.)
    numbers = {"calls": found["calls"], "original_seconds": found.get("original_seconds", first["seconds"]["original"]),
               "noise_percent": first["noise_percent"], "allowed_percent": first["allowed_percent"],
               "widened": first["widened"], "slowed_percent": first["slower_percent"], "clock": first["clock"],
               # Of a file whose arms are builds: which build of the original the slowed arm was held against,
               # and, where the slowed arm is a build of another kind, from how much slower on it counts.
               **{key: first[key] for key in ("held_against", "needed_percent") if key in first}}
    if found.get("entered") is False:  # counted, not measured: no call of this workload went into the leaf's files
        return {"criterion": False, "reason": "leaf_not_entered", **numbers}
    state = within(first)
    if state == "too_noisy":
        return {"criterion": False, "reason": "too_noisy", **numbers}
    if state == "passed":  # the slowed leaf stayed within the allowed difference: it would not be noticed
        return {"criterion": False, "reason": "slowdown_not_detected", **numbers}
    if "needed_percent" in first and first["slower_percent"] < first["needed_percent"]:
        # Slower than a candidate may be, and by less than a build of another kind differs of itself.
        return {"criterion": False, "reason": "slowdown_not_detected", **numbers}
    return {"criterion": True, **numbers}


def _sentence(reason, claimed, said):
    """What a designer is told for a reason's code, from the prompt catalog, read here when a line is
    written and not when this module is imported: what was measured and what to do about it. An
    entry for each code (test_designer.feedback.benchmark.<code>); a benchmark of a claim (scope
    "declared") has entries of its own where the sentence differs, since such a workload goes through
    the project from its top and is not asked to spend its time in one leaf. ``said``: the values a
    sentence may name. The sentences of a run or a build that was ended for a limit are _EXPLAINED's.
    A compiled language's own (the tables below) and those of a JavaScript or TypeScript file
    (es_benchmarks) are not asked here: benchmark_generators gives them, and ``explained`` asks it first.
    A sentence that several entries would say alike stands in one entry of its own and fills a slot of each."""
    if reason in _EXPLAINED:  # a reason of a limit
        return _EXPLAINED[reason](said)
    if claimed and reason == "slowdown_not_detected":
        return prompts.render(
            "test_designer.feedback.benchmark.claim.slowdown_not_detected",
            measured=prompts.render("test_designer.feedback.benchmark.claim.slowdown_not_detected.measured",
                                    times=said["times"], slowed=said["slowed"], allowed=said["allowed"]))
    if claimed and reason == "no_gpu_available":
        return prompts.render("test_designer.feedback.benchmark.claim.no_gpu_available",
                              nothing_wrong=prompts.text("test_designer.feedback.benchmark.nothing_wrong"))
    sentences = {
        "slowdown_not_detected": lambda: prompts.render(
            "test_designer.feedback.benchmark.slowdown_not_detected",
            measured=prompts.render("test_designer.feedback.benchmark.slowdown_not_detected.measured",
                                    times=said["times"], slowed=said["slowed"], allowed=said["allowed"])),
        "too_noisy": lambda: prompts.render("test_designer.feedback.benchmark.too_noisy", noise=said["noise"]),
        "fails_on_original": lambda: prompts.render("test_designer.feedback.benchmark.fails_on_original",
                                                    error=said["error"]),
        "too_slow": lambda: prompts.render("test_designer.feedback.benchmark.too_slow", limit=said["limit"]),
        "no_function_bodies": lambda: prompts.text("test_designer.feedback.benchmark.no_function_bodies"),
        "no_exclusive_python_source": lambda: prompts.text(
            "test_designer.feedback.benchmark.no_exclusive_python_source"),
        "not_reported": lambda: prompts.text("test_designer.feedback.benchmark.not_reported"),
        "fails_when_slowed": lambda: prompts.render("test_designer.feedback.benchmark.fails_when_slowed",
                                                    error=said["error"]),
        "slowed_run_stopped": lambda: prompts.render(
            "test_designer.feedback.benchmark.slowed_run_stopped",
            fewer_calls=prompts.text("test_designer.feedback.benchmark.slowed_run_stopped.fewer_calls")),
        "original_failed": lambda: prompts.text("test_designer.feedback.benchmark.original_failed"),
        "checks_modified_inputs": lambda: prompts.text("test_designer.feedback.benchmark.checks_modified_inputs"),
        "runtime_audit": lambda: prompts.text("test_designer.feedback.benchmark.runtime_audit"),
        "budget_exhausted": lambda: prompts.text("test_designer.feedback.benchmark.budget_exhausted"),
        "export_unavailable": lambda: prompts.text("test_designer.feedback.benchmark.export_unavailable"),
        "symlink_escapes_export": lambda: prompts.text("test_designer.feedback.benchmark.symlink_escapes_export"),
        "frozen_tree_mismatch": lambda: prompts.text("test_designer.feedback.benchmark.frozen_tree_mismatch"),
        "symlinked_source": lambda: prompts.text("test_designer.feedback.benchmark.symlinked_source"),
    }
    return sentences.get(reason, lambda: prompts.text("test_designer.feedback.benchmark.unmeasured"))()


# What a designer is told where a run was ended for a limit of a step (OVER_LIMIT), for a file of any language.
# A row of this table, and of the tables of a compiled language below, is no text: it is the function that
# renders the row's entry of the prompt catalog from ``said``, the values a sentence may name (explained).
# So the catalog is read when a line is written, as _sentence reads it, and a row stays one object, which
# benchmark_generators hands on and by which a test tells one table's sentence from another's.
_EXPLAINED = {
    "over_limit": lambda said: prompts.render("test_designer.feedback.benchmark.over_limit", over=said["over"]),
    # (of a compiled file: a program of its BUILD was ended so; a case's ``limit`` says ``step`` "build")
    "over_limit_build": lambda said: prompts.render("test_designer.feedback.benchmark.over_limit_build",
                                                    over=said["over"]),
}


# The same for a benchmark file of a compiled language (a case of such a file names its ``language``, from
# trial), where the sentence differs: its leaf is slowed by compiling the leaf's own source files without
# optimisation (C/C++; _EXPLAINED_FACTOR below has what differs for Go and Rust), it is built before it runs,
# and nothing of it is imported. The entries are test_designer.feedback.benchmark.compiled.<code>.
_EXPLAINED_COMPILED = {
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.slowdown_not_detected",
        slowed=said["slowed"], allowed=said["allowed"], needed=said["needed"]),
    "fails_when_slowed": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.fails_when_slowed", error=said["error"]),
    "slowed_build_failed": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.slowed_build_failed", places=said["places"],
        nothing_wrong=prompts.text("test_designer.feedback.benchmark.nothing_wrong")),
    "slowed_run_stopped": lambda said: prompts.text("test_designer.feedback.benchmark.compiled.slowed_run_stopped"),
    "no_own_compile_unit": lambda said: prompts.text("test_designer.feedback.benchmark.compiled.no_own_compile_unit"),
    "build_failed_on_original": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.build_failed_on_original", places=said["places"]),
    "trial_unavailable": lambda said: prompts.text("test_designer.feedback.benchmark.compiled.trial_unavailable"),
    "fails_on_original": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.fails_on_original", error=said["error"]),
    "not_reported": lambda said: prompts.text("test_designer.feedback.benchmark.compiled.not_reported"),
}
# And for a compiled language whose toolkit slows a leaf's own files by a factor (Go, Rust: every function of
# them takes its time again; benchmark_generators.Compiled), where the sentence speaks of the slowdown. The
# entries are test_designer.feedback.benchmark.factor.<code>.
_EXPLAINED_FACTOR = {
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.slowdown_not_detected",
        times=said["times"], slowed=said["slowed"], allowed=said["allowed"]),
    "fails_when_slowed": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.fails_when_slowed", error=said["error"]),
    "slowed_run_stopped": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.slowed_run_stopped",
        fewer_calls=prompts.text("test_designer.feedback.benchmark.slowed_run_stopped.fewer_calls")),
    "no_own_compile_unit": lambda said: prompts.text("test_designer.feedback.benchmark.factor.no_own_compile_unit"),
    "leaf_not_entered": lambda said: prompts.text("test_designer.feedback.benchmark.factor.leaf_not_entered"),
    "slowed_build_failed": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.slowed_build_failed", places=said["places"],
        nothing_wrong=prompts.text("test_designer.feedback.benchmark.nothing_wrong")),
    # A workload that is short enough as the project is built, and whose call with the slowdown's statement in
    # every function of the leaf's files (which the trial's builds of the original carry too) takes too long
    # for a trial to end (a case's ``marked``; MARKED_CALL_SECONDS).
    "too_slow_marked": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.too_slow_marked", limit=said["limit"]),
}
_EXPLAINED_FACTOR_CLAIM = {
    "leaf_not_entered": lambda said: prompts.text("test_designer.feedback.benchmark.factor.claim.leaf_not_entered"),
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.factor.claim.slowdown_not_detected",
        times=said["times"], slowed=said["slowed"], allowed=said["allowed"]),
}
_EXPLAINED_COMPILED_CLAIM = {
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.compiled.claim.slowdown_not_detected",
        slowed=said["slowed"], allowed=said["allowed"], needed=said["needed"]),
}


def explained(case, settings, claimed=False):
    """One line for a designer about a benchmark that is no criterion: its function, the reason's
    code and, in a sentence, what was measured and what to do about it. ``claimed``: the benchmark
    measures a claim (scope "declared"), which has sentences of its own where they differ. A case
    of a compiled language's file (its ``language``) has its own too, and names the first places of
    a build that failed (its ``build``)."""
    reason = case.get("reason") or "not_reported"
    factor = slowdown_factor(settings)
    from . import benchmark_generators
    marked = bool(case.get("marked"))  # of a trial's arms that carry marks, not of the project as it is built
    own = case.get("language") and benchmark_generators.of(case["language"]).sentence(
        reason + "_marked" if marked else reason, claimed, case["language"])
    told = reason  # the code whose sentence is said where the file's language has none of its own
    if reason == OVER_LIMIT and isinstance(case.get("limit"), dict) and case["limit"].get("step") == "build":
        told, own = "over_limit_build", None  # a program of the build, not the file's run
    places = [place for place in (case.get("build") or {}).get("places") or [] if isinstance(place, dict)]
    limit = (case.get("build") or {}).get("limit")
    said = {
        "slowed": _shown(case.get("slowed_percent")),
        "allowed": _shown(case.get("allowed_percent", settings["tolerance_percent"])),
        "needed": _shown(case.get("needed_percent")),
        "noise": _shown(case.get("noise_percent")), "limit": _shown(MARKED_CALL_SECONDS if marked else MAX_CALL_SECONDS),
        "times": "twice" if factor == 1 else _shown(1 + factor) + " times",
        "error": " " + case["error_type"] if case.get("error_type") else "",
        "places": (": " + "; ".join(_place(place) for place in places)
                   if places else " in %s seconds" % _shown(limit) if limit is not None
                   else ": " + str(case["build"]["error"]) if isinstance((case.get("build") or {}).get("error"), str)
                   else ": the build ended with: " + str(case["build"]["said"])
                   if isinstance((case.get("build") or {}).get("said"), str) else ""),
        "over": _over(case.get("limit"))}
    # A language's own sentence is its row's (a compiled language's in the tables above, a JavaScript or
    # TypeScript file's in es_benchmarks), which renders its entry of the catalog; any other is _sentence's.
    sentence = own(said) if own else _sentence(told, claimed, said)
    return f"{case['function']}: {reason}: {sentence}"


def _over(limit):
    """Which limit a run passed, in the words of a designer's line: " (...)", or nothing where the run's
    result did not say. The brackets and what they hold are the catalog's
    (test_designer.feedback.benchmark.over_limit.memory, .processes); the space before them is put here."""
    if not isinstance(limit, dict) or limit.get("kind") not in ("processes", "memory"):
        return ""
    seen, allowed = _shown(limit.get("seen")), _shown(limit.get("allowed"))
    if limit["kind"] == "memory":
        return " " + prompts.render("test_designer.feedback.benchmark.over_limit.memory", seen=seen, allowed=allowed)
    return " " + prompts.render("test_designer.feedback.benchmark.over_limit.processes", seen=seen, allowed=allowed)


def _place(place):
    """One place of a failed build as a designer's line names it: the file and the line where the compiler
    gave them (a linker gives none), and its word."""
    where = ":".join(str(place[key]) for key in ("file", "line") if place.get(key) is not None)
    return (where + ": " if where else "") + str(place.get("word") or "")


def _shown(number):
    """A number as a sentence says it: no trailing zero, a dash for one that was not measured."""
    if not isinstance(number, (int, float)) or isinstance(number, bool):
        return "-"
    return str(int(number)) if float(number).is_integer() else str(round(number, 1))


def build_contract(tree, settings, head, place, files, leaves, seconds, scope=None, claims=None, gpu_place=None,
                   refused=0, designed=True, commands=None, commands_place=None):
    """The performance contract of a job (see the module): its settings, the commit that holds the
    files, where they were tried, every accepted file with its cases numbered ``perf-N`` in the
    order given, what each leaf has, and the counts.

    ``files``: a timed file as ``trial`` returned it with ``"kind": "time"``; a count file
    {"path", "kind": "count", "capability", "check", "cases": [{"function", "measures"}]}, whose
    test functions are criteria unless a case says otherwise. ``leaves``: {leaf: reason} for the
    selected leaves that have no accepted file. The digest of each file is read from ``tree``.

    ``scope`` is the job's (performance.scope); None for a configuration that names none, whose
    contract is then the one it always was. Under "declared" the contract speaks by claim:
    ``claims`` are the owner's claims, each with ``reason`` where the design knows why it ended
    without a benchmark (a code of NOT_MEASURED). A file then says its ``device`` and each of its
    cases the ``claim`` it measures, and the contract lists every claim as it ended:
    ``status`` ``measured`` when a benchmark of it was timed on the original (``benchmarks``: the
    ids of those cases, which every comparison measures; ``criteria``: how many of them decide;
    with none, the ``reason`` its first benchmark is no criterion), else ``not_measured`` with the
    ``reason`` (its benchmark's own where a file of it was accepted and none of its functions could
    be timed, else the design's, else ``no_accepted_file``). ``gpu_place``: where the files of
    device "gpu" were tried. ``refused``: how many benchmark functions the design refused because
    the job had its ``max_benchmarks``. ``designed`` false: the contract is written before the
    design of its benchmark files ended (it says ``"designed": false``, see ``undesigned``).

    ``commands``: the job's command claims as their freeze left them (performance_commands.frozen;
    ``pending`` while none ran), under any scope. The contract lists them (``commands``) with their
    numbers numbered ``perf-N`` after the files' cases, counts each number among its benchmarks and
    each steady one among its criteria, and says where they ran on the original
    (``commands_place``). A contract without command claims has none of these keys."""
    declared = scope == "declared"
    listed, number, criteria, without = [], 0, {}, {}
    for item in files:
        if item.get("kind") not in KINDS:
            raise ValueError("A performance file is of kind time or count")
        cases = []
        for case in item["cases"]:
            number += 1
            kept = {"id": f"perf-{number}", "function": case["function"], "measures": case["measures"],
                    "criterion": case.get("criterion", True) is True}
            if not kept["criterion"]:
                kept["reason"] = case.get("reason") or "not_reported"
                without[kept["reason"]] = without.get(kept["reason"], 0) + 1
            kept.update({key: case[key] for key in ("calls", "original_seconds", "noise_percent", "allowed_percent",
                                                    "widened", "slowed_percent", "clock", "held_against",
                                                    "needed_percent") if case.get(key) is not None})
            if declared and isinstance(case.get("claim"), str):
                kept["claim"] = case["claim"]
            cases.append(kept)
        criteria[item["capability"]] = criteria.get(item["capability"], 0) + sum(case["criterion"] for case in cases)
        listed.append({"path": item["path"], "sha256": hashlib.sha256((Path(tree) / item["path"]).read_bytes()).hexdigest(),
                       "kind": item["kind"], "capability": item["capability"], "check": _plain(item["check"]),
                       # A file of a compiled language says which (its check's words hold the build shell too).
                       **({"language": _spoken(item)} if _spoken(item) else {}),
                       **({"device": "gpu" if item.get("device") == "gpu" else "cpu"} if declared else {}),
                       **({"run_seconds": item["run_seconds"]} if item.get("run_seconds") is not None else {}),
                       "cases": cases})
    rows = []
    for row in commands or []:
        figures = []
        for figure in row["numbers"]:
            number += 1
            figures.append({"id": f"perf-{number}", **{key: value for key, value in figure.items() if key != "id"}})
            if not figure["criterion"]:
                why = figure.get("reason") or "not_reported"
                without[why] = without.get(why, 0) + 1
        rows.append({**row, "numbers": figures})
    figures = [figure for row in rows for figure in row["numbers"]]
    told = {leaf: {"criteria": count} for leaf, count in criteria.items()}
    told.update({leaf: {"criteria": 0, "reason": reason} for leaf, reason in (leaves or {}).items() if leaf not in told})
    cases = [case for item in listed for case in item["cases"]]
    ended = claims_ended(claims or [], cases, rows) if declared else []
    return {"schema_version": 1,
            "settings": {**numbers(settings), "slowdown_factor": slowdown_factor(settings)},
            **({"scope": scope} if scope in SCOPES else {}), **({} if designed else {"designed": False}),
            **({"max_benchmarks": settings.get("max_benchmarks", MAX_BENCHMARKS), "claims": ended} if declared else {}),
            "original_git_head": head, "place": place, **({"gpu_place": gpu_place} if gpu_place is not None else {}),
            "files": listed,
            **({"commands": rows, **({"commands_place": commands_place} if commands_place is not None else {})}
               if rows else {}),
            "leaves": {leaf: told[leaf] for leaf in sorted(told)},
            "summary": {"benchmarks": len(cases) + len(figures),
                        "criteria": sum(case["criterion"] for case in cases) + sum(figure["criterion"] for figure in figures),
                        "not_criteria": {reason: without[reason] for reason in sorted(without)},
                        "widened": sum(1 for case in cases if case["criterion"] and case.get("widened")),
                        "leaves": len(told), "leaves_without_criteria": sum(1 for item in told.values() if not item["criteria"]),
                        **({"claims": len(ended), "claims_measured": sum(1 for claim in ended if claim["status"] == "measured"),
                            "beyond_max_benchmarks": int(refused)} if declared else {}),
                        **({"commands": len(rows), "commands_measured": sum(1 for row in rows if row["status"] == "measured")}
                           if rows else {})},
            "validation_seconds": round(seconds, 3)}


_CLAIM_KEYS = ("id", "source", "kind", "measures", "run", "capability", "device", "claimed_gpus", "command")  # an owner's claim


# What a trial says of a function that has a number of calls and was all the same not timed on the
# original: a run of the original failed in it or did not end, or the run did not import the tree's
# code. (One that failed or was stopped only on the slowed arm was timed on the original.)
_NOT_TIMED = ("original_failed", "runtime_audit")


def timed_on_original(case):
    """Whether a trial's ``case`` (a function of a benchmark file, as a contract keeps it) was timed
    on the original: it was called a fixed number of times there and each run gave its time. Such
    a case is a measurement of its claim also where it is no criterion."""
    return bool(case.get("calls")) and case.get("reason") not in _NOT_TIMED


def claims_ended(claims, cases, commands=()):
    """The owner's ``claims`` as a contract lists them (build_contract), from the ``cases`` of its
    files: what each claim ended as when the contract was frozen. ``cases`` may lack their ids
    (what a design accepted, before a contract numbers it): the rows then name no benchmark, and
    say the same status and reason.

    A claim says its ``way`` where the job gave it one (WAYS): the row keeps it. A claim that
    names a command claim (``command``) has no case of a file: its row follows that command's row
    of ``commands`` (the contract's, performance_commands.frozen). ``measured`` where the command
    ran on the original, with the command's numbers as its ``benchmarks`` and those of them that
    are criteria counted; without a criterion it says ``command_without_criterion``. Else
    ``not_measured``, ``command_not_measured``: the command's own row says why, in its codes."""
    ended, rows = [], {row["id"]: row for row in commands or ()}
    for claim in claims:
        mine = [case for case in cases if case.get("claim") == claim["id"]]
        timed = [case for case in mine if timed_on_original(case)]  # what a comparison measures of the claim
        row = {key: copy.deepcopy(claim[key]) for key in _CLAIM_KEYS if key in claim}
        if "command" in claim:
            command = rows.get(claim["command"])
            row["way"] = WAYS[1]
            if command is not None and command.get("status") == "measured":
                criteria = sum(number.get("criterion") is True for number in command["numbers"])
                row.update(status="measured", benchmarks=[number["id"] for number in command["numbers"] if "id" in number],
                           criteria=criteria, **({} if criteria else {"reason": "command_without_criterion"}))
            else:
                row.update(status="not_measured", reason="command_not_measured")
            ended.append(row)
            continue
        if claim.get("way") in WAYS:
            row["way"] = claim["way"]
        if timed:
            criteria = sum(case.get("criterion", True) is True for case in timed)
            row.update(status="measured", benchmarks=[case["id"] for case in timed if "id" in case], criteria=criteria)
            if not criteria:  # measured, and never decides: why, by its first benchmark
                row["reason"] = _why(timed[0].get("reason"), "slowdown_not_detected")
        else:
            row.update(status="not_measured",
                       reason=_why(mine[0].get("reason") if mine else claim.get("reason"), "no_accepted_file"))
        ended.append(row)
    return ended


def _why(reason, otherwise):
    """``reason`` when it is a code a contract may give for a claim (NOT_MEASURED), else ``otherwise``."""
    return reason if reason in NOT_MEASURED else otherwise


def undesigned(contract):
    """Whether ``contract`` was written before the design of the job's benchmark files ended: a job
    of scope "declared" writes its contract when its design step begins, with every claim as it
    stands then (why it can carry no benchmark, or ``design_not_run`` for one that is owed a
    designer session), so that a step that ends early leaves the claims with their reasons and
    not a job without a contract. The design that ends writes the contract again without the
    mark; until then the next design call is still the one that writes the benchmark files."""
    return isinstance(contract, dict) and contract.get("designed") is False


def unusable(contract):
    """Why nothing can be measured against ``contract`` (a job's, None for none), as the reason of a
    comparison that did not run; None for a contract that a design wrote. ``no_contract``: the job
    froze none. ``design_not_run``: the contract is the one the design step wrote when it began
    (``undesigned``), and no design of the job's benchmark files ended after it. For the job's own
    word that is no contract either: no measurement is announced and none is made, and the job says
    that nothing was measured and why. It is not ``no_criteria``, which says that benchmarks were
    designed and none of them became a criterion. (Each claim's row of such a contract says
    ``design_not_run`` too, or why it could carry no benchmark.)"""
    return "no_contract" if contract is None else "design_not_run" if undesigned(contract) else None


def nothing_declared(contract):
    """Whether ``contract`` is that of a job whose project declares no performance: scope
    "declared", no claim and no command claim (see ``undeclared``). A contract frozen before there
    were scopes names none and is no such contract."""
    return (isinstance(contract, dict) and contract.get("scope") == "declared" and not contract.get("claims")
            and not contract.get("commands"))


def for_edition(contract, selected):
    """``contract`` as the edition of the capabilities ``selected`` (the ids its plan selects) is held
    to it; ``contract`` itself when every file and every measured claim in it is one of theirs.

    A job may leave a capability out after its contract was written (job_tools.freeze's
    settle_untested: one it cannot verify on this machine; the contract is written by the first
    design call, before that). A benchmark of such a capability times code the edition does not
    hold: measured, it would raise on the candidate, read as a criterion that failed, and ask an
    author for a performance repair of a capability that is not there. So what belongs to it is
    taken out, and said: its files with their cases, its row under ``leaves``, and of a claim of
    it (scope "declared") the benchmarks, so that the claim reads ``not_measured`` with the reason
    ``capability_not_selected``, as the claim of a capability its user deselected always did.
    ``not_in_edition`` says what went: the capabilities, and how many files, benchmarks and
    criteria (and the ids of the claims). The cases that stay keep their ids, and the summary
    counts what stays. A command claim names no capability (it runs the project as a whole) and
    stays. Applied twice it changes nothing more."""
    selected = set(selected)
    gone = [item for item in contract["files"] if item["capability"] not in selected]
    listed = contract.get("claims") if isinstance(contract.get("claims"), list) else None
    removed = {case["id"] for item in gone for case in item["cases"]}
    # (A claim that a command claim measures is held by that command, which names no capability: it stays.)
    out = [claim["id"] for claim in listed or () if claim["status"] == "measured" and "command" not in claim and (
        (isinstance(claim.get("capability"), str) and claim["capability"] not in selected)
        or not [name for name in claim["benchmarks"] if name not in removed])]
    if not gone and not out:
        return contract
    files = [item for item in contract["files"] if item["capability"] in selected]
    cases = {case["id"]: case for item in files for case in item["cases"]}
    edition = {**contract, "files": files}
    if isinstance(contract.get("leaves"), dict):
        edition["leaves"] = {leaf: row for leaf, row in contract["leaves"].items() if leaf in selected}
    if listed is not None:
        claims = []
        for claim in listed:
            if claim["id"] in out:
                claim = {**{key: value for key, value in claim.items() if key not in ("benchmarks", "criteria")},
                         "status": "not_measured", "reason": "capability_not_selected"}
            elif claim["status"] == "measured" and removed & set(claim["benchmarks"]):
                left = [name for name in claim["benchmarks"] if name not in removed]
                criteria = sum(cases[name]["criterion"] for name in left)
                claim = {**{key: value for key, value in claim.items() if key != "reason"}, "benchmarks": left,
                         "criteria": criteria,
                         **({} if criteria else {"reason": _why(cases[left[0]].get("reason"), "slowdown_not_detected")})}
            claims.append(claim)
        edition["claims"] = claims
    before = contract.get("not_in_edition") if isinstance(contract.get("not_in_edition"), dict) else {}
    edition["not_in_edition"] = {
        "capabilities": sorted({*(before.get("capabilities") or ()), *(item["capability"] for item in gone),
                                *(claim["capability"] for claim in listed or () if claim["id"] in out
                                  and isinstance(claim.get("capability"), str) and claim["capability"] not in selected)}),
        "files": int(before.get("files") or 0) + len(gone),
        "benchmarks": int(before.get("benchmarks") or 0) + len(removed),
        "criteria": int(before.get("criteria") or 0) + sum(case["criterion"] for item in gone for case in item["cases"]),
        **({"claims": sorted({*(before.get("claims") or ()), *out})} if out or before.get("claims") else {})}
    if isinstance(contract.get("summary"), dict):
        figures = [figure for row in contract.get("commands") or [] for figure in row["numbers"]]
        without = {}
        for entry in (*cases.values(), *figures):
            if not entry["criterion"]:
                why = entry.get("reason") or "not_reported"
                without[why] = without.get(why, 0) + 1
        told = edition.get("leaves") if isinstance(edition.get("leaves"), dict) else {}
        edition["summary"] = {
            **contract["summary"], "benchmarks": len(cases) + len(figures),
            "criteria": sum(case["criterion"] for case in cases.values()) + sum(figure["criterion"] for figure in figures),
            "not_criteria": {reason: without[reason] for reason in sorted(without)},
            "widened": sum(1 for case in cases.values() if case["criterion"] and case.get("widened")),
            "leaves": len(told),
            "leaves_without_criteria": sum(1 for row in told.values() if not (isinstance(row, dict) and row.get("criteria"))),
            **({"claims": len(edition["claims"]),
                "claims_measured": sum(1 for claim in edition["claims"] if claim["status"] == "measured")}
               if listed is not None and "claims" in contract["summary"] else {})}
    return edition


def write_ways(job_dir, rows):
    """Keep with the job what its submission said of each claim (WAYS_FILE): ``rows`` as
    performance_claims.ways gives them for the plan that was submitted."""
    target = Path(job_dir) / WAYS_FILE
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps({"schema_version": 1, "claims": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def submitted_ways(job_dir):
    """{claim id: its row} of what the job's submission said of each claim (write_ways), or None for a job
    that kept none (one made before a submission said it, or a job directory a test made by hand) and for a
    file that cannot be read: such a job is held to the plan as it stands when its design begins."""
    try:
        value = json.loads((Path(job_dir) / WAYS_FILE).read_text(encoding="utf-8"))
        rows = value["claims"]
        if not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("id"), str)
                                                 and row.get("way") in WAYS for row in rows):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {row["id"]: row for row in rows}


def write_contract(job_dir, contract):
    """Write the job's performance contract (CONTRACT in its directory), whole."""
    _checked(contract)
    target = Path(job_dir) / CONTRACT
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def contract(job_dir):
    """The job's performance contract, read and checked; None for a job that has none. A file that
    is there and is not a contract raises ValueError: it was written whole, so it was changed."""
    try:
        data = (Path(job_dir) / CONTRACT).read_bytes()
    except FileNotFoundError:
        return None
    try:
        return _checked(json.loads(data.decode("utf-8")))
    except (ValueError, RecursionError) as error:  # bytes that are no text and text that is no contract alike
        raise ValueError("The job's performance contract cannot be read: " + str(error)[:200]) from None


def _checked(value):
    """``value`` when it has a contract's shape; else ValueError says what is wrong."""
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("files"), list) \
            or not isinstance(value.get("settings"), dict) or not isinstance(value.get("original_git_head"), str):
        raise ValueError("not a performance contract")
    seen = set()
    for item in value["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or item.get("kind") not in KINDS \
                or not isinstance(item.get("capability"), str) or not isinstance(item.get("check"), dict) \
                or not isinstance(item.get("sha256"), str) or not isinstance(item.get("cases"), list):
            raise ValueError("a file of the contract lacks its path, kind, capability, check, digest or cases")
        parts = item["path"].split("/")
        if not item["path"] or item["path"].startswith("/") or "\\" in item["path"] or "\x00" in item["path"] \
                or any(part in {"", ".", ".."} for part in parts):
            raise ValueError("a file of the contract is not named by a path inside the project")
        core._checks([_plain(item["check"])])  # a check the verifier would refuse is refused here, with its words
        for case in item["cases"]:
            if not isinstance(case, dict) or not isinstance(case.get("id"), str) or case["id"] in seen \
                    or not isinstance(case.get("function"), str) or not isinstance(case.get("measures"), str) \
                    or not isinstance(case.get("criterion"), bool):
                raise ValueError("a case of the contract lacks its id, function, sentence or criterion")
            if "calls" in case and (type(case["calls"]) is not int or not 1 <= case["calls"] <= benchmark_runner.MAX_CALLS):
                raise ValueError("a case of the contract names a number of calls that is none")
            seen.add(case["id"])
        if "device" in item and item["device"] not in DEVICES:
            raise ValueError("a file of the contract names a device that is none")
        if "language" in item:
            from . import benchmark_generators
            if not isinstance(item["language"], str) or benchmark_generators.of(item["language"]).native \
                    or core.is_compiled(item["check"]) != (benchmark_generators.of(item["language"]).name == benchmark_generators.COMPILED) \
                    or core.is_compiled(item["check"]) and item["language"] != _language(item["check"]):
                raise ValueError("a file of the contract names a language that is not its check's")
    # What a contract says since a job has a scope. One frozen before has none of it, and is read as it was.
    if "scope" in value and value["scope"] not in SCOPES:
        raise ValueError("the contract names a scope that is none")
    if "designed" in value and value["designed"] is not False:
        raise ValueError("the contract says of its design something other than that it did not end")
    # A claim that names a command claim has that command's numbers as its benchmarks (claims_ended): the ids
    # the rows below give, which are checked there.
    # (Rows that are no list are refused below, as a ValueError like every other fault of the file: a value that
    # cannot be gone through, null or a number, is asked for nothing here.)
    commanded = value.get("commands", [])
    figures = {figure.get("id") for row in (commanded if isinstance(commanded, list) else ())
               if isinstance(row, dict) and isinstance(row.get("numbers"), list)
               for figure in row["numbers"] if isinstance(figure, dict) and isinstance(figure.get("id"), str)}
    named = set()
    for claim in value.get("claims", []) if isinstance(value.get("claims", []), list) else [None]:
        if not isinstance(claim, dict) or not isinstance(claim.get("id"), str) or claim["id"] in named \
                or claim.get("status") not in ("measured", "not_measured") \
                or claim.get("device", "cpu") not in DEVICES \
                or "way" in claim and claim["way"] not in WAYS \
                or claim["status"] == "measured" and not (
                    isinstance(claim.get("benchmarks"), list) and claim["benchmarks"]
                    and all(isinstance(name, str) and name in (figures if "command" in claim else seen)
                            for name in claim["benchmarks"])):
            raise ValueError("a claim of the contract lacks its id or its status, or names a benchmark the contract has not")
        named.add(claim["id"])
    # What a contract says of the manifest's command claims (performance_commands). One without them has no such key.
    listed = value.get("commands", [])
    for row in listed if isinstance(listed, list) else [None]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("measures"), str) \
                or row.get("status") not in ("measured", "not_measured") or not isinstance(row.get("check"), dict) \
                or type(row.get("repeats")) is not int or row["repeats"] < 1 or type(row.get("gpus")) is not int \
                or not isinstance(row.get("numbers"), list) or not isinstance(row.get("scripts"), list) \
                or not all(isinstance(script, dict) and isinstance(script.get("path"), str) for script in row["scripts"]):
            raise ValueError("a command claim of the contract lacks its id, sentence, status, check, scripts or numbers")
        core._checks([row["check"]])
        for figure in row["numbers"]:
            if not isinstance(figure, dict) or not isinstance(figure.get("id"), str) or figure["id"] in seen \
                    or not isinstance(figure.get("name"), str) or figure.get("direction") not in ("higher", "lower") \
                    or not isinstance(figure.get("criterion"), bool) or sum(key in figure for key in ("regex", "json", "measured")) != 1 \
                    or not all(_number(figure.get(key)) for key in ("tolerance_percent", "max_spread_percent")):
                raise ValueError("a number of a command claim of the contract lacks its id, name, direction, criterion, "
                                 "pattern, tolerance or spread")
            seen.add(figure["id"])
    return value


# The evidence side: one comparison of a candidate with the original.

def not_evaluated(reason):
    """The record of a comparison that did not run, with why."""
    return {"schema_version": 1, "operation": "performance_comparison", "status": "not_evaluated", "reason": reason}


def compare(config, plan, contract, *, original, candidate, deadline, behavior=None, verified=True):
    """Measure a candidate against the original on the contract's benchmarks: the record of one
    comparison.

    ``original`` and ``candidate`` are each {"root": a checkout, "commit": a commit it has}: two
    exports of the original's commit and one of the candidate's are measured in turns, in one batch
    where the job's checks run, by ``deadline`` (epoch seconds). Every case that was timed at
    freeze is measured, also one that is no criterion; only criteria decide the status.

    ``behavior`` is the behavior comparison of the candidate's code (capability_verification's
    report). A count file whose check is a count check of ``plan``'s manifest is not run here:
    what its tests showed is read from that comparison (``counted``), which ran the file with the
    behavior checks. Without one, or where it did not run the check, the file's criteria are
    inconclusive (``not_compared``): never passed. A count file that is in no manifest is run
    here, on an export of the original and one of the candidate.

    The record: ``status`` (``failed``: a criterion is slower, raised or was stopped;
    ``inconclusive``: none failed and one could not be decided; ``passed``; ``no_criteria``: the
    contract has none and nothing ran), the settings, the two commits, the digest of the contract,
    the ``place``, and for every case of the contract a benchmark: its id, kind, capability,
    whether it is a criterion, its ``status`` (a criterion's: ``passed``, ``slower``, ``error``,
    ``timed_out``, ``inconclusive``; another case's: ``measured`` or ``not_measured``), a
    ``reason`` where the status needs one, what was measured, and the case's file, function and
    sentence, which are the owner's and the author's alone. Without a contract, and where a
    measured file is not the one the contract froze, or the contract is none any more, the record is
    ``not_evaluated``.

    A contract of scope "declared" makes the record speak by claim as well: every benchmark names
    its ``claim`` and its ``device``, and ``claims`` lists every claim of the contract
    (claim_results). The files of device "gpu" are measured in a batch of their own, with one GPU
    (``gpu_place``: where; ``place`` is then where the files of the processor were measured, or
    that same place when there are no others). The contract of a project that declares no
    performance (nothing_declared) gives the status ``not_declared``: nothing ran, and nothing was
    to be held.

    The command claims of the contract (``commands``, performance_commands) are measured in batches
    of their own, the original and the candidate in turns: every claim with a criterion, and with
    it its numbers that are none. Each number is a benchmark of the record (kind ``command``), and
    ``commands`` lists every claim with the figures of both sides (performance_commands.results);
    ``commands_place`` is where they ran (and ``place`` too, where no file was measured).

    ``verified`` false: the candidate's behavior comparison showed no failure and left gaps, so it
    is not accepted, and yet its performance is asked for. The command claims alone are measured
    then (the project's own command shows what it shows of code whose behavior was not fully
    verified), the record says so (``behavior``: UNVERIFIED), and every criterion of a designed
    file is undecided (``behavior_acceptance_pending``): those are measured once the behavior is
    accepted. The status of such a record is ``inconclusive``, whatever its numbers showed: each
    benchmark and each claim keeps its own outcome, which is shown, and the comparison as a whole
    decides nothing about the candidate. It can therefore never count as performance that is
    preserved (no reader of a status, a count of passes or an acceptance takes it for one), nor
    as performance that is not (no repair is asked for it)."""
    from .records import digest
    if contract is None:
        return not_evaluated("no_contract")
    try:
        _checked(contract)
    except (ValueError, TypeError, KeyError):
        return not_evaluated("contract_not_readable")
    if unusable(contract):  # written before the design of the job's benchmark files ended: nothing to measure against
        return not_evaluated(unusable(contract))
    from . import performance_commands
    started, chosen = time.time(), settings(config)
    commands = contract.get("commands") or []
    criteria = [case for item in contract["files"] for case in item["cases"] if case["criterion"]]
    record = {"schema_version": 1, "operation": "performance_comparison", "status": "no_criteria",
              "tolerance_percent": chosen["tolerance_percent"], "repetitions": chosen["repetitions"],
              "contract_sha256": digest(contract), "original_git_head": original["commit"],
              "candidate_git_head": candidate["commit"], **({} if verified else {"behavior": UNVERIFIED})}
    by_claim = "claims" in contract  # a contract of scope "declared"
    if nothing_declared(contract):
        return {**record, "status": NOT_DECLARED, "benchmarks": [], "claims": [], "summary": _summary([]),
                "duration_seconds": 0.0}
    if not criteria and not performance_commands.criteria(contract):
        return {**record, "benchmarks": [], **({"claims": claim_results(contract, [])} if by_claim else {}),
                **({"commands": performance_commands.results(contract, [])} if commands else {}),
                "summary": _summary([]), "duration_seconds": 0.0}
    # The count files the behavior comparison ran: by path. None of a candidate whose behavior is not accepted:
    # nothing of the designed files is read or measured for it.
    compared = counted(contract, plan, behavior) if verified else {}
    told = None
    if compared:
        from .repair_policy import count_error
        told = lambda error: count_error(behavior if isinstance(behavior, dict) else {}, error)  # noqa: E731
    asked = []
    for item in contract["files"] if verified else ():
        timed = [case for case in item["cases"] if case.get("calls")]
        if item["kind"] == "time" and not timed or item["path"] in compared:
            continue
        asked.append({"path": item["path"], "sha256": item["sha256"], "kind": item["kind"],
                      "capability": item["capability"], "check": item["check"],
                      "functions": [case["function"] for case in timed],
                      "calls": {case["function"]: case["calls"] for case in timed},
                      "decisive": [case["function"] for case in timed if case["criterion"]],
                      "run_seconds": item.get("run_seconds"),
                      **({"device": "gpu"} if item.get("device") == "gpu" else {}),
                      **({"language": item["language"]} if isinstance(item.get("language"), str) else {})})
    # A contract whose criteria are all read from the behavior comparison measures nothing: no batch is
    # made, and the record names no place (it would be this process's, where nothing ran).
    found, places, reason, said = _batches(
        Path(candidate["root"]), {"root": str(original["root"]), "commit": original["commit"],
                                  **({"prepared": original["prepared"]} if original.get("prepared") else {})},
        {"commit": candidate["commit"]}, asked, {}, chosen, deadline, False, None) if asked else ({}, {}, None, {})
    if reason == "contract_files_changed":
        return not_evaluated(reason)
    # The command claims that have a criterion, in batches of their own (by the GPUs they declare): nothing of a
    # designed file runs beside the project's own command. Nor does one lie in a tree the command runs in
    # (``without``: the contract's designed performance files, which every tree of such a batch is exported
    # without, performance_commands.measure_here): the freeze measured the command before any designer had run,
    # the original's commit holds the designed files since, and a candidate's tree may lack them.
    running = [row for row in commands if any(number["criterion"] for number in row["numbers"])]
    designed = sorted({item["path"] for item in contract["files"]})
    shown, command_places, why, command_said = _batches(
        Path(candidate["root"]), {"root": str(original["root"]), "commit": original["commit"],
                                  **({"prepared": original["prepared"]} if original.get("prepared") else {}),
                                  **({"without": designed} if designed else {})},
        {"commit": candidate["commit"]}, [performance_commands.asked(row, False) for row in running], {}, chosen, deadline,
        False, None) if running else ({}, {}, None, {})
    if why == "contract_files_changed":
        return not_evaluated(why)
    said = {**command_said, **said}
    command_place = command_places.get("gpu") or command_places.get("cpu")
    # The compiled files that went out of the candidate's export before the designed files were built against it.
    swept = next((item["products_removed"] for item in found.values() if isinstance(item.get("products_removed"), dict)), None)
    shared = any(item.get("cpus_shared") is True for item in found.values())  # a built file's runs had no processors of their own
    if not verified:
        reason = "behavior_acceptance_pending"
    benchmarks = []
    for item in contract["files"]:
        measured = compared.get(item["path"]) or found.get(item["path"]) or {"reason": reason or "not_measured"}
        for case in item["cases"]:
            entry = _benchmark(item, case)
            entry.update(_counted(case, measured, told if item["path"] in compared else None)
                         if item["kind"] == "count" else _timed(case, measured))
            benchmarks.append(entry)
    for row in commands:
        benchmarks.extend(performance_commands.compared(
            row, shown.get(performance_commands.path(row["id"])) or {"reason": why or "not_measured"}))
    # Of code whose behavior was not fully verified the comparison decides nothing, whatever the command claims showed.
    return {**record, "status": _status(benchmarks) if verified else "inconclusive",
            "place": places.get("cpu") or places.get("gpu") or command_place,
            **({"gpu_place": places["gpu"]} if "gpu" in places else {}),
            **({"commands_place": command_place} if command_place is not None else {}),
            **({"gpu_not_had": said["gpu_not_had"]} if "gpu_not_had" in said else {}),
            **({"products_removed": swept} if swept else {}), **({"cpus_shared": True} if shared else {}),
            "benchmarks": benchmarks,
            **({"claims": claim_results(contract, benchmarks, found,
                                        performance_commands.results(contract, benchmarks, shown))} if by_claim else {}),
            **({"commands": performance_commands.results(contract, benchmarks, shown)} if commands else {}),
            "summary": _summary(benchmarks), "duration_seconds": round(time.time() - started, 3)}


def claim_results(contract, benchmarks, found=None, commands=None):
    """The claims of ``contract`` (one of scope "declared") as a comparison's record lists them, from
    the record's ``benchmarks``: for each claim what the owner said of it (its id, source, kind,
    sentence, ``run``, capability, device and ``claimed_gpus``), the ``status`` it was frozen with
    and, where it has one, the ``reason``. ``measured`` there says that a benchmark of the claim
    was timed on the original when the contract was frozen. Whether this comparison measured the
    candidate against it is ``compared``: a file with a benchmark of the claim ran in this
    comparison's batch (``found``: the files' findings by path, compare's; none for a record that
    ran nothing, and for a claim read from the contract alone). ``gpus`` is how many GPUs that
    measurement used: 1 for a compared claim of device "gpu", else 0, never the number the
    project named and never one for a batch that did not run. A measured claim also has its
    ``benchmarks`` (ids) and how many of them are ``criteria``; a compared one with a criterion
    the ``outcome``, the worst its criteria showed here (``error``, ``timed_out``, ``slower``,
    ``inconclusive``, ``passed``); one that was not compared although the comparison ran, why its
    file was not (``uncompared``: ``no_gpu_available``, ``budget_exhausted``, ...). These rows
    are the owner's: the source's words and the sentence go to no author.

    A row says the claim's ``way`` where the contract does (WAYS). A claim that a command claim
    measures (``command``) reads all of this from that command's row of this comparison
    (``commands``: performance_commands.results for the same benchmarks; without it, as a
    comparison that ran nothing): compared where the command ran, with the GPUs the command
    declares, the worst its criteria showed, or why the command was not run."""
    from . import performance_commands
    told = {row["id"]: row for row in (performance_commands.results(contract, []) if commands is None else commands)}
    ran, unran = set(), {}
    for item in benchmarks:
        if isinstance(item.get("claim"), str):
            reason = ((found or {}).get(item.get("file")) or {"reason": "not_measured"}).get("reason")
            if reason is None:
                ran.add(item["claim"])
            else:
                unran.setdefault(item["claim"], reason)
    shown = {}
    for item in benchmarks:
        if item.get("criterion") and isinstance(item.get("claim"), str):
            shown.setdefault(item["claim"], []).append(item.get("status"))
    rows = []
    for claim in contract.get("claims") or []:
        measured, compared = claim["status"] == "measured", claim["id"] in ran
        command = told.get(claim["command"], {}) if "command" in claim else None
        if command is not None:
            compared = measured and command.get("compared") is True
        row = {**{key: copy.deepcopy(claim[key]) for key in _CLAIM_KEYS if key in claim}, "status": claim["status"],
               **({"way": claim["way"]} if claim.get("way") in WAYS else {}),
               "gpus": 0 if not (measured and compared) else command.get("gpus", 0) if command is not None
               else 1 if claim.get("device") == "gpu" else 0,
               **({"reason": claim["reason"]} if claim.get("reason") else {})}
        if measured:
            row.update(benchmarks=list(claim["benchmarks"]), criteria=claim.get("criteria", 0), compared=compared)
            outcome = (command.get("outcome") if command is not None
                       else next((status for status in _WORST if status in shown.get(claim["id"], ())), None))
            if compared and outcome is not None:
                row["outcome"] = outcome
            left = command.get("uncompared") if command is not None else unran.get(claim["id"])
            if not compared and isinstance(left, str):
                row["uncompared"] = left
        rows.append(row)
    return rows


def counts_alone(contract, plan):
    """Whether a comparison of ``contract`` measures nothing itself: the contract has files, and
    none with a timed case nor a count file that is in no manifest (compare runs those), and no
    command claim has a criterion (compare runs those too). Every criterion is then a count test's,
    read from the behavior comparison."""
    from . import performance_commands
    from .capabilities import count_checks
    marked = count_checks(((plan or {}).get("manifest") or {}).get("checks") or [])
    files = (contract or {}).get("files") or []
    return bool(files) and not performance_commands.criteria(contract) and not any(
        any(case.get("calls") for case in item["cases"]) if item["kind"] == "time"
        else item["check"].get("name") not in marked for item in files)


def _benchmark(item, case):
    """What a comparison's record says of one case of the contract's file ``item`` before its outcome."""
    return {"id": case["id"], "kind": item["kind"], "capability": item["capability"],
            "criterion": case["criterion"], "file": item["path"], "function": case["function"],
            "measures": case["measures"],
            # Of a contract of scope "declared": the claim the case measures and the device of its file.
            **({"claim": case["claim"]} if isinstance(case.get("claim"), str) else {}),
            **({"device": item["device"]} if item.get("device") in DEVICES else {}),
            # Of a compiled language's file: the language its workload is written and built in.
            **({"language": item["language"]} if isinstance(item.get("language"), str) else {}),
            **({} if case["criterion"] else {"reason": case.get("reason") or "not_reported"})}


NOT_COMPARED = "not_compared"  # why a count criterion is undecided: no behavior comparison of the code ran its check


def counted(contract, plan, report):
    """What the behavior comparison ``report`` (capability_verification's, or None) shows of the
    count files of ``contract``: {path: the two runs as _counted reads them}, for every count file
    whose check is a count check of ``plan``'s manifest (capabilities.count_checks).

    The comparison ran the check with the behavior checks and kept it apart (its ``count_checks``):
    ``original`` is what the frozen baseline holds of the check, ``candidate`` what it showed on
    the compared code. A check whose runs on the original did not all end alike (its repeated runs
    at the baseline) passed nothing there, as one that failed there. Where the report holds no
    comparison of the check, or left it out (a targeted comparison), the file's ``reason`` is
    NOT_COMPARED. Two more runs say nothing of the file's tests, and say why: the original's
    passed and its cases were not kept (``case_report_missing``), and the candidate's could not
    carry the verifier's own cases where the original's did (``check_report_not_trusted``: a
    report that may have turned failures into passes shows no test passing). A count file that is
    no check of the manifest is not in the answer."""
    from .capabilities import count_checks
    marked = count_checks(((plan or {}).get("manifest") or {}).get("checks") or [])
    rows = {row.get("name"): row for row in (report or {}).get("count_checks") or [] if isinstance(row, dict)}
    found = {}
    for item in (contract or {}).get("files") or []:
        name = item["check"].get("name")
        if item["kind"] != "count" or name not in marked:
            continue
        row = rows.get(name) or {}
        before, after = row.get("baseline"), row.get("current")
        if not isinstance(before, dict) or not isinstance(after, dict) or after.get("status") == "not_run":
            found[item["path"]] = {"reason": NOT_COMPARED}
            continue
        # As a comparison judges it (verification.compare_result): a run that failed has failed, whatever its report.
        if after.get("status") == "passed" and after.get("tripwire") == "unavailable" \
                and before.get("tripwire") != "unavailable":
            found[item["path"]] = {"reason": "check_report_not_trusted"}
            continue
        if before.get("status") == "passed" and not isinstance(before.get("case_status"), dict):
            found[item["path"]] = {"reason": "case_report_missing"}
            continue
        if (before.get("stability") or {}).get("exit_stable") is False:
            before = {"status": "unstable"}  # no status of a run that _counted reads a case from
        found[item["path"]] = {"reason": None, "original": before, "candidate": after}
    return found


def count_benchmarks(contract, plan, report, told=None):
    """The count cases of ``contract`` as a comparison's record names them (compare), from the
    behavior comparison ``report`` alone: every case of the count files it holds (counted).
    ``told`` is _counted's. What a behavior repair is told of the count criteria comes from here,
    before any comparison of the performance was made (performance_evidence.counted_feedback)."""
    compared = counted(contract, plan, report)
    return [{**_benchmark(item, case), **_counted(case, compared[item["path"]], told)}
            for item in (contract or {}).get("files") or [] if item["path"] in compared for case in item["cases"]]


def _timed(case, measured):
    """A timed case's outcome in a comparison, from what was measured for its file."""
    criterion, why = case["criterion"], measured.get("reason")
    found = (measured.get("cases") or {}).get(case["function"]) if why is None else None
    if found is None:
        if not criterion:
            return {"status": "not_measured"}
        return {"status": "inconclusive", "reason": why or "not_reported"}
    if found["status"] != "measured":
        if not criterion:
            return {"status": "not_measured"}
        if found["status"] in {"error", "timed_out"}:
            return {"status": found["status"], **({"error_type": found["error_type"]} if "error_type" in found else {}),
                    # Of a candidate's build that failed for the file: what its author may be told (_author_told).
                    **({"build_told": found["build_told"]} if isinstance(found.get("build_told"), dict) else {})}
        # Undecided, and why: an arm of the original failed, a run or a build was ended for a limit of a step
        # (``limit``: which), the toolchain was not there for the judged arm.
        return {"status": "inconclusive", "reason": found["status"],
                **({"limit": found["limit"]} if isinstance(found.get("limit"), dict) else {})}
    status, kept, confirmed = judged(found["first"], found.get("second"))
    numbers = {"ratio": kept["ratio"], "slower_percent": kept["slower_percent"], "noise_percent": kept["noise_percent"],
               "allowed_percent": kept["allowed_percent"], "widened": kept["widened"], "rounds": kept["rounds"],
               "clock": kept["clock"], "clocks": kept["clocks"],
               # Of a file whose arms are builds: the build of the original the candidate was held against, by how
               # much the other differed from it, and the tolerance that held (never under the floor of such files).
               **{key: kept[key] for key in ("held_against", "builds_percent", "tolerance_percent") if key in kept},
               **({"confirmed": confirmed} if confirmed is not None else {}),
               "calls": found["calls"], "seconds": kept["seconds"], "samples": kept["samples"]}
    if not criterion:  # measured and reported; whether it was measured twice is another function's doing
        return {"status": "measured", **{key: value for key, value in numbers.items() if key != "confirmed"}}
    return {"status": status, **({"reason": "too_noisy"} if status == "inconclusive" else {}), **numbers}


_ASSERTED = ("AssertionError", "Failed")  # what a test that reached its verdict fails with: an assertion, pytest.fail


def _counted(case, measured, told=None):
    """A count case's outcome: its test function passed on the original and on the candidate, or
    did not. Decided by the cases the two runs of the file reported, never by the owner's tolerance.

    A test function that failed on the candidate exceeded its bound (``slower``, ``bound_exceeded``)
    when each of its cases that did not pass failed an assertion: in the test, or after it (a
    fixture that asserts its count once the test is over; a test that failed its assertion and
    whose teardown then raised keeps its own failure). One that raised anything else, or whose
    setup raised, never came to count: it could not run (``error``, with the ``error_type`` of the
    first such case), as a timed benchmark that raises. ``told`` gives what an author may be told
    of such a case's error (repair_policy.count_error: the type and, for a file the case could
    not open, ``missing_file``); without it the type alone is kept."""
    if measured.get("reason") is not None:
        return {"status": "inconclusive" if case["criterion"] else "not_measured", **(
            {"reason": measured["reason"]} if case["criterion"] else {})}
    def state(run):
        if run.get("status") not in {"passed", "failed"} or not isinstance(run.get("case_status"), dict):
            return run.get("status") if run.get("status") in _UNUSABLE else None
        if run.get("tripwire") == "tripped":
            return "failed"  # a report that turns failures into passes: no case of it passed
        found = [status for name, status in run["case_status"].items() if _function(name) == case["function"]]
        return "missing" if not found else "passed" if all(status == "passed" for status in found) else \
            "failed" if any(status in {"failed", "errors"} for status in found) else "missing"

    before, after = state(measured["original"]), state(measured["candidate"])
    if not case["criterion"]:
        return {"status": "measured" if after in {"passed", "failed"} else "not_measured"}
    if before != "passed":
        return {"status": "inconclusive", "reason": "original_failed"}
    if after == "passed":
        return {"status": "passed"}
    if after == "failed":
        run = measured["candidate"]
        errors = run.get("case_errors") if isinstance(run.get("case_errors"), dict) else {}
        for name, status in run["case_status"].items():
            error = errors.get(name) if isinstance(errors.get(name), dict) else {}
            kind = error.get("type") if isinstance(error.get("type"), str) else None
            # An assertion that failed in the test or after it is the test's verdict; one in its setup is not.
            asserted = kind in _ASSERTED and error.get("phase") != "setup"
            raised = not asserted and (status == "errors" or status == "failed" and kind is not None)
            if _function(name) == case["function"] and run.get("tripwire") != "tripped" and raised:
                shown = told(error) if told else {"type": error.get("type")}
                return {"status": "error",
                        **({"error_type": shown["type"][:200]} if isinstance(shown.get("type"), str) else {}),
                        **({"missing_file": shown["missing_file"]} if isinstance(shown.get("missing_file"), str) else {})}
        return {"status": "slower", "reason": "bound_exceeded"}
    if after == "missing":
        return {"status": "slower", "reason": "cases_not_executed"}
    if after == "timed_out":
        return {"status": "timed_out"}
    return {"status": "inconclusive", "reason": _UNUSABLE.get(after, "case_report_missing")}


def _function(case):
    """The test function a reported case belongs to: its name without the file, the class and the
    parameters (``tests/x.py::Class::test_a[1]`` is ``test_a``). The parameters go first: one may
    hold the separator itself (``test_a[a::b]``)."""
    return case.split("[", 1)[0].split("::")[-1]


def _status(benchmarks):
    criteria = [item["status"] for item in benchmarks if item["criterion"]]
    if not criteria:
        return "no_criteria"
    if any(status in {"slower", "error", "timed_out"} for status in criteria):
        return "failed"
    if "inconclusive" in criteria:
        return "inconclusive"
    return "passed"


def _summary(benchmarks):
    criteria = [item for item in benchmarks if item["criterion"]]
    slower = [item["slower_percent"] for item in criteria if item["status"] == "slower" and "slower_percent" in item]
    return {"benchmarks": len(benchmarks), "criteria": len(criteria),
            **{status: sum(1 for item in criteria if item["status"] == status)
               for status in ("passed", "slower", "error", "timed_out", "inconclusive")},
            "not_criteria": len(benchmarks) - len(criteria),
            "widened": sum(1 for item in criteria if item.get("widened")),
            "largest_slower_percent": max(slower) if slower else None}
