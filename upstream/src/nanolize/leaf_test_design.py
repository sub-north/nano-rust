# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Design structured leaf tests with sound outputs.

Owner-authorized runners read the original in private copies and return bounded
JSON. Only the harness writes test files, builds checks from the owner's template
and runs them, through a baseline captured with ``check_validation``. Accepted
tests are committed to a new branch nanolize/contracts-<id> of the caller's
repository; its checkout, index and other branches are never touched.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import fnmatch
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath

from . import benchmark_generators
from . import capability_verification as scoped
from . import dependencies
from . import design_sessions
from . import design_static
from . import design_static_es
from . import ecosystems
from . import effort_runner
from . import es_bench
from . import es_benchmarks
from . import es_modules
from . import extension_knockout
from . import graph_contract
from . import languages
from . import performance as kernel
from . import verification as core
from .capabilities import CHECK_DIRECTORIES, plan_capabilities
# The rules a designed file obeys before it runs are a module of their own, which is also the program a
# designer runs on its drafts (design_static): these are its names as this module has always had them.
from .design_static import FORBIDDEN_CALLS_TEXT, FORBIDDEN_IMPORTS, MAX_CONTENT_BYTES, MAX_NAME, MAX_NAMED
from .design_static import collected as _collected
from .design_static import count_functions as _count_functions
from .design_static import refused_import as _refused_import
from .design_static import scenario_functions as _scenario_functions
from .design_static import static_reasons as _static_reasons
from .design_static import usable_scenarios as _usable_scenarios
from .knowledge import _text as knowledge_text
from .leaf_assignment import DESIGNED_DIRECTORY, DESIGNED_TESTS
from .leaf_coverage import awaiting_knockout, leaf_coverage
from .check_executor import NO_GPU
from .leaf_test_validity import (BREAKS_IMPORT, NOT_RUN, WITHHELD, kept_sources, requested_policy, selected_leaves,
                                 test_problems, validate_policy, withheld)
from .leaf_test_validity import build_shells, leaf_languages, own_sources  # a leaf's own files and its language: said once, there
from . import prompts
from . import scenarios
from .repository import (DESIGN_TREES, OWN_BRANCH, checkout_root, collect_snapshot, git_source, git_worktree,
                         repository_beside, run_git)

MAX_TESTS = 8  # per leaf and round
# What a designer is told after its answer (a refusal's sentence, a note) is an entry of the prompt catalog,
# under the name it has in this module: NO_FILE, SHARED_NOTE, ... Each is read when it is asked for, as
# ``TOLD.NAME`` here and as ``leaf_test_design.NAME`` from outside, and never when this module is imported,
# so that a catalog that cannot be used stops the step that needs a text and nothing before it. A name
# stands for what it always was: a sentence, a code with its sentence, or a table of them, and a place the
# caller fills (%s, %d, {cause}) is where the entry has its slot.
_READERS = {}


def _told(function):
    """Register ``function``, which reads one such text, under its name without the underscore."""
    _READERS[function.__name__[1:]] = function
    return function


class _Told:
    def __getattr__(self, name):
        try:
            return _READERS[name]()
        except KeyError:
            raise AttributeError(name) from None


TOLD = _Told()


def __getattr__(name):
    if name in _READERS:
        return _READERS[name]()
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


MAX_EXTERNAL_NAMES = 3000  # of a graph-contract manifest, in each list a designer's payload holds
# In a designer's workspace: every name of the external contract, one a line. The payload holds the
# leaf's own names and an overview of the others; a private directory no repository file can be in.
EXTERNAL_NAMES_FILE = ".nanolize/external-names.txt"
# Sessions of the leaf runner that run at once where nothing says how many: the reviewers of a review
# that is run without a design (_review's default). A design runs one session for each of its targets
# unless the owner's policy says how many (runner_workers; _workers). A session waits for its model most
# of the time: in one detectron2 job a designer spent a fifth of its time in commands of its own, and four
# at once took 102 minutes for 18 leaves whose sessions took 10 to 30 minutes each.
WORKERS = 8
MAX_WORKERS = 32  # the most a design runs at once without the owner's word: what the policy lets an owner name
REVIEW_BATCH = 8  # designed test files one reviewer reads; more are reviewed by several reviewers at a time
MAX_PACKAGES = 400  # distributions of the test environment that a reviewer is told (_installed)
MAX_LEFT_OUT = 40  # labels of the capabilities a job leaves out that a designer's payload names (_left_out)
MAX_KEPT_FILES = 100  # files of a leaf the job keeps as the original's that its designer's payload names
MAX_PACKAGE = 100  # characters of each, name and version
DESIGNER_SECONDS = 1800.0  # a job's designer for one leaf: reading a large leaf takes long
# A job's other sessions of the leaf runner, the reviewers of designed tests (one reads up to REVIEW_BATCH files,
# each as long as a designer made it). They had the leaf runner's own 900 s, of which its adapter keeps 45: in two
# jobs on tqdm whose runner reasoned at its highest level the reviews of designed tests that ended took 742 to
# 807 s, and four of nine were stopped at 855 s and lost every file of theirs. A level lower the longest review
# took 651 s. The limit is no estimate of the work: it ends a session that hangs, so it is the designer's.
SESSION_SECONDS = DESIGNER_SECONDS
MAX_DRAFTS = 2 * MAX_TESTS  # files of a session that ended without its answer that a finishing session is given
# How often a trial runs each light file of a design that tries its files as their designers end (design_tests'
# ``waves``), where the job's policy repeats less: such a design's accepted files do not run once more together
# before they are committed, and a trial is where a file that varies can still go back to its designer.
TRIAL_REPETITIONS = 7
# How a designer's session ended when the files it left are worth a finishing session: it was stopped
# at its limit (by the harness, or by its own adapter a little earlier, which exits non-zero), or its
# answer was missing, too long or not what the schema asks. Never a session whose processes are not
# known to have ended (cleanup_pending), nor one that never started (design_deadline).
UNANSWERED = frozenset({"timeout", "failed", "invalid_result", "output_limit"})
# What a designed file is known by where its owner looks at it (a design's record, the run page): its test
# functions, or a scenario file's cases (design_tests' ``names``). At most MAX_NAMES of them, each cut at
# MAX_LISTED_NAME characters. No author is given them.
MAX_NAMES = 500
MAX_LISTED_NAME = 200
# A designed test file is its tests and nothing beside them: an answer lists the file and its labels. (It
# also carried facts, statements of what its assertions pin, written for an author who could not read the
# original. An author reads the original's source now, so nothing is written for it, and nothing but the
# tests themselves is gated or reviewed.)
_STRINGS = {"type": "array", "maxItems": 100, "items": {"type": "string", "maxLength": 100}}
DESIGN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["tests"], "properties": {"tests": {
    "type": "array", "maxItems": MAX_TESTS, "items": {
        "type": "object", "additionalProperties": False,
        # ``content`` may be left out: the file is then read from the session's workspace, where the
        # designer wrote and ran it (_content). Saying eight files' text again took minutes of a session.
        "required": ["path", "features", "knowledge_ids"],
        "properties": {"path": {"type": "string", "maxLength": 300},
                       "content": {"type": "string", "maxLength": MAX_CONTENT_BYTES},
                       "features": _STRINGS, "knowledge_ids": _STRINGS}}}}}
_VERDICT = {"accept": {"type": "boolean"}, "reason": {"type": "string", "maxLength": 2000}}
# What a reviewer may name as the ground of a veto (a verdict's ``ground``): the one word for what the veto
# rests on most. Each word names a ground that the instructions of some review state; a review is given, in
# this order, the words whose ground its own instructions state for its files (_ground_words), and the
# words alone: what a ground is stands where both the designer and the reviewer read it. The class of a
# veto could not be counted: a verdict was a path, a yes or no and a sentence. A test of packaging and the
# rules on devices have words of their own, so that those vetoes are counted apart. The field is optional and
# any value is an answer where the answer is read (a record of before this has none; two words, a list or a
# word that is not on the list cost nothing, and whoever counts takes what it finds): an answer that is
# invalid costs every verdict of the review. Its schema is therefore empty, and a runner is handed it as a
# string: effort_runner.given says why, and what declaring every type cost. No designer is given it.
GROUNDS = ("tautological", "implementation_detail", "not_public", "docstring", "identity_or_type", "machine", "device",
           "packaging", "not_deterministic", "original_test", "performance", "earlier_reason", "other")
REVIEW_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdicts"], "properties": {"verdicts": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["path", "accept", "reason"],
                               "properties": {"path": {"type": "string", "maxLength": 300}, **_VERDICT,
                                              "ground": {}}}}}}
# Scenario files of a designer's answer, beside its tests (scenarios): each holds functions that only
# give inputs, and a function is one case, known by the function's name (scenarios.case_name). Nothing
# is written about a case: no description, and no review of its name. The list is optional: an answer
# without it has none.
MAX_SCENARIOS = MAX_TESTS  # per leaf and round, where the answer holds no test: the two kinds share MAX_TESTS


@_told
def _TOO_MANY():
    return ("too_many_files", prompts.render("test_designer.feedback.answer.too_many_files", most="%d" % MAX_TESTS))


# Characters of a measured function's docstring: what work is measured. An author whose code is slower is told
# that sentence cut at as many (performance_evidence.MAX_SENTENCE).
MAX_MEASURED_DESCRIPTION = 300
# Original tests given to a designer to migrate (design_tests' ``migrate``): a file of its answer names
# the ones it stands for (``migrates``), and the answer the ones it leaves out whole because nothing of
# them is public behavior (``excluded``) and the ones whose public behavior it could not check where it
# runs (``unverifiable``), each with why.
# One session is given at most MAX_MIGRATIONS of them (its answer is bounded by it too); a leaf with more
# has several sessions in a round, each with its own batch (design_tests).
MAX_MIGRATIONS = 40
MAX_REASON = 300  # characters of the reason an original test is left out for
# The marks an original test to migrate may carry (_clock_marked): what its own file shows it to depend on
# that no public interface gives a test. Its designer reads them in ``migration``, and the reviewer of a
# file that stands for the test in the file's entry (``marked``).
CLOCK_MARKS = ("internal_clock", "internal_helper", "library_clock", "shared_clock", "autouse_clock")
# The state, among the tests that were not migrated (design_tests' ``not_migrated``), of a test with an
# internal clock that was settled before any designer read it: the owner's choice (the policy's
# internal_clock_tests), and what its record says of why.
CLOCK_SETTLED = "internal_clock_unattempted"
CLOCK_SETTLED_REASON = ("The owner's setting leaves a test with an internal clock unverified without a designer's "
                        "attempt where the interface of its capability shows nothing a test could make time pass "
                        "through. The clock was seen by: %s")
# What an interface names, beside a clock, that a test can make time pass through: how time is paced.
PACE_WORDS = ("interval", "delay", "rate", "timeout", "period", "frequency", "wait", "ttl", "duration", "second",
              "minute", "hour", "expir", "max_age", "deadline", "backoff", "every", "after", "millis")
_ORIGINALS = {"type": "array", "maxItems": MAX_MIGRATIONS, "items": {"type": "string", "maxLength": 1000}}
DESIGN_SCHEMA["properties"]["scenarios"] = {"type": "array", "maxItems": MAX_SCENARIOS, "items": {
    "type": "object", "additionalProperties": False, "required": ["path", "features", "knowledge_ids"],
    "properties": {"path": {"type": "string", "maxLength": 300},
                   "content": {"type": "string", "maxLength": MAX_CONTENT_BYTES},
                   "features": _STRINGS, "knowledge_ids": _STRINGS, "migrates": _ORIGINALS}}}
DESIGN_SCHEMA["properties"]["tests"]["items"]["properties"]["migrates"] = _ORIGINALS
# A test or scenario file may say that it needs GPUs (``gpus``: how many; nothing or 0 for a file that needs
# no device): its check then asks for them wherever the job runs it. Any integer is an answer, so that a wrong
# number costs its file and not the answer: the gate holds it to MAX_DESIGNED_GPUS (_gpu_reasons).
MAX_DESIGNED_GPUS = 8
for _kind in ("tests", "scenarios"):
    DESIGN_SCHEMA["properties"][_kind]["items"]["properties"]["gpus"] = {"type": "integer"}


# Why a file that asks for GPUs is refused before it runs where none can be had for this design's files.
@_told
def _GPU_NOT_OFFERED():
    return ("gpu_not_offered", prompts.text("test_designer.feedback.answer.gpu_not_offered"))


# The same code where some can be had and the file asks for more (%d: what it asks for, and what can be had).
@_told
def _GPU_FEWER():
    return prompts.render("test_designer.feedback.answer.gpu_fewer", asked="%d", most="%d")


_SET_ASIDE = {"type": "array", "maxItems": MAX_MIGRATIONS, "items": {
    "type": "object", "additionalProperties": False, "required": ["test", "reason"],
    "properties": {"test": {"type": "string", "maxLength": 1000},
                   "reason": {"type": "string", "minLength": 1, "maxLength": MAX_REASON}}}}
DESIGN_SCHEMA["properties"]["excluded"] = _SET_ASIDE
DESIGN_SCHEMA["properties"]["unverifiable"] = _SET_ASIDE  # optional, as excluded is: an answer without it names none
# The verdicts of the reviewer that reads the tests a designer left out whole (_review_exclusions).
EXCLUSION_REVIEW_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdicts"], "properties": {
    "verdicts": {"type": "array", "maxItems": MAX_MIGRATIONS, "items": {
        "type": "object", "additionalProperties": False, "required": ["test", "accept", "reason"],
        "properties": {"test": {"type": "string", "maxLength": 1000}, **_VERDICT}}}}}
# Performance files of a designer's answer (its ``performance``), only in a job whose owner turned
# performance acceptance on (performance.py): benchmark files (kind "time": bench_ functions that only run
# a workload, which the harness times) and count files (kind "count": pytest files whose tests assert how
# much work the leaf does). They are written beside the leaf's tests; design_tests gives them back apart
# (a count file's check then enters the manifest marked as one, a benchmark file is no check of it).
# A job without the setting asks with DESIGN_SCHEMA itself.
PERFORMANCE_FILE = {kind: re.escape(prefix) + r"[a-z0-9_]+\.py" for kind, prefix in kernel.PREFIXES.items()}
PERFORMANCE_DESIGN_SCHEMA = copy.deepcopy(DESIGN_SCHEMA)
# The list may be as long as the tests': more than performance.MAX_FILES are refused one by one, not the answer.
PERFORMANCE_DESIGN_SCHEMA["properties"]["performance"] = {"type": "array", "maxItems": MAX_TESTS, "items": {
    "type": "object", "additionalProperties": False, "required": ["path", "kind"],
    "properties": {"path": {"type": "string", "maxLength": 300},
                   "content": {"type": "string", "maxLength": MAX_CONTENT_BYTES},
                   "kind": {"type": "string", "enum": list(kernel.KINDS)}, "features": _STRINGS}}}
PERFORMANCE_DESIGN_SCHEMA["properties"]["performance_none"] = {"type": "string", "maxLength": MAX_REASON}
# Under scope "declared" (performance.py) a benchmark file measures claims of the owner's setting, and its
# entry of the answer says for every bench_ function which one (``claims``): beside the file, so that
# nothing has to be read out of a comment. The entry may still say kind "count": such a file is refused
# with its reason, not the whole answer with it.
CLAIMED_DESIGN_SCHEMA = copy.deepcopy(PERFORMANCE_DESIGN_SCHEMA)
# The list and its texts are bounded loosely, as the list of files is: a file with more functions than
# a file may hold, and a claim's sentence where its id belongs, are refused file by file with a reason
# their designer reads (too_many_benchmark_functions, benchmark_without_claim), not the answer whole.
CLAIMED_DESIGN_SCHEMA["properties"]["performance"]["items"]["properties"]["claims"] = {
    "type": "array", "maxItems": 200, "items": {
        "type": "object", "additionalProperties": False, "required": ["function", "claim"],
        "properties": {"function": {"type": "string", "maxLength": 1000}, "claim": {"type": "string", "maxLength": 1000}}}}


@_told
def _TOO_MANY_PERFORMANCE():
    return ("too_many_performance_files",
            prompts.render("test_designer.feedback.answer.too_many_performance_files", most="%d" % kernel.MAX_FILES))


# What a designer (and the owner's record) is told after the code of a knockout that measured nothing:
# it only broke importing, or the test runner itself broke.
@_told
def _KNOCKOUT_NOTES():
    return {
        "import_only_knockout_failure": (prompts.text("test_designer.feedback.knockout.import_only_knockout_failure"),),
        "knockout_runner_error": (prompts.text("test_designer.feedback.knockout.knockout_runner_error"),),
        "knockout_breaks_import": (prompts.text("test_designer.feedback.knockout.knockout_breaks_import"),)}


# The same for a design of vitest files (design_tests' ``written``), where Python's words (a class body, a
# decorator, a module being imported) name nothing the file has. How such a file loses its cases: COSTS_CASES.
@_told
def _ES_KNOCKOUT_NOTES():
    return {
        "import_only_knockout_failure": (
            prompts.text("test_designer.feedback.knockout.vitest.import_only_knockout_failure"),),
        "knockout_breaks_import": (prompts.text("test_designer.feedback.knockout.vitest.knockout_breaks_import"),)}


# Before the first of them, for a file whose text shows calls of the project in the places where, under the
# design's runner, a knocked-out function throws before a test ran (_es_calls_while_loaded with the places of
# COSTS_CASES; %s: the calls).
@_told
def _ES_LATE_NOTE():
    return prompts.render("test_designer.feedback.knockout.vitest.late", calls="%s")


# After no_behavioral_knockout_failure, for a file whose text shows calls of the project outside the callbacks
# of its tests (%s: the calls): the note itself says why what they computed shows nothing of the leaf.
@_told
def _ES_LOADED_NOTE():
    return prompts.render("test_designer.feedback.knockout.vitest.loaded", calls="%s")


# What the designer of a leaf with functions in a file it shares with other capabilities is told after
# no_behavioral_knockout_failure: which functions the knockout replaced there (%s: file:function, ...).
@_told
def _SHARED_NOTE():
    return prompts.render("test_designer.feedback.knockout.shared", functions="%s")


# What the designer of a leaf whose own files a preparation recipe builds from is told after
# no_behavioral_knockout_failure, where the file also passed without what was built (%s: the entries withheld).
@_told
def _WITHHELD_NOTE():
    return prompts.render("test_designer.feedback.knockout.withheld", entries="%s",
                          call_built=prompts.text("test_designer.feedback.knockout.call_built"))


# What the designer of a leaf that is knocked out through its built extension module is told after
# no_behavioral_knockout_failure (%s: the modules whose functions raised; extension_knockout): what the run
# showed, and the ways a file passes there that the run does not tell apart (the designer's paragraph on
# this knockout names the same ones).
@_told
def _EXTENSION_NOTE():
    return prompts.render("test_designer.feedback.knockout.extension", modules="%s",
                          call_built=prompts.text("test_designer.feedback.knockout.call_built"))


# What the designer of a leaf with files the job keeps as the original's is told after
# no_behavioral_knockout_failure (%s: the files; leaf_test_validity.kept_sources says why no knockout touches them).
@_told
def _KEPT_NOTE():
    return prompts.render("test_designer.feedback.knockout.kept", files="%s")


# The same after the knockout of a leaf's JavaScript and TypeScript files, for the code of them that the
# knockout left as it is (the pair's ``unreplaced``, without the signatures that hold no code; %s: what was left).
@_told
def _UNREPLACED_NOTE():
    return prompts.render("test_designer.feedback.knockout.unreplaced", code="%s")


# What a designer is told after NOT_RUN, with the knockout pair's reason as {cause}: no knockout gave a verdict on
# the file, so nothing is known of its strength, and stronger assertions are not what is asked for.
@_told
def _NOT_RUN_NOTE():
    return prompts.render("test_designer.feedback.knockout.not_run", cause="{cause}")


# What a rejection says after check_executor.NO_GPU: the file asked for GPUs and the batch it was tried in got
# none. The trial is the one place that finds out whether a GPU can really be had where the files run, so the
# rounds after it are told that none can (design_tests).
@_told
def _NO_GPU_NOTE():
    return prompts.render("test_designer.feedback.trial.no_gpu",
                          unknown=prompts.text("test_designer.feedback.trial.nothing_known"))


# Why a designed file is refused that left the project other than it found it (_trial, _leaving), and what its
# rejection says after the files it names: the job runs an accepted test in the original's worktree, whose seal
# binds every file there, beside the original's checks.
LEAVES_FILES = "leaves_files"
# Why a file is refused that passes on the original and fails on the original without the capabilities the
# job leaves out (the job's scope baseline tree, scope_baseline): it reaches into a removed capability, so no
# candidate of the job could pass it. It goes back to its designer once, as a reviewer's veto does.
OUT_OF_SCOPE = "fails_without_removed_capabilities"
RETURNED = frozenset({"reviewer_veto", OUT_OF_SCOPE})  # the refusals that go back to the designer once
# The refusals of a test or scenario file that are no reason for a rework (design_tests): nothing was found
# wrong with the file that a correction could meet. It was too late to try it, or nothing runs a scenario file.
# Nor did a correction help where the programs that build a compiled file were not there (TOOLCHAIN_MISSING).
UNREWORKED = frozenset({"design_deadline", "scenarios_not_offered", "toolchain_not_available"})
# What a refusal says of a file that failed on the original (_trial): at most so many distinct errors of its run.
MAX_FAILURE_ERRORS = 3
# How a leaf ends for which no designer is asked again because every file a round tried of it failed on the
# original for something that is not there where the job's checks run, while the original's own code asks
# for it (_environment_lacks): its status among the runner failures.
ENVIRONMENT_MISSING = "environment_missing"


@_told
def _LEFT_NOTE():
    return prompts.render("test_designer.feedback.trial.leaves_files", directory=prompts.text("test_designer.feedback.trial.leaves_files.pytest"))


# The same for a design of vitest files, which have no fixture of that name.
@_told
def _ES_LEFT_NOTE():
    return prompts.render("test_designer.feedback.trial.leaves_files", directory=prompts.text("test_designer.feedback.trial.leaves_files.vitest"))


NOT_A_FILE = "(something that is not a file)"  # what _leaving names for a tree that holds what no seal binds


# Why a file an answer lists without its content is refused: nothing to read at that path.
@_told
def _NO_CONTENT():
    return ("no_content", prompts.text("test_designer.feedback.answer.no_content"))


# What a leaf's next request says, in its feedback, after a round whose answers for the leaf said nothing
# at all (no file, and no original test left out): without it the request was the same one again, and one
# designer answered both rounds of a job with nothing.
@_told
def _NO_FILE():
    return ("no_file", prompts.text("test_designer.feedback.answer.no_file"))


# What a leaf's next request says, in its feedback, where every case that the knockout of the leaf made fail in
# its accepted files expects an error (_killed_by_errors), while a round may still follow: a note without a path,
# never a refusal (design_tests says why such files are valid tests, and what follows the note).
@_told
def _ERROR_CASES():
    return ("error_cases_only", prompts.render("test_designer.feedback.answer.error_cases_only", forms=
        prompts.text("test_designer.feedback.answer.error_cases_only.pytest")))


# What a pytest file may call, beside what a raises block caught, in an assertion that is on the caught error alone.
ERROR_READERS = frozenset({"str", "repr", "isinstance", "issubclass", "type", "len", "getattr", "hasattr", "any", "all",
                           "tuple", "sorted"})


# The same for a design of vitest files.
@_told
def _ES_ERROR_CASES():
    return ("error_cases_only", prompts.render("test_designer.feedback.answer.error_cases_only", forms=
        prompts.text("test_designer.feedback.answer.error_cases_only.vitest")))


# What the designer of a vitest file that passed the knockout is told of the cases in it that only expect some
# error (_es_cases; %s: their names): the note itself says why such a case passes with the leaf knocked out.
@_told
def _ES_SOME_ERROR_NOTE():
    return prompts.render("test_designer.feedback.knockout.vitest.some_error", cases="%s")


ERRORS_ONLY = "error_only"  # on a test a trial accepted: every case its leaf's knockout made fail expects an error
RAISES = ("raises", "assertRaises", "assertRaisesRegex")  # how a pytest file says that a call is to raise
LIMITATIONS = ["Designed tests are bounded evidence of the original's behavior, never proof of equivalence.",
               "Private copies are not a security sandbox; runners and checks use the caller's permissions."]


def design_leaf_tests(path, manifest, *, test_template, state_root, check_validation=None, base_ref="HEAD",
                      designer_argv=None, reviewer_argv=None, rounds=2, allow_execution=False):
    """Design tests by hand for every selected leaf of ``manifest`` without a valid test (jobs do it themselves).

    ``test_template`` is the owner's check for one file: argv with {test_file} and
    {junit_path}, optional env, timeout and inputs. The leaves come from validating the
    existing checks with ``check_validation`` (the default policy unless given), except
    those awaiting their knockout (see leaf_coverage.awaiting_knockout); see design_tests.
    Returns the prepared branch nanolize/contracts-<id> and commit, a manifest with the
    new checks, rejections and the leaves still without a valid test,
    those awaiting their knockout included. An accepted file is listed with its test functions,
    or a scenario file's cases (``names``). A test kept as pinned (design_tests) is listed
    among the accepted ones with ``pinned``, and its leaf stays among the remaining targets.
    ``unrevised`` lists the refused files that no designer was asked to correct, and an accepted
    scenario file says which of its functions were taken out (``cut``), as design_tests gives them.
    The later job validates everything again.
    """
    core._require_execution(allow_execution)
    policy = validate_policy(requested_policy(check_validation))
    if policy is None or type(rounds) is not int or not 1 <= rounds <= 5:
        raise ValueError("Test design needs a check_validation policy and 1-5 rounds")
    template = _template(test_template)
    designer = effort_runner.normalize_runner_config({"runner_argv": designer_argv})
    if "designer_seconds" in policy:  # the owner's limit for one designer's session, as in a job
        designer = {**designer, "run_timeout": float(policy["designer_seconds"])}
    reviewer = None if reviewer_argv is None else effort_runner.normalize_runner_config({"runner_argv": reviewer_argv})
    root, base, directory, identity = _setup(path, base_ref, state_root, "tests")
    tree = _private_repository(root, base, directory / "tree")
    plan = plan_capabilities(tree, manifest, excluded=[])  # validates the manifest at base_ref
    manifest = plan["manifest"]
    why = (leaf_coverage(plan, _assess(tree, manifest, policy, directory / "baseline-0.json"))["why_missing"]
           if manifest["checks"] else dict.fromkeys(selected_leaves(plan), ["no_check"]))
    waiting = awaiting_knockout(why)
    targets = [leaf for leaf in why if leaf not in waiting]
    unrevised = []
    served = compiled_designs(plan, tree)
    accepted, rejected, failures, head = design_tests(tree, base, plan, targets, policy, template, directory, identity,
                                                      designer, reviewer, rounds, unrevised=unrevised,
                                                      # A leaf of a compiled language the tree can be built for is
                                                      # asked for files of that language, never for pytest files.
                                                      **({"compiled": served} if served else {}))
    updated = _with_tests(manifest, accepted, tree)
    plan_capabilities(tree, updated, excluded=[])  # the returned manifest must plan at the prepared commit
    branch = None
    if accepted:
        branch = "nanolize/contracts-" + identity
        _git(tree, "update-ref", "refs/heads/result", head)
        _git(root, "fetch", "--quiet", "--no-tags", str(repository_beside(git_worktree(tree))),
             "refs/heads/result:refs/heads/" + branch)
    remaining = sorted(set(why) - {test["capability"] for test in accepted if not test.get("pinned")})
    report = {"schema_version": 1, "operation": "design_leaf_tests", "base_commit": base,
              "status": "no_targets" if not why else "blocked" if not accepted
              else "prepared_with_gaps" if remaining else "prepared",
              "targets": targets, "awaiting_knockout": waiting, "remaining_targets": remaining, "branch": branch,
              "prepared_commit": head if accepted else None,
              "accepted": [{"path": test["path"], "check": test["check"]["name"], "capability": test["capability"],
                            "names": test["names"], **({"pinned": True} if test.get("pinned") else {}),
                            # Only where the weaker knockout validated the file (_trial).
                            **({"knockout": test["knockout"]} if test.get("knockout") else {}),
                            **({"scenario": True} if test.get("scenario") else {}),
                            # The compiled language of the file, where it is of one (design_tests' ``compiled``).
                            **({"language": test["language"]} if test.get("language") else {}),
                            # Such a file that was accepted without a knockout: its leaf has nothing to knock out.
                            **({"knockout_skipped": True} if test.get("knockout_skipped") else {}),
                            **({"gpus": test["gpus"]} if test.get("gpus") else {}),
                            **({"cut": test["cut"]} if test.get("cut") else {}),
                            **({"dropped_labels": test["dropped_labels"]} if "dropped_labels" in test else {})}
                           for test in accepted],
              "rejected": rejected, "unrevised": unrevised, "runner_failures": failures, "limitations": LIMITATIONS}
    return _save(directory, report, updated)


def design_tests(tree, base, plan, targets, policy, template, directory, identity, designer, reviewer=None, rounds=2,
                 deadline=None, start_by=None, covered=(), migrate=None, left_out=None, not_migrated=None,
                 given=None, performance=None, measure=(), measured=None, unrevised=None, scenario_leaves=None,
                 progress=None, scope=None, claims=None, prepared=None, lacking=None, gpu=None, parts=None, removed=None,
                 placed=None, compiled=None, own=None, fallen=None, evidence=(), unreached=None, waves=False,
                 together=True):
    """Design tests for the ``targets`` leaves of ``plan`` in the private repository ``tree`` at commit ``base``.

    ``waves`` (a job in parallel mode that widens): a round does not wait for its last designer before it
    tries a file. The files of the leaves whose sessions have ended are gated, tried and accepted or refused
    while the other designers still write, then those of the leaves that ended meanwhile, and so on: the
    round's trial is several, each of the files that are there, beside the files accepted before it (as a
    later round's trial always ran beside an earlier round's). Each file passes what it passed before, and a
    trial of such a design runs a light file TRIAL_REPETITIONS times where the policy repeats less.
    A benchmark file is timed where the job's checks run. Where a node takes that batch, a wave times its own;
    where it runs on this machine (_timed_here) the designers that still write share the processors with it,
    and a file would be refused as no criterion for their noise: there the benchmark files of a round wait,
    gated, for the settling that follows the round's last session and are timed together then, as every file
    of a round was before (the tests, scenario files and count files of their leaves are settled in their wave).
    In a job that measures what the project declares (scope "declared") they wait wherever they are timed: such
    a job takes a round's files in the owner's order of their claims, each while it fits under its cap, which
    is a question to the round's files together. (Taken wave by wave, the file of a later claim whose designer
    ended first took the room, and the owner's first claim ended without a benchmark.)
    ``together`` False (the same jobs): the accepted files that ran beside files dropped since do not run once
    more together at the end. The capture that follows the design runs every check of the job with them as
    committed, in the original's own tree, which is the same question asked where its answer is kept; of
    1,230 files that the run at the end tried in 24 jobs it dropped none. (The pinned files still run once
    more: they ran beside the files of their round only.)

    ``fallen`` (a dict the caller gives) and ``evidence`` (leaves) are of the compiled leaves (``compiled``):
    where the run that is made before any designer of a compiled language says that no file of that language
    can be built where the job's checks run, the language's leaves are asked as they were before a job
    designed for that language. One that the one command asks (asked: a leaf of Rust or Go source beside
    Python leaves, whose tests go through the binding) is the one command's from there on; the others get no
    designer, with a failure that says why. ``fallen`` then holds, for the language, ``status`` and ``detail``
    of that run, its ``leaves`` and those ``asked_with_the_one_command``. A leaf of ``evidence`` (one that
    is a target only because its valid tests have no knockout evidence, which a design in its own language
    was to give it) is no target any more, and has no failure: it has its valid tests, as it always had.

    ``unreached`` (a dict the caller gives): where that run built, the tree has its first build, and with it
    the answer that some build shells cannot give before one (a CMake shell: which source files the
    configured build compiles). The leaves of the language whose own source no knockout reaches are asked
    again then (compiled_unreached), and one that is named now leaves the compiled leaves as the leaves of a
    language that does not build do: no designer of its language is started for it, it is the one
    command's where that asks it, and else it has a failure with its reason (knockout_units_missing).
    ``unreached`` then holds, for the leaf, what compiled_unreached says of it and whether it is
    ``asked_with_the_one_command``.

    Each round asks one designer per remaining leaf (all of them at once: the policy's
    runner_workers when its owner gives one, else one session for each of the design's targets,
    at most MAX_WORKERS; the reviewers of the design run as many at once), gates the files
    statically, then runs
    them on the original with ``policy``, knocking out only their own leaf as the plan's selection
    makes it, and refuses a file that leaves the project other than it found it (_trial);
    rejections and their reasons feed the next round. A designer writes its files in its workspace and lists
    them in its answer; the text of a file the answer lists without ``content`` is read there
    (_written). Its workspace holds the rules of the gates before a run as a program
    (design_static.SCRIPT, with the leaf's directory and the project's own modules beside it),
    which it is told to run on its files before it answers: a refusal for a private name or
    a forbidden import cost a round, or the file where no round followed. A session that ended without its answer (UNANSWERED: stopped at its limit, or an
    answer that could not be read) and left test files of its leaf in its workspace is followed
    by one finishing session, a fresh designer that starts with those files and names them in
    ``drafts``; its answer stands for the leaf's in that round, and the runner failure of the
    first session says how many files it left (``drafts``), a failed finishing session that it
    was one (``finishing``). An optional independent reviewer may veto accepted
    tests (see _review); tests it did not review are dropped too. Tests that ran beside files
    later dropped run again together until the set is valid as committed. ``deadline`` (epoch
    seconds) bounds every run. With ``start_by`` (a job gives both), no round and no designer
    starts after it, and what a started round wrote is still tried and reviewed until
    ``deadline``: the time between the two is for finishing, so a round that ends late loses
    nothing it wrote, and its end is kept for the review (a reviewer's timeout, or half of that
    time when it is shorter), which no trial runs into. Without it, no round or trial starts
    once less time remains than the reviewer's timeout. A round or a designer too late to start
    is a design_deadline runner failure for its leaves. A leaf is asked whatever its existing
    checks showed; when every file designed for it in a round only broke importing with the
    leaf knocked out (BREAKS_IMPORT: the project itself needs the leaf to import), no later
    round asks for it, which is recorded as a runner failure of that status.

    A reviewer's veto goes back to the designer once: when the review leaves a leaf without
    an accepted test (it vetoed a valid file of the leaf, or a surviving one and accepted no
    other of the leaf), vetoed a file that stood for original tests which are open again
    for it (also where the leaf keeps other accepted files: the rounds took those tests for
    done while their file passed its trial, so no round asked for them), or vetoed a valid
    test or scenario file of a leaf that keeps another accepted test, and a round may still
    start (the bound every round has), one more round, numbered ``rounds`` + 1, asks those
    leaves again with the reviewer's reasons as the feedback a refused file gets, and what it
    writes is tried, knocked out and reviewed (in ``review-2``) like any round's. No round
    follows that second review. A round that is due and too late to start is a
    design_deadline runner failure, as for any round. Each review is told of every file what the
    knockout of its leaf showed (the payload entry's ``knockout``), and the second one, a fresh
    session, the reasons of the first review that a file answers (``earlier_vetoes``: noted, _review),
    and for a file at the path of a refused one which of its functions did not change since
    (``unchanged``, _unchanged): what a reason calls sound holds of those alone.

    A leaf that keeps an accepted test is asked in that round for a revision (the payload's
    ``wanted``: "revision"): its one session finds the vetoed files in its workspace as the
    reviewer read them (``revise`` lists them, at most MAX_TESTS, what an answer may list),
    reads the reviewer's reason for each and no older refusal of a test, and writes no new test.
    It is given no original test, but for the ones its vetoed files stood for that are open
    again: those are its ``migration``, with the instructions on migration, so that a corrected
    file stands for them again (an answer's ``migrates`` counts only for tests its session was
    given). Such a leaf takes the ordinary session described below instead where that cannot
    be one revision: it has more vetoed files than a session corrects, the tests open again are
    more than one session is given (MAX_MIGRATIONS), or one of them was reopened by the veto of a
    file that only survived its knockout, which no revision corrects. (Before, every leaf whose
    vetoed file stood for an original test took the ordinary session: it was asked for tests
    and scenario files as a leaf without any, and in the series of 2026-11-24 the four such
    sessions wrote four new files beside the five they started from.) It is asked for
    performance files beside them only where the same review vetoed the leaf's performance
    file. A failure of such a session is marked ``revision`` among the runner failures: its
    leaf has a valid test. (Before, such a leaf
    was not asked again: the review judges a file whole, so one thing a reviewer found
    wanting cost every test of its file, and no designer ever read why. In
    one job on tqdm 14 of the 17 vetoed files were dropped so, with 204 tests and scenario
    functions; 21 of the cases they held showed a difference in what the job delivered.)

    Every other session that is asked again about a leaf starts from the leaf's earlier files
    too: a later round after a file was refused before it ran or by its trial, the round after
    a review that left the leaf without an accepted test, or that vetoed a file which stood
    for original tests where the leaf takes no revision. Each refused file of the leaf's earlier answers that the session's
    feedback speaks of is in its workspace as it was when it was last refused (as it ran, for
    one that passed the gates before a run; as the reviewer read it, for a vetoed one; else as
    its answer gave it), at its own path, which is free again, and the payload names them
    (``earlier_files``, beside ``feedback``, which gives the reasons as before). The
    instructions say to correct a file where its reasons can be met by a correction and to
    write another where they cannot. What the session is asked for does not change: a leaf
    without a valid test is asked for tests, original tests that are open are given, and an
    answer that does not list an earlier file leaves it unread. At most MAX_TESTS files, what
    an answer may list: the ones refused last first, and of those the first by path. Only
    files of the kinds the session is asked for (no test for a session that is asked for
    performance files alone; a revision has its tests in ``revise`` and gets only a refused
    performance file this way, where it is asked for one; no scenario file where none is
    asked for, no benchmark file where nothing starts one and no count file in a job that
    measures what the project declares, which no correction could have accepted), only at a
    path a file of the leaf
    may have (directly in its own directory, never where the tree holds something), and each
    to one session: a leaf with several sessions in a round gives a file to the first whose
    feedback speaks of it, and tells the others that its path is taken (``existing_paths``).
    A file that was listed without anything to read, or whose text no file can hold, is not
    among them. A session that ended without its answer and left an earlier file as it was
    given has left no file to finish. (Before, such a session read a path and the reasons and
    wrote the file again from nothing: in one measurement on tqdm a rework took 11 min 16 s
    that way and 7 min 38 s from its file.)

    A round also asks a leaf that needs nothing else (it has an accepted test, no original test
    of it is open and no performance file is owed) when the round before refused test or
    scenario files of it, before they ran or by their trial, for something a correction can meet
    (any reason but UNREWORKED): a rework. Its one session starts from those files
    (``earlier_files``, as any session that is asked again), reads their refusals and no other,
    and is asked for nothing new (the payload's ``wanted``: "rework"); what it returns is tried
    like any round's. A failure of such a session is marked ``revision`` among the runner
    failures, as that of a session which corrects vetoed files is: its leaf has a valid test.
    (Before, a round asked only the leaves that lacked something, so a leaf that had one file
    accepted lost every other file its round refused, and no designer read why: in the series of
    2026-11-24 that was 12 of the 13 refused files nobody was asked to correct, with 266 tests
    and scenario functions.)

    A knocked-out function raises, so a case that expects another error fails with its leaf
    knocked out whatever the leaf returns: a file of such cases alone is a valid test, and
    nothing in it would notice a wrong result. A rule against such files would also judge the
    original's own tests and leave a leaf that only rejects input without any, so there is none.
    Instead, while a round may follow, a leaf that was asked for tests and whose accepted test
    files all kill only by cases that expect an error (_killed_by_errors, read from each file's
    text: what cannot be laid to the text counts as not known, and gives no note) is asked once
    more: its next request holds a note without a path (ERROR_CASES; for vitest files
    ES_ERROR_CASES) that asks for a file whose tests assert what the leaf returns for input it
    accepts, or for no file where rejecting input is all the leaf does. The accepted files stay
    whatever that session answers, its failure is marked ``revision`` (the leaf has its valid
    test), and no leaf is told twice. A session that exists only for the note is queued behind
    the first sessions of the other leaves; a leaf that also owes a performance file is asked
    for tests beside it in that round; and no file of that round marks its leaf as one whose
    import breaks. A vitest file that passed the knockout is told which of
    its cases only expect some error (ES_SOME_ERROR_NOTE, where the why stands).

    A leaf whose public behavior is data made at import, or names it passes on, has tests no
    knockout of function bodies can fail. So that what such tests showed is not thrown away, a
    leaf that ends the rounds without a valid test has the files of its last round that passed
    every gate but the knockout, which they survived (_trial), reviewed like accepted ones (its
    last round is the last in which a file of the leaf was tried: a later one that answered with
    nothing, or with files refused before they ran, replaces nothing). They are reviewed beside
    the accepted tests for every leaf, since a leaf may lose its accepted test to that review or
    to the run of the tests together, and kept only for the leaves that end without one. What
    the reviewer accepts is then kept as a pinned test: committed and returned with the accepted ones,
    marked ``pinned`` (the test and its check). It is a frozen behavior check and
    no valid test: its leaf stays without one (leaf_test_validity.PINNED). Only for a
    graph-contract manifest, where the gate before the trial showed that the file enters through
    the external contract alone, and only with a reviewer. Pinned tests run once more as
    committed, in a run of their own, and one that no longer passes the gates it passed is
    dropped. One that now fails by behavior with its leaf knocked out stays, and stays pinned:
    it is not promoted to a valid test. It survived the same knockout in its round and was
    reviewed as a test without that evidence; two runs that disagree are no evidence that it
    depends on the leaf, and the job's baseline, which knocks every check out again, gives it
    the same reason whatever it finds (leaf_test_validity.leaf_tests).

    A leaf may have nothing a knockout can replace: it alone owns no Python file among the
    selected capabilities, or its own files define no function (a program that is statements
    only, a module of data). The trial accepts a file of such a leaf that passes the other steps
    (leaf_test_validity.discriminates), and its designer is told so: the payload says
    ``knockout``: "none" (_nothing_to_knock_out), which the instructions explain. For a
    graph-contract manifest the payload also lists the programs the contract fixes for the leaf
    (``leaf_programs``, graph_contract.program_paths), which a test runs with runpy. A round
    whose answers for a leaf said nothing at all (no file, no original test left out) is said in
    the leaf's next request (NO_FILE in ``feedback``, an entry without a path, which every
    session of the leaf reads), so that request is not the same one again.

    In a design of vitest files on a graph-contract manifest, a leaf (none of ``compiled``) gets no designer where its
    contract fixes no export, states it in words that no import of a designed file takes up
    (_beyond_imports), no file that holds a listed export loads a file of it (_loaded_by_exports)
    and its own files have something a knockout replaces: no file could call its functions, so
    none could be shown to be a valid test of it. It is a runner failure of status NO_EXPORT in round 1, with why
    (``detail``), as a leaf of another ecosystem is; no file of it is tried, so none is kept as a
    pinned test either, and the leaf ends the freeze without a valid test, where the owner's
    policy for such capabilities decides (untested.py).

    Beside tests a designer may write scenario files (scenarios; its answer's ``scenarios``): files
    that only give inputs, whose checks compare what each function shows with what the original
    showed. They are offered where the owner's command for a test file starts a Python
    interpreter (scenario_launch) and the policy does not turn them off (``scenarios`` false).
    A scenario file goes through the same steps as a test file: the gates before it runs
    (_scenario_reasons), the trial with its leaf's knockout, the review, and the rules for a
    pinned file. It is returned among the accepted tests, marked ``scenario``, with the cases
    its trial recorded on the original (``cases``: the names of its functions, _record_scenario),
    and a leaf it is valid evidence for has a valid test. A function is one case and is known
    by its name alone: nothing is written about it, and no docstring is read. A scenario
    function the harness cannot use (its form is wrong, or its name is none a case may have,
    scenarios.case_name) is taken out of the file before the gates, and the file goes on with
    its other functions (_usable_scenarios); the accepted file says which were taken out
    (``cut``), and a later session of the leaf is told. (Before, one such function refused
    the whole file.)

    ``covered`` are targets that have their valid tests already. Such a leaf is asked for two
    things only: for scenario files alone, when the policy's ``scenarios`` is "all" and they are
    offered, until one is accepted; and for the original tests it is given to migrate.
    ``scenario_leaves`` names the covered leaves that are asked for scenario files (None: every
    one of them, as a design of all targets asks). A caller whose design is one of several calls
    of a job (execution._freeze_designed_tests) names them: a leaf may be covered for its original
    tests to migrate or for its performance files alone, and one that was not named for scenario
    files, or was given them by an earlier call, is not asked for them here.

    ``migrate`` ({leaf: [{"test", "reason", "names"}]}, migration_targets) gives a leaf's
    designer original tests that could not stay in acceptance as written: their places, why each
    needs migration and the names beyond the contract it uses (``migration`` in the payload).
    Before any is given out, each is read where it stands, with what it uses of its own file,
    for a clock or a helper inside the project (_clock_marked; nothing is run): a test that
    advances time through a private attribute, a time source it replaces or a simulated clock
    of its file has no public way to do that, and a designer that kept its steps wrote real
    waits, which every later run of the file repeats. Such a test's entry also holds
    ``internal_clock`` and ``internal_helper`` (the names it was seen by, each key only where
    it has names), read in its own file; ``library_clock``
    where it puts something in the place of the standard library's clock, which a designed file
    may not do either; ``shared_clock`` for what a fixture of a conftest.py above it that it
    takes by name, or a helper module of the tests that its file imports, does of these kinds
    (a mark of that fixture or helper: many tests take one, and the test need not depend on
    it); and ``autouse_clock`` for what a fixture that every test below a
    conftest.py gets does of these kinds (a mark of the directory, not of the test). The
    instructions say what to do with it: check the behavior through
    what the public interface takes, wait for a fraction of a second at most where it takes
    nothing, and leave the test out or call it unverifiable where nothing else is left of it.
    An entry without a mark is what it was. Every marked test is given to its designer, unless
    the owner chose otherwise (the policy's ``internal_clock_tests``: "unverifiable"): then a test
    whose own file shows an internal clock (``internal_clock``; never one that only a shared or
    an autouse fixture marks) is settled as unverified before any session, test by test, where the
    interface of its leaf shows nothing a test could make time pass through (_takes_time; only
    for a graph-contract manifest, which states an interface). Such a test is in no payload and
    is not counted as given to a designer (``given``); ``not_migrated`` holds it under a state of
    its own, CLOCK_SETTLED, with why. The reviewer of a file that stands for a marked test
    is told the marks too (the file's entry, ``marked``), and that for a test with an internal
    clock, and for no other, a public rate set to show the behavior at once or a wait of a
    fraction of a second is no changed input: the two were told opposite things.
    A session is given at most MAX_MIGRATIONS of them. A leaf with more open tests has several
    sessions in a round, as many as its open tests need, run beside the other leaves' (the same
    workers; every leaf's first session is queued before any further one, so that a large leaf
    takes no other leaf's turn): the first is the leaf's session as for any leaf, with the first batch; each
    further one is given the next batch and asked for nothing else (``wanted``: "migration"),
    writes files whose names start with its ``name_prefix`` (test_b2_, test_b3_, ...) and has a
    workspace of its own (round-N/<leaf>-b2, ...). What every session of a leaf answers is the
    leaf's answer in that round: the gates, the trial and the review do not know the batches.
    What a session's answer says of original tests counts for the tests of its own batch alone.
    A later round's session is told only of the refused files that stood for a test of its own
    batch, and the first also of those that stood for none: otherwise every session of a large
    leaf would read what was said of every other session's files. (Before, a leaf's queue was
    cut to its first MAX_MIGRATIONS tests once, before the rounds, and the rest was never given
    to anybody: 398 tests of one job became 89.) The tests that were put into a session's
    payload are added to ``given`` (a list the caller gives), in the order of ``migrate``: one
    whose session could not start in time (design_deadline) is not among them.
    The designer rewrites each as a check through public entry
    points and names, in the file that stands for it, the original tests it stands for
    (``migrates``), or leaves it out with a reason (the answer's ``excluded``) when nothing of it
    is public behavior, or says that its public behavior could not be checked where the designer
    runs (the answer's ``unverifiable``, with the reason: it needs the network, another process).
    A leaf is asked again while one of its tests is none of the three: a later round is given
    the ones still open. A file that migrates is a designed test like any other (it must pass on
    the original, repeat, fail by behavior under its leaf's knockout and pass the review, which
    is told what it stands for), and is returned with ``migrates``.

    A test is left out only whole. One that a file of its leaf's answers stands for, or stood
    for, is never excluded, whatever an answer says of the part its file left out: its designer
    said that a part of it is public behavior, so it is open until an accepted file stands for
    it, is given to the next round with the refusal of its file as feedback, and ends unverified
    without one. (Before, such a test was excluded whole when its file was refused, and never
    given again.) A test an answer calls unverifiable is not given again, since a fresh session
    could only say the same, and no file of that answer stands for it: what the file checks of
    it is a test of the leaf like any other, and the original test stays unverified. With a
    reviewer, the tests left out whole are reviewed when everything else is done
    (_review_exclusions), and an exclusion that is refused or not reviewed is dropped: the test
    stays unverified, and no round follows. Without a reviewer the designer's word stands, as
    it does for its files.

    What the answers left out is put into ``left_out`` (a list the caller gives: {"capability",
    "test", "reason"}), without the tests an accepted file stands for after all. Why a test
    that was given is neither migrated nor left out, where somebody said why, is put into
    ``not_migrated`` (a list the caller gives: {"capability", "test", "state", "reason"}, the
    designer's reason; ``state`` is ``unverifiable``, ``exclusion_refused`` with the reviewer's
    reason as ``review``, ``exclusion_not_reviewed``, or ``exclusion_after_part`` for an
    exclusion that did not count because a file stood for the test and no file stands for it at
    the end). A test no answer dealt with is in neither list.

    A designer may migrate a test without a part of it and say which in ``excluded`` beside the
    file's ``migrates``: a part that checks internal state only, or one that runs only on a device
    where none can be had for the design's files (the instructions say when each is allowed; the
    reviewer of the file is told the same). The test counts as migrated when the file is
    accepted, and what its designer said it left out is put into ``parts`` (a list the caller
    gives: {"capability", "test", "reason"}), for the tests an accepted or pinned file stands for.
    (Before, that sentence was kept only where no file stood for the test at the end: of a test
    that counts as migrated nothing said that a part of it is checked by nobody.)

    ``performance`` (the settings of a job that has performance acceptance on,
    performance.settings; None for every other job, for which nothing of this paragraph happens
    and every session is asked with the prompt, payload and schema it always had) lets the
    designers of the leaves in ``measure`` also write performance files (the answer's
    ``performance``: benchmark files, kind "time", and count files, kind "count"; see
    _performance_reasons for their form). Such a leaf is a target while it has no accepted
    performance file and its designer did not answer that nothing of it is worth measuring
    (``performance_none``); one that needs nothing else (it has its tests, among ``covered`` or
    accepted here, and no original test to migrate) is asked for them alone (``wanted``:
    "performance"). A performance file goes through the steps of a test file: the gates before
    it runs, a trial, the review (which is told its kind and what each function says it
    measures) and one more round after a veto. Its trial is its kind's. A count file runs with
    the round's tests, as one: it passes on the original, repeats and fails by behavior with its
    leaf knocked out, and it runs once more with them when files that ran beside it were
    dropped. The benchmark files of a round are timed in one batch after the tests
    (performance.trial): a function is a criterion when it got slower with its leaf's functions
    slowed. While a round may follow, a file with a function that is no criterion goes back
    whole, with what was measured as the feedback; in the last round it is kept for the
    functions that are criteria, and so is a file that was sent back, for a leaf that ends the
    rounds with no performance file. No test, scenario or count file may import from a
    benchmark file of its leaf (_borrowed): one is refused or vetoed alone, and a file that
    took a helper from it would be published though it no longer runs; so a dropped benchmark
    file makes nothing run again. Accepted performance files are committed with the accepted
    tests and returned apart, never among them: they count for no leaf's coverage (the caller
    puts a count file's check into the manifest marked as one, capabilities.count_checks; a
    benchmark file is no check of the manifest). ``measured`` (a dict the caller gives) receives
    ``files`` (each with its content, ``kind``, capability and check; a benchmark file with what
    its trial said of it, a count file with its tests as ``cases``), ``leaves`` (why a leaf of
    ``measure`` has none: ``designer_declined``, ``no_accepted_file``), ``declined`` (the
    designers' sentences) and the ``place`` and ``seconds`` of the trials.

    ``claims`` ({leaf: [claim]}, claim_targets; None for a job of scope "leaves", for which
    nothing of this paragraph happens) makes the performance files those of the claims: the job
    measures what the project itself declares (performance.py, scope "declared"). ``measure`` are
    then the capabilities the claims name, and the session that is asked for performance files
    is given its capability's claims (the payload's ``performance.claims``: the id, the quoted
    words with their file and line, what is measured, how the project runs it, the device) with
    instructions of their own (_designer_prompt): a workload does what the project itself
    measures, through the project from its top, shrunk to the harness's limits. Every bench_
    function names its claim in the answer, beside its file (the entry's ``claims``); a file
    with a function that names none, or one that was not given to this session, is refused
    (``benchmark_without_claim``), and so is one whose functions are of claims of both devices
    (``mixed_devices``: a file is measured with a GPU or without one) and a count file
    (``count_files_not_offered``).

    The unit is then the claim, not the leaf. A claim is open while no accepted benchmark file
    has a function of it that was timed on the original (performance.timed_on_original) and it
    is not closed. A capability is asked again in a later round while a claim of it is open, also
    where it has an accepted file for another claim; its session is given the open claims alone,
    each with why its last benchmark was refused (``earlier``, a code; the feedback holds the
    sentences). A designer closes claims by saying why they cannot be measured
    (``performance_none``): every claim of its session that no file of the answer names is
    declined (``designer_declined``), also beside files for other claims. (A file names a claim in
    the answer's entry of it, and a file of another language than Python whose text was read also
    in the comment above a benchmark, _claims_named: a file beyond the most an answer may list, and
    one whose text is not there, is not read, so it names what its entry names and no more; and
    where no benchmark can be read in the text of such a file (a text that is not read to its end,
    a registration whose name is no plain name), every claim that a comment line of the file names
    counts, _claim_lines: the file is refused for its form, and its capability is asked again
    for those claims as it is where the entry names them.) A file of device
    "gpu" is tried with one GPU, in a batch of its own (performance.trial); where no GPU could be
    had for that batch the file is refused with ``no_gpu_available`` and its claims are closed
    with that reason: no fault of the file, and nothing a designer could change.

    The job accepts at most ``performance["max_benchmarks"]`` timed functions, counted over the
    files it accepts. A round's files are tried first and then taken in the owner's order of
    their claims (each claim's ``position``), a file while it fits beside what the job holds and
    what is kept for the other open claims: one function each, while the claims are no more than
    the cap, so that no claim takes the room of another; and for a claim that is earlier in the
    owner's order and has a file that waits, the size of that file, where it leaves the other
    open claims their one function. A file that does not fit is refused
    whole with the room it had (``beyond_max_benchmarks``; a file is one unit of trial, review
    and veto) and waits; so does a file that is sent back for a function that is no criterion.
    When the rounds are over, and again after the round that follows a veto, the files that wait
    are taken in that order, each when a claim it timed still has no benchmark and it fits into
    what the cap has left: a file its trial refused, or one that was replaced, took no room.
    After them a file that passed its trial and only lacked room is taken if it fits, also where
    its claims have a benchmark: no file ends refused for the cap in a job that has room for
    it. A file that waits is withdrawn (it stays refused, and is not taken) when its designer's
    later word stands in its place, claim by claim: every claim it timed is declined, or is
    measured by a file that a later round's trial timed (a session that is asked again starts
    from its refused file, ``earlier_files``, and returns it or writes another). A later file
    without a criterion for a claim does not replace one that had a criterion for it, so a file
    of two claims stays for the one its designer neither wrote again nor declined. A later file
    at its path always takes its place. A file that was taken and vetoed by the review does not
    come back. Room that a review frees by taking a benchmark file away is offered to the files that
    wait, in the round that follows a veto or, where none follows, at once; what is taken is
    reviewed, and after the second review nothing is taken. A file with more functions than the
    job accepts in all is refused before it is tried, and no session is started for a capability
    whose claims have no room. ``measured`` also receives ``unavailable``, the trials of
    benchmark files that could not run, each with the kind of error and what it said, and
    ``gpu_not_had``, what the executor said of each batch of GPU files that was given no GPU.

    The criterion trial is what it is: a function that does not get slower with its capability
    slowed is measured and never decides. But a file all of whose functions are such is kept at
    the end all the same, where a function of it was timed on the original: its claim is then
    reported as measured without a criterion (under "leaves" such a file is refused, since
    nothing says that the leaf has to be measured at all). ``measured`` then also receives
    ``claims`` ({claim id: why}, for the claims given to a session that end without a benchmark
    in an accepted file: ``designer_declined`` or ``no_gpu_available`` for a closed one, else
    why its last benchmark was refused (the trial's own reason, ``beyond_max_benchmarks``,
    ``trial_unavailable``), else ``no_accepted_file``), ``refused`` (the functions of the files
    that end refused for the cap, each once) and ``gpu_place`` (where the files of device "gpu"
    were tried).

    ``unrevised`` (a list the caller gives) receives the refused files that no designer was
    asked to correct: the rejections that no session which answered was given as feedback
    (those of a last round or of the second review, of a round that came too late to follow,
    of a leaf that was not asked again). Each is {"round", "capability", "path"}, with
    ``scenario`` or ``performance`` as its rejection has them, and ``cases``: how many tests
    or scenario functions the file held as its designer wrote it, where it was read. What these files checked is
    checked by nothing, which the count of rejections alone did not say.

    ``scope`` (a callable a job gives whose selection removes source: execution._scope_trial; None
    for every other design, for which nothing of this paragraph happens) runs designed files in
    the job's scope baseline tree, the original without the capabilities the job leaves out:
    ``scope(tests, oracles, beside)`` -> {path: [OUT_OF_SCOPE, a sentence that says what the file
    misses there]} for the files that pass on the original and fail there (``oracles``: check name
    -> the sealed original baseline of the trial that ran the check, which is what the run is
    compared with; ``beside``: the design's other accepted files, which are in the tree meanwhile). Such a file reaches into a removed capability: no candidate of the job could pass it,
    and frozen it would be held against every author. So the files the rounds accepted are tried
    there before the review (no reviewer reads a file that is refused for this), and what is
    refused goes back to its designer once, exactly as a reviewer's veto does (the paragraphs on
    the veto above: one more round with the reason as feedback, a revision for a leaf that keeps
    another accepted file). What that round writes is tried there too before the second review;
    a file refused then is dropped, and counted among ``unrevised`` like any refusal nobody was
    asked to correct. A pinned file that fails there is dropped as well. Without a reviewer a
    refused file is dropped and no round follows. Performance files that are timed (benchmarks)
    are no checks of the plan and are not tried.

    Every designer is told what the job's edition leaves out and keeps of the original, where it
    does either. ``left_out_capabilities`` in the payload names the removed capabilities under which
    the tree of ``scope`` leaves a file out (_left_out says which those are, and what it reads of
    ``removed``: what that tree leaves out, as the job recorded it when it built the tree,
    execution._scope_removed). A file
    must also pass without them (the paragraph above; where the design has no ``scope``, the
    capture after it holds the files to the same). ``kept_files`` names the files of the leaf that
    the job keeps as the original's (the manifest's ``carry``; _kept_told), for a leaf of which an
    author writes other files and a knockout replaces functions: a test that exercises only kept
    code passes with the leaf knocked out (leaf_test_validity.kept_sources says why), and its
    refusal names those files (KEPT_NOTE). A session whose payload has either field reads what that
    field means after its instructions (_edition_told), and the review of the design's files is given
    ``left_out_capabilities`` as the designers were: a designer is told to keep off those
    capabilities and to say which part of an original test it left out for one of them, and a
    reviewer that knew nothing of them vetoed the file for that. (Before, neither was said: three
    files of one job were refused for reaching into a capability their designers had not been told
    was left out, and that forced the job's loop.)

    A file that fails on the original is refused with what its run reported, as far as the harness
    keeps it (the rejection's ``failure``, _failure: the kind of each error, what it says could not
    be imported or opened, how often it came), and its designer reads that in a sentence after the
    code. (Before, the code alone went back: a designer could not tell a wrong assertion from a
    module that is not there, and a round that asked again got the same file.) Where that record
    shows, of every file of a round for a leaf that has no accepted test, that no test of it
    passed and that the original's own code asked for a module that is not there where the job's
    checks run and that the tree does not hold either
    (_environment_lacks), no designer can write a test of the leaf that passes there: no later
    round asks for it, which is recorded as a runner failure of status ENVIRONMENT_MISSING with what
    is missing, and ``lacking`` (a callable the caller gives) is told at once, from the caller's
    thread, as ``lacking(leaf, missing)``; an OSError it raises is passed over.

    ``gpu``: whether a GPU can be had where the files of this design run (None: whether this
    machine has one), or how many: a job whose checks run on a node gives the most a batch of its
    checks can be given (check_executor.check_gpus; 0: none). No device
    is hidden from a designed file, so its designer and its reviewer are told (the payload's
    ``test_environment`` holds ``gpu``, and ``gpus`` where the caller gave a number or a round's
    files got fewer than they asked for), and a
    designer may mark a test or scenario file as needing
    GPUs (the entry's ``gpus``: how many, at most MAX_DESIGNED_GPUS and at most that number): the
    file's check then carries ``gpus``, so every run of it asks for them, and its reviewer is told.
    Such a file is refused before it runs where none can be had, or fewer than it asks for
    (GPU_NOT_OFFERED: the batch of its trial would ask the scheduler for what no node of the job
    has, and a batch that does not start ends the design for every leaf). ``test_environment`` also
    names the manifest's ``asset_directories`` and ``cache_directories`` where it declares any:
    directories outside the repository that every check of the manifest may read (model weights,
    data sets) or write (a compile cache), a designed one included, so that a test may read a
    file there. (Before, a designer was told
    "CPU only" and told nothing of devices. Its session saw none, the trial and the baseline of
    a machine with a GPU did, and a test that had passed in the session failed there.)

    ``progress`` (a callable the caller gives) is told where the design is, so that a step of an
    hour can be followed without an event for each part: it is called, from the caller's thread,
    as ``progress(stage=..., round=..., **counts)`` when the sessions of a round are about to start
    (``designers``; round 1 to ``rounds`` + 1; ``leaves``, ``sessions``), when the files of a round
    are about to run on the original (``trial``; the round; ``files``), when a review begins
    (``review``; 1, or 2 for the one after a veto went back; ``files``), when the accepted or the
    pinned files run once more together (``final_trial``; round None; ``files``) and when the
    original tests left out whole are reviewed (``exclusion_review``; round None; ``tests``). An
    OSError it raises is passed over: where the caller writes it could not be written, and the
    design goes on.

    ``prepared``: what the job's baseline recorded of the entries the original's preparation left
    beside the source, when ``tree`` was lent them: every trial's exports are lent them from it
    (_trial).

    ``placed`` (a dict the caller gives) receives, for each leaf whose designed files do not stand
    under DESIGNED_TESTS, the place they stand in (``{leaf: "src/domain/nanolize_contracts/"}``).
    That is a leaf of a design of vitest files in a project whose own configuration of the runner
    collects no file under DESIGNED_TESTS: the run that is made before any designer is asked then
    tries the leaf's other places (_uncollected, places), and the leaf's directory, which its
    designer is told and every gate holds a file to, is the one under the first place in which a
    file is collected and passes. Such a file is a designed test like any other: its path is its
    check's test node and input, and it is a test file by its name wherever it lies. A design
    whose first run passes under DESIGNED_TESTS leaves the dict empty and is what it always was.

    ``compiled`` ({leaf: {"language", "shell", "test", "scenario"}}, compiled_designs; None or {} for a
    design without such a leaf, for which nothing of this paragraph happens) names the leaves whose own
    source is of a compiled language that the job can build designed files for (C/C++, Rust, Go:
    leaf_test_validity.compiled_leaves). Which generator a leaf is asked of is decided by the leaf,
    never by the selection or by the one command: such a leaf is asked for files of its own language
    inside this one design (the same rounds, the same session directories, the same review), with
    the command of its record (``test``: the words of a compiled check, compiled_template; ``scenario``:
    how a scenario file of it is started), and no designer of pytest or vitest files is ever asked for
    it. ``template`` may then be None: a design all of whose leaves are such leaves needs no command
    for a pytest or vitest file (a leaf that is none of them is refused with a ValueError then). What
    differs for such a leaf, each by the leaf and not by the design: its files are named as the table
    of languages names them (languages.designed: ``test_<name>.cpp``, ``<name>_test.go``,
    ``scenario_<name>.rs``); they are gated by their path and by what the language's toolkit reads in
    their text (_compiled_reasons: no parser of this module reads them, no contract gate, no program
    of rules in the workspace); the workspace holds a command that builds and runs a draft as the
    job's check does (COMPILED_SCRIPT, _draft_script) and no build directory of the tree (_run); the
    session reads the instructions of its language (_designer_prompt), and the reviewers of such files,
    who are given no files of another kind beside them, what holds for them (_review). Before any
    designer of a language is asked, one file with a passing case is built and run with the command
    (_compiled_probe): where the toolchain is not there (TOOLCHAIN_MISSING), the project does not
    build with its build shell (BUILD_FAILED, with the compiler's places) or the file does not pass
    (NOT_COLLECTED), the leaves of that language get no designer, which is a runner failure of that
    status for each, and they stay what they are without designed tests. A designed file that does
    not build on the original is refused with BUILD_FAILED and the compiler's places in it (_trial).
    The knockout of such a leaf is its language's (leaf_test_validity: every function compiled from
    the source files that are the leaf's alone ends the running case), so a leaf with such a file is
    none that a knockout has nothing to replace in (_nothing_to_knock_out), and what a refusal says
    of a knockout is said in the words of compiled code (COMPILED_KNOCKOUT_NOTES). A file of such a
    leaf is never kept as a pinned test: no gate showed how it enters the project. An accepted
    file carries its ``language``.

    ``own`` ({leaf: the command for one designed test file of that leaf, a template as ``template``
    is; None or {} for a design without such a leaf, for which nothing of this paragraph happens)
    names the leaves that are asked with a command of their own, which is not the one command: the
    leaves of TypeScript and JavaScript source in a job whose one command runs pytest files, or
    that has none (execution._own_templates: the vitest or Jest of a retained check). A leaf is
    asked for test files of its own language also where the selection holds Python: such a leaf
    gets, in this one design, what a leaf of a design of that runner's files gets (the run before
    the sessions that says where a file is collected, its place, the instructions of its runner,
    the gate of its files and of the exports it takes, a review among files of its kind, with the
    list of exports the contract fixes), and no program of a pytest file's rules. The command of
    such a leaf starts no scenario file. A leaf that is among ``compiled`` is none of these.

    Returns the accepted tests (each with its check and ``names``: its test functions, as
    ``function`` or ``Class::function`` in the order of the file, or a scenario file's cases;
    at most MAX_NAMES; the pinned ones marked), rejections, runner failures and the commit
    holding them, checked out (``base`` when none). A designed file carries nothing else: no
    statement of what it pins is written, gated or reviewed.
    """
    manifest, nodes = plan["manifest"], {node["id"]: node for node in plan["capabilities"]}
    from . import check_executor
    # Whether a file of this design can have a GPU: the caller's word, or what a check on this machine finds.
    devices = check_executor.gpu_visible() if gpu is None else bool(gpu)
    # How many one file may ask for, where the caller says how many can be had: the two roles are told, and the
    # gate holds it. What the roles are told changes when a round finds what cannot be had (below).
    counted = isinstance(gpu, int) and not isinstance(gpu, bool)
    gpu_limit = min(MAX_DESIGNED_GPUS, gpu) if counted else MAX_DESIGNED_GPUS
    told_gpu = {"gpu": devices, **({"gpus": gpu_limit} if counted and devices else {})}
    # What the manifest declares for its checks outside the repository (capabilities.CHECK_DIRECTORIES): the
    # directories a designed test may read (model weights, data) and the ones it may write (a compile cache).
    # Every check of the manifest is given them, a designed one too, so its designer and its reviewer are told.
    # So with what an install left beside the source (dependencies.FIELD: node_modules), which is lent
    # wherever a check runs.
    declared_directories = {field: list(manifest[field]) for field in (*CHECK_DIRECTORIES, dependencies.FIELD)
                            if manifest.get(field)}
    # The leaves that are asked for files of their own compiled language, each with its record (compiled_designs).
    compiled = dict(compiled or {})
    # The leaves that are asked with a command of their own, which is not the one command (see the docstring).
    own = {leaf: command for leaf, command in (own or {}).items() if leaf not in compiled}
    # (A benchmark file of a compiled language is built and run by its toolkit, and a benchmark file of ES modules
    # of a leaf with a command of its own runs under that command's test runner: neither needs the one command.)
    if template is None and any(leaf not in compiled and leaf not in own for leaf in (
            *(measure if performance is not None else ()), *targets, *covered, *(migrate or {}))):
        raise ValueError("A design needs the command for one designed test file for every leaf that has no command "
                         "of its own, and for the performance files of every leaf that is not of a compiled language "
                         "and has no command of its own")
    # The ecosystem whose test files this design writes for every other leaf: the one of the owner's command
    # for one test file (None for a design of compiled leaves alone, which has no such command).
    written = designed_for(template) if template is not None else None
    # And the form of those files among the ecosystem's forms (its runner: vitest, or Jest); None for pytest files.
    form = form_of(template) if template is not None else None

    def file_form(leaf):
        """How a test file of ``leaf`` is named, where it is not pytest's (_test_file, of the ecosystem and the
        form asked_as gives: its own command's, or the one command's): which refused files a session that is
        asked again starts from (_earlier_files). None for a leaf that is asked for pytest files, and for a
        leaf of a compiled language, whose files are known by that language (spoken)."""
        kind, shape = asked_as(leaf)
        return None if leaf in compiled or kind in (None, ecosystems.PYTHON) else _test_file(kind, shape)

    # How a scenario file is started; None where scenarios are not offered.
    launch = scenario_launch(template) if template is not None and policy.get("scenarios", "designed") else None

    def spoken(leaf):
        """The compiled language ``leaf`` is asked for files of, or None for a leaf of the one command."""
        return compiled[leaf]["language"] if leaf in compiled else None

    def command(leaf):
        """The command for one designed test file of ``leaf``: its language's, its own, or the design's one command."""
        return compiled[leaf]["test"] if leaf in compiled else own[leaf] if leaf in own else template

    def asked_as(leaf):
        """(The ecosystem whose test files ``leaf`` is asked for, the form of those files): its own command's,
        or the one command's. Not asked of a leaf of a compiled language."""
        return (designed_for(own[leaf]), form_of(own[leaf])) if leaf in own else (written, form)

    # The leaves whose benchmark files the generator of ES modules writes (es_benchmarks): the leaves of
    # JavaScript or TypeScript that are asked for performance files, each with the form of its designed tests
    # (``es_records``: of its command for one designed test file, ``command``: the leaf's own, else the one
    # command), whose test runner runs its benchmark files too: a leaf that is asked with a command of its own
    # in a selection that holds Python source has that command's name for the file and that command as its
    # check. (A job asks such a leaf for performance files only where that command starts vitest or Jest:
    # es_measured.)
    es_records = {leaf: es_benchmarks.record(command(leaf))
                  for leaf, language in (leaf_languages(plan) if performance is not None and measure else {}).items()
                  if language == languages.NODE and leaf in measure and leaf not in compiled}
    es_timed = frozenset(es_records)

    def timed_in(leaf):
        """The language of the benchmark files of ``leaf`` where its benchmark generator is not the native
        one (a leaf of a compiled language: that language; a leaf of ES modules whose designed tests run
        under vitest or Jest: Node), else None. The one place, with timed_record, that knows which leaf's benchmark
        files are of which generator: every site of the performance thread asks these two and generator,
        never whether a leaf is a compiled one."""
        return spoken(leaf) or (languages.NODE if leaf in es_timed else None)

    def timed_record(leaf):
        """What the design knows of ``leaf`` for its benchmark generator (benchmark_generators' ``record``):
        a compiled leaf's entry of ``compiled``, a leaf of ES modules' entry of ``es_records``; None for a
        leaf of the native generator."""
        return compiled[leaf] if leaf in compiled else es_records.get(leaf)

    def generator(leaf):
        """The benchmark generator of ``leaf`` (benchmark_generators): its benchmark language's, the native
        one for a leaf whose benchmark files the one command starts."""
        return benchmark_generators.of(timed_in(leaf))

    def launched(leaf):
        """How a scenario file of ``leaf`` is started; None where none is offered for it."""
        if leaf in compiled:
            return compiled[leaf]["scenario"] if policy.get("scenarios", "designed") else None
        if leaf in own:
            return scenario_launch(own[leaf]) if policy.get("scenarios", "designed") else None
        return launch
    only = frozenset(covered)
    # The covered leaves that are asked for scenario files, where the policy wants them for every leaf.
    wide = frozenset(leaf for leaf in (only if scenario_leaves is None else only & frozenset(scenario_leaves))
                     if launched(leaf) is not None) if policy.get("scenarios") == "all" else frozenset()
    migrate = {leaf: list(items) for leaf, items in (migrate or {}).items() if items}
    # The names of the original's tests this design knows of: no scenario case is named after one
    # (design_static.after_test), since an author is told the name of a case that failed.
    originals = design_static.test_names(_original_tests(plan, migrate))
    handed = set()  # the original tests that were put into the payload of a session
    stood = {}  # the path of a file an answer listed -> the original tests it said it stands for
    left = {}  # leaf -> {original test: why its designer left it out whole}; the latest answer stands
    claimed = {}  # leaf -> the original tests a file of one of its answers said it stands for, accepted or not
    unverifiable = {}  # leaf -> {original test: why its designer could not check its public behavior}
    parted = {}  # leaf -> {original test: what an answer said in excluded of a test a file stands or stood for}
    # Performance acceptance (``performance``: the job's settings; None for every other job, which this
    # function then treats as it always did): the leaves performance files are written for, and what
    # their designers answered. An accepted performance file is kept among ``accepted`` until the end,
    # marked ``performance``, so that it is committed, reviewed and vetoed with the tests; it is no test of
    # its leaf (tested), and the end hands the two kinds back apart.
    wants = frozenset(measure) if performance is not None else frozenset()
    # Scope "declared": the claims each of those leaves is given (None under "leaves"), how many timed
    # functions the job accepts, why a claim's benchmark was refused last, and how many the cap refused.
    by_claim = {leaf: list(items) for leaf, items in claims.items()} if claims is not None and performance is not None else None
    most = performance.get("max_benchmarks", kernel.MAX_BENCHMARKS) if by_claim is not None else None
    # Under "declared" the unit is the claim, not the leaf. ``why``: claim -> why its benchmark was refused
    # last (it is still asked for). ``closed``: claim -> why it is asked for no more (its designer declined it;
    # no GPU could be had for its file). ``waiting``: [(benchmark file, its rejection)], files whose trial timed a
    # function on the original and that are not accepted now: sent back for a function that is no criterion,
    # or too large for the room the job had then; the end takes them for claims that still have no benchmark.
    # ``capped``: [(rejection, capability, functions)] of every refusal for the cap, for the count of the record.
    why, closed, waiting, capped = {}, {}, [], []
    timed_files = []  # [(round, benchmark file)]: every file a round's trial timed and that was accepted or waits (replaced)
    # The owner's order of the claims (claim_targets gives each its position; else the order they are given in).
    ranked = sorted((claim for items in (by_claim or {}).values() for claim in items),
                    key=lambda claim: claim.get("position", math.inf))
    rank_of = {claim["id"]: index for index, claim in enumerate(ranked)}
    declined = {}  # leaf -> why its designer says it has no work worth measuring
    # leaf -> why no workload of it can be shown to measure it, as a trial found (the original with the leaf
    # slowed does not build) or as the tree's first build showed of a leaf of a compiled language (it left the
    # compiled leaves: no knockout and no slowdown reaches its source, or its language does not build here):
    # no designer can change that, so none is asked for the leaf's benchmarks, or asked again.
    unslowable = {}
    # leaf -> [(benchmark file, its rejection)]: files with a function that is a criterion, refused whole
    # because another round could still improve them; kept for the leaf that ends without a performance file.
    reserve = {}
    reserved_at = {}  # leaf -> (the round, where its session stood in it) when a file of it was first kept there
    timing = {"place": None, "seconds": 0.0}  # of the trials of the benchmark files
    # What starts a benchmark file: the interpreter of the owner's command for one test file, whether or
    # not the policy offers scenario files (``launch`` is None where it turns them off).
    # A leaf of a compiled language needs none: its benchmark files are built and run by its toolkit.
    starts = scenario_launch(template) if wants and template is not None else None
    collected = _project_test_patterns(tree) if wants else ()  # the project's own python_files
    called = _project_test_patterns(tree, "python_functions") if wants else ()  # and the functions it collects
    measured_paths = set()  # every path an answer listed as a performance file
    targets = [leaf for leaf in targets if leaf not in only or leaf in wide or leaf in migrate or leaf in wants]
    # A leaf is asked for tests of its own ecosystem alone (asked): the others get no designer, and the
    # record of the design says for each that the command runs test files of another ecosystem.
    # A leaf of a compiled language is asked by its own language's command, whatever the one command runs.
    foreign = [leaf for leaf in targets if leaf not in compiled and leaf not in own
               and not asked(nodes[leaf].get("files") or (), written)]
    targets = [leaf for leaf in targets if leaf not in foreign]
    workers = _workers(policy, len(targets))  # sessions of this design that run at once
    # What its reviewers are told of where the tests ran, and whether a GPU can be had there.
    environment = {**_environment(template, tree), **told_gpu, **declared_directories} \
        if reviewer is not None and template is not None else None
    # The same for the reviewers of a compiled language's files, by language (_compiled_environment).
    environments = {record["language"]: {**_compiled_environment(record), **told_gpu, **declared_directories}
                    for record in compiled.values()} if reviewer is not None else {}
    # And for the reviewers of the files of a leaf with a command of its own, by the ecosystem of those files.
    if reviewer is not None:
        environments.update({asked_as(leaf)[0]: {**_environment(own[leaf], tree), **told_gpu, **declared_directories}
                             for leaf in own})
    # The rules before a run, as the programs a designer's workspace holds: one for pytest files, where the one
    # command writes such files, and one for vitest or Jest files, where a leaf is asked for such files (by the
    # one command, or by a command of its own). Not every designer's: design gives a leaf the program of its
    # files, and a leaf of a compiled language none (it has the command that builds and runs a draft).
    try:
        checker = design_static.script() if written == ecosystems.PYTHON else None
        # A vitest file is read by a reader of nanolize's own, so that program comes with the reader's text.
        es_checker = None if written in (None, ecosystems.PYTHON) and not own else {
            design_static_es.SCRIPT: design_static_es.script(), design_static_es.READER: design_static_es.reader()}
    except OSError:  # an installation without its source: the designers go without the program, as before it existed
        checker = es_checker = None

    def tell(stage, number=None, **counts):
        """Say where the design is (``progress``)."""
        if progress is not None:
            try:
                progress(stage=stage, round=number, **counts)
            except OSError:
                pass

    def tested(tests):
        """The designed tests among ``tests``: not the performance files."""
        return [test for test in tests if not test.get("performance")]

    def measurable(leaf):
        """Whether ``leaf`` is still asked for performance files: it is one they are written for, none
        of its own is accepted and its designer did not say that nothing of it is worth measuring.
        Under "declared": a claim of it is open (open_claims) and the job has room for a function
        of it (session_room), so that no session is started for a file that must be refused."""
        if leaf in unslowable:
            return False
        if by_claim is not None:
            return leaf in wants and bool(open_claims(leaf)) and session_room(leaf) >= 1
        return leaf in wants and leaf not in declined and not any(
            test["capability"] == leaf and test.get("performance") for test in accepted)

    def benched(beside=()):
        """The claims that have a benchmark: a function of an accepted benchmark file (or of the
        files ``beside``) that was timed on the original (scope "declared")."""
        return {case.get("claim") for test in [*accepted, *beside] if test.get("performance") == "time"
                for case in test["trial"]["cases"] if kernel.timed_on_original(case)}

    def open_claims(leaf, beside=()):
        """The claims of ``leaf`` that are still asked for: without a benchmark and not closed."""
        have = benched(beside)
        return [claim for claim in by_claim.get(leaf, []) if claim["id"] not in have and claim["id"] not in closed]

    def holding(beside=()):
        """How many timed functions the job holds: those of its accepted benchmark files and of ``beside``."""
        return sum(len(test["functions"]) for test in [*accepted, *beside] if test.get("performance") == "time")

    def kept_for_others(named, beside=(), first=math.inf):
        """The room kept for the open claims other than ``named``: one function each, while the
        claims that were given to a session are no more than the cap, so that no claim takes the
        room of another that has no benchmark yet. With more claims than the cap nothing is kept:
        they are served in the owner's order. (Such a list is refused where the setting is read,
        performance.normalize; a configuration saved before that may hold one.)

        A file that waits (``waiting``: it was timed on the original and is taken when the rounds
        are over, if it fits) keeps room of its own size for the open claims it timed, where one of
        them is earlier in the owner's order than ``first`` (the place of the first claim of the
        file, or of the session, that asks): the file of a later claim does not take the room
        the file of an earlier claim waits for. Only a file whose size leaves every other open
        claim its one function: a larger one was refused for that, and its claims keep one function
        like any. Of two files that wait for one claim (files of one answer) the first keeps it."""
        if len(ranked) > most:
            return 0
        every = {claim["id"] for claim in ranked} - benched(beside) - set(closed)  # the open claims
        others = every - set(named)
        kept, served = 0, set()
        for test, _ in sorted(waiting, key=lambda pair: min(rank_of[function["claim"]] for function in pair[0]["functions"])):
            timed = {case.get("claim") for case in test["trial"]["cases"] if kernel.timed_on_original(case)}
            mine = timed & others - served
            if (mine and min(rank_of[name] for name in mine) < first
                    and len(test["functions"]) <= most - holding(beside) - len(every - timed)):
                kept, served = kept + len(test["functions"]), served | mine
        return kept + len(others - served)

    def withdraw(gone):
        """Take the files ``gone`` says of (the file, its rejection) off the list of those that wait.
        Such a file stays what its round made of it, refused, and is not taken when the rounds are
        over (``replaced`` says when). It is no longer one the cap keeps out of the job, so the
        record's count of the functions refused for the cap leaves it out. (A file that is taken
        leaves the list too, so one that a review then vetoes does not come back.)"""
        left = [pair for pair in waiting if gone(*pair)]
        waiting[:] = [pair for pair in waiting if not gone(*pair)]
        capped[:] = [entry for entry in capped if all(entry[0] is not rejection for _, rejection in left)]

    def carried(test):
        """claim -> whether a function of it in the benchmark file ``test`` is a criterion, for the
        claims the trial timed in it."""
        found = {}
        for case in test["trial"]["cases"]:
            if kernel.timed_on_original(case):
                found[case.get("claim")] = found.get(case.get("claim"), False) or bool(case.get("criterion"))
        return found

    def replaced():
        """Withdraw the files that wait and that their designer's later word stands in the place of
        (scope "declared"; after every round). The unit is the claim: a file is withdrawn when
        every claim it timed is declined, or is measured by a file a later round's trial timed
        (accepted, or waiting itself). A later file measures a claim in the place of the earlier
        one when it has a criterion for it, or the earlier one had none either: a file that
        decides nothing does not replace one that decides. So a file that carries two claims
        stays for the one its designer neither wrote again nor declined. And a file is withdrawn
        when a later file lies at its path, whatever claims that one is of: two cannot stand
        there. A claim that loses its file so, and whose reason was the cap, has no accepted
        file: the cap is not why."""
        for pair in list(waiting):
            test, rejection = pair
            later = [item for number, item in timed_files if number > rejection["round"] and (
                any(item is other for other in accepted) or any(item is other for other, _ in waiting))]
            mine, theirs = carried(test), {}
            for item in later:
                for name, decides in carried(item).items():
                    theirs[name] = theirs.get(name, False) or decides
            left = [name for name in mine if closed.get(name) != "designer_declined"
                    and not (name in theirs and (theirs[name] or not mine[name]))]
            if left and all(item["path"] != test["path"] for item in later):
                continue
            withdraw(lambda other, _: other is test)
            for name in left:
                if why.get(name) == "beyond_max_benchmarks":
                    why.pop(name)

    def session_room(leaf):
        """How many timed functions the job can accept of ``leaf`` now: the cap, less what it holds
        and what is kept for the open claims of other capabilities."""
        return most - holding() - kept_for_others(
            {claim["id"] for claim in by_claim.get(leaf, [])},
            first=min((rank_of[claim["id"]] for claim in open_claims(leaf)), default=math.inf))

    def pending(leaf):
        """The original tests of ``leaf`` still open: no accepted file stands for them, and no answer
        left them out whole or called them unverifiable. None for a leaf that is asked for files of its
        own compiled language: an original test of the project is a pytest test, its designer writes
        files of another language and reads no word of migration, so the tests stayed open whatever it
        answered and the leaf was asked again in every round. They are given to nobody and stay
        unverified, which the caller says (execution._freeze_designed_tests)."""
        if leaf in compiled:
            return []
        done = {key for test in accepted if test["capability"] == leaf for key in test.get("migrates", ())}
        closed = done | set(left.get(leaf, ())) | set(unverifiable.get(leaf, ()))
        return [item for item in migrate.get(leaf, ()) if item["test"] not in closed]

    def batches(leaf):
        """The open original tests of ``leaf`` as the sessions of one round are given them:
        MAX_MIGRATIONS to a session, and one session without any for a leaf that has none."""
        open_tests = pending(leaf)
        return [open_tests[start:start + MAX_MIGRATIONS] for start in range(0, len(open_tests), MAX_MIGRATIONS)] or [[]]

    def due(leaf):
        """Whether a round asks for ``leaf``: it lacks what it is a target for, the round before
        refused files of it that a rework can correct, or the round before left it the note that
        every case its accepted files kill expects an error (``reminded``)."""
        if leaf in broken or leaf in absent or leaf in unplaced:
            return False
        return lacks(leaf) or bool(reworked(leaf)) or leaf in reminded

    def lacks(leaf):
        """Whether ``leaf`` lacks what it is a target for: an original test of it is open, it has no
        accepted test, or a performance file is owed."""
        return bool(pending(leaf)) or lacks_tests(leaf) or measurable(leaf)

    def reworked(leaf):
        """The refused test and scenario files of ``leaf`` that a rework starts from, by their paths:
        those the last round refused for something a correction can meet (not UNREWORKED), as far
        as a session can start from them (_earlier_files: the file's text was kept, its path is a
        file's of the leaf and is free). A file that an earlier round refused and that the last
        one's answer left out is none: its designer read why and gave it up."""
        last = {}  # path -> the code its latest refusal begins with
        for item in feedback.get(leaf, ()):
            if "path" in item:
                last[item["path"]] = item["reasons"][0]
        paths = {path for path, code in last.items() if code not in UNREWORKED and path not in measured_paths
                 and earlier.get(leaf, {}).get(path, (None,))[0] == latest}
        return set(_earlier_files(tree, leaf, earlier.get(leaf, {}), paths,
                                  ["test"] + ["scenario"] * (launched(leaf) is not None),
                                  {test["path"] for test in accepted}, file_form(leaf), located.get(leaf),
                                  language=spoken(leaf)))

    def lacks_tests(leaf):
        """Whether ``leaf`` is still asked for tests (or, where it has its valid tests, for scenario files)."""
        return not any(test["capability"] == leaf for test in tested(accepted)) and (leaf not in only or leaf in wide)
    # A graph-contract manifest: a test enters through the external contract of the selected capabilities.
    graph = graph_contract.enabled(manifest)
    external = graph_contract.names(manifest, set(plan["selection"]["kept"])) if graph else None
    project = (graph_contract.roots(set(plan["inventory"])) | {name.split(".")[0] for name in external}) if graph else None
    # The project's modules with the names they bind (a string that spells one is a way to reach it)
    # and the programs the contract lists (running one by its module name is in the contract).
    parsed = {}  # the modules as they parse, for what the scan of original tests is told of them (_library_clocks)
    known = graph_contract.module_names(tree, set(plan["inventory"]), graph_contract.module_evidence(external), parsed) \
        if graph else None
    renamed = _library_clocks(parsed) if migrate else ()
    parsed.clear()
    # The same naming for both: what the modules themselves import adds to the contract's evidence.
    runnable = graph_contract.programs(manifest, set(plan["inventory"]), set(plan["selection"]["kept"]),
                                       set(known)) if graph else None
    # What a designer is told of the contract: its own leaf's names in full and the others by module,
    # without the members of a listed class (a prompt that lists every name of a large project is
    # mostly names no test of this leaf uses); the full list is a file in its workspace.
    # A module that is the project's own is never a forbidden import: the gate and the prompt are told the same.
    owned = _own_modules(set(plan["inventory"]))
    roots = frozenset(project if graph else graph_contract.roots(set(plan["inventory"])))  # the project's names in a file
    shown = graph_contract.overview(external, MAX_EXTERNAL_NAMES) if graph else None
    listing = {EXTERNAL_NAMES_FILE: "".join(name + "\n" for name in external)} if graph else None
    # For a design of another ecosystem's files the contract is what the project's files export (path:export).
    exports = graph_contract.es_names(manifest, set(plan["selection"]["kept"])) \
        if graph and written not in (None, ecosystems.PYTHON) else None
    if exports is not None:
        shown = graph_contract.es_overview(exports, MAX_EXTERNAL_NAMES)
        listing = {EXTERNAL_NAMES_FILE: "".join(name + "\n" for name in exports)}
    # The same for the leaves with a command of their own, whose files are of another ecosystem than the one
    # command's: what the contract fixes of the project's exports, as their overview and as their list.
    own_exports = (exports if exports is not None else graph_contract.es_names(manifest, set(plan["selection"]["kept"]))) \
        if graph and own else None
    own_shown = graph_contract.es_overview(own_exports, MAX_EXTERNAL_NAMES) if own_exports is not None else None
    own_listing = {EXTERNAL_NAMES_FILE: "".join(name + "\n" for name in own_exports)} if own_exports is not None else None
    # What the contract fixes, in the form of the design's files: a name on that list is no private name to
    # the gate before a run, which a designer's file was refused for whatever the list said.
    fixed = external if exports is None else exports
    # The leaves a knockout of functions has nothing to replace in.
    functionless = _nothing_to_knock_out(tree, plan, targets, compiled)
    # Of them, the leaves whose own files a preparation recipe of the owner builds from (compiled code, a
    # generated module): a trial's knockout of such a leaf runs a file without what the preparation built
    # (leaf_test_validity.withheld), and a file that fails there is accepted on weaker evidence. Their
    # designers are told (the payload's ``knockout``), and so is the reviewer of such a file (noted). A leaf
    # with Python functions of its own is none, whatever a recipe builds from its files: its tests are held
    # to the knockout of those functions.
    prebuilt = set(withheld(plan, prepared)) & functionless
    # And of them, the leaves a trial knocks out through a built extension module (_through_extension), with
    # the modules' names: their designers are told that instead (the payload's ``knockout``: extension).
    through = _through_extension(tree, plan, policy, prepared, functionless, {
        leaf: command(leaf) for leaf in functionless if leaf not in compiled and asked_as(leaf)[0] == ecosystems.PYTHON})
    # The others: their designers are told that the step is skipped (the payload's ``knockout``: none). A
    # file of a leaf above that the run without the built product gave no verdict on is accepted as one of
    # these, and its reviewer is told that (noted).
    bare = functionless - prebuilt
    # What the job's edition leaves out of the original and keeps of it as written, for the designers (the
    # docstring says why they are told). A leaf with nothing to knock out is told of no kept file: its files
    # are accepted without that step.
    removed_told = _left_out(plan, removed)
    kept_told = {leaf: files for leaf, files in kept_sources(plan).items() if leaf not in functionless}
    # The leaves that get no designer because no designed file could call their functions (NO_EXPORT: the
    # docstring gives the rule, _beyond_imports the words). The gate refuses the import such words speak of and
    # no vitest file may start a process, so a file of such a leaf enters through other leaves' exports and is
    # held to a knockout of functions it has no way to call (see below: no listed export loads a file of it).
    # Before, both rounds were spent on such a leaf and nobody was told. A leaf whose files have nothing to knock
    # out keeps its designer (a file of it is accepted without that step), and so does one whose contract states
    # no such words: an internal leaf is reached through the exports of the leaves that use it. Nothing of this
    # reads the runner: a design of Jest files is held to the same gate (a require of a file is an import of it,
    # and a module that is one value is the listed export ``=``), so its leaves are asked or not by the same rule.
    # A leaf of a compiled language keeps its designer too: its files are of its own language, which that gate
    # does not read, and they are held to its language's knockout.
    stated = {node["id"]: node.get("interface") for node in manifest["capabilities"]} if exports is not None else {}
    wordless = [leaf for leaf in targets if leaf not in compiled and leaf not in functionless
                and _beyond_imports(stated.get(leaf))
                and not graph_contract.es_names(manifest, {leaf})] if exports is not None else []
    # Not one that a listed export reaches: a file that takes that export calls the leaf's functions, and
    # fails by behavior with the leaf knocked out. (One import that nobody followed gives every capability of
    # the project such words; most of them are reached so, and each got a valid test this way before.) Where
    # the imports cannot be read to their end, every leaf keeps its designer.
    callable_files = _loaded_by_exports(tree, plan, exports) if wordless else None
    wordless = [leaf for leaf in wordless if callable_files is not None
                and not set(nodes[leaf].get("files") or ()) & callable_files]
    targets = [leaf for leaf in targets if leaf not in wordless]
    # The original tests to migrate that depend on a clock or a helper inside the project, marked for their
    # designers before any is given out: read in the tests' own files, without running anything.
    migrate = _clock_marked(tree, migrate, external or (), roots, graph_contract.classes(manifest) if graph else (),
                            renamed)
    # original test -> its marks, for the reviewer of a file that stands for it (noted).
    marked = {item["test"]: {key: item[key] for key in CLOCK_MARKS if key in item}
              for items in migrate.values() for item in items if any(key in item for key in CLOCK_MARKS)}
    # The owner's choice for the tests with an internal clock: settled here, each for its own leaf's interface,
    # and given to no designer (leaf -> {test: why}).
    unattempted = {}
    if policy.get("internal_clock_tests") == "unverifiable" and graph:
        interfaces = {node["id"]: node for node in manifest["capabilities"]}
        for leaf, items in migrate.items():
            unread = {} if _takes_time(interfaces.get(leaf, {})) else {
                item["test"]: _reason(CLOCK_SETTLED_REASON % ", ".join(item["internal_clock"][:3]))
                for item in items if item.get("internal_clock")}
            if unread:
                unattempted[leaf] = unread
        migrate = {leaf: [item for item in items if item["test"] not in unattempted.get(leaf, {})]
                   for leaf, items in migrate.items()}
        migrate = {leaf: items for leaf, items in migrate.items() if items}
    accepted, rejected, failures, feedback, head, stale = [], [], [], {}, base, False
    turns = _Turns()  # the sessions' copies of the tree and what changes it, kept apart
    # What a round's trial is held to: the policy, and in a design with waves more runs of a light file.
    trying = {**policy, "repetitions": max(policy.get("repetitions", 0), TRIAL_REPETITIONS)} if waves else policy
    failures += [{"round": 1, "capability": leaf, "status": OTHER_ECOSYSTEM,
                  "detail": "The command for one designed test file runs " + ("pytest" if form is None
                            else form["runner"]) + " files, and this capability's "
                            "source is of another ecosystem: no test is designed for it."} for leaf in foreign]
    failures += [{"round": 1, "capability": leaf, "status": NO_EXPORT, "detail": NO_EXPORT_DETAIL} for leaf in wordless]
    returned = {}  # id -> rejection: the ones a session which answered was given as feedback (kept, so an id is one entry's)
    held = {}  # path -> how many tests or scenario functions the file an answer listed there holds
    # leaf -> {path: (when it was refused, its text)}: the files of the leaf's answers that were refused, each as
    # it was then. A session that is asked again about the leaf starts from them (ask; _earlier_files).
    earlier, refusals = {}, itertools.count(1)
    latest = None  # when the last round refused its files (the number ``earlier`` keeps with each of them)
    serial = itertools.count(1)
    oracles = {}  # check name -> the sealed original baseline of the trial that ran it (what a scope trial compares with)
    # What the exports of a trial are lent from the tree (_trial's ``prepared``). Named only where the job has
    # such a record: a trial of a job without one is called as it always was.
    lending = {"prepared": prepared} if prepared else {}
    # The ecosystem of the design's files and the test runner of their form, for what a trial says of a
    # refused one. Named only where it is another's than Python's: a trial of pytest files is called as it
    # always was, and so is one of a design without the one command (``written`` is None, and there is no form).
    wording = {"kind": written, "runner": form["runner"]} if written not in (None, ecosystems.PYTHON) else {}

    def numbered():
        """The end of a new check's name: this design's identity and a number no other check of the
        design has. (Before, the number was how many files were accepted and proposed at that
        moment. A file written after an earlier one of its leaf was vetoed or failed its trial then
        got the name of a file that stayed, and a plan with two checks of one name is refused: the
        run of the files together raised, and the whole design stopped with nothing accepted.)"""
        return identity[:6] + "-" + str(next(serial))
    broken = set()  # leaves whose own designed files showed that knocking them out breaks importing
    # The leaves that are asked once more with the note ERROR_CASES (the docstring says when and why; _trial
    # marks the files). ``reminded``: the ones the next round asks for it; ``noted_errors``: every leaf that
    # was told, so that none is told twice.
    reminded, noted_errors = set(), set()
    # leaf -> why no file of it could run (no place its files could stand in is collected by the project's test
    # runner); leaf -> the place its files stand in, where that is not DESIGNED_TESTS (_uncollected).
    unplaced, located = {}, {}
    absent = {}  # leaf -> what the place of the job's checks lacks, where that is why its files fail on the original
    imports = []  # what the project's own files import, read once and only when a refusal asks for it
    # leaf -> (test, its rejection) for the files, of the last round in which a file of the leaf was
    # tried, that only survived the knockout: what a review is offered beside the accepted tests.
    # ``spare`` holds those a review accepted, until the end shows which leaves have no valid test:
    # theirs become the pinned tests.
    survivors, spare, pinned = {}, {}, []
    end = math.inf if deadline is None else deadline
    if start_by is None:  # one review's time stays free: no round starts in it and no trial runs into it
        cutoff = tried_by = end - (reviewer["run_timeout"] if reviewer is not None else 0)
    else:  # rounds start until start_by; what they wrote is tried, then reviewed, in the time kept after it
        cutoff = min(start_by, end)
        tried_by = end - min(reviewer["run_timeout"] if reviewer is not None else 0, (end - cutoff) / 2)
    def ask(number, remaining, more, measuring=frozenset(), revising=None, untimed=frozenset(), standing=None,
            rework=None):
        """Round ``number``: a designer for each leaf of ``remaining`` (and one more for every
        further batch of its original tests), the gates before a file runs and the trial of the
        files that passed them. ``more``: a later round may ask again. ``measuring``: leaves
        that are asked in this round for performance files alone though they have no test (the
        round after a review that vetoed their performance file). ``revising`` ({leaf: {path:
        text}}): leaves that keep an accepted test and are asked in this round only to correct
        the files a review vetoed, which their one session finds in its workspace; such a leaf
        is given no original test but those of ``standing`` ({leaf: [original tests]}: the ones
        its vetoed files stood for that are open again), and is asked for performance files only
        when it is not in ``untimed``. ``rework`` ({leaf: paths}): leaves that need nothing else
        and are asked in this round only to correct the files the round before refused
        (reworked); such a leaf's session reads the refusals of those files alone.

        Every other session that is asked again about a leaf starts from the leaf's earlier
        files too: the ones its feedback speaks of that were refused, each in its workspace as
        it was and named in ``earlier_files`` (``resumes``). What the session is asked for stays
        what it was."""
        nonlocal head, stale, latest, devices, gpu_limit
        revising, standing, rework = revising or {}, standing or {}, rework or {}
        # The leaves this round asks with the note that their accepted files kill by error cases alone
        # (``prompted``), and of them the ones it asks for nothing else (``valued``). Each has its valid test and
        # is asked as any leaf is (its feedback holds the note): for tests too where a performance file is owed,
        # since the note asks for a test file and a session asked for performance files alone may write none.
        prompted = reminded & set(remaining)
        valued = {leaf for leaf in prompted if not lacks(leaf)}
        reminded.difference_update(remaining)
        shares = {leaf: [list(standing.get(leaf, ()))] if leaf in revising else batches(leaf) for leaf in remaining}
        units = [(leaf, index, batch) for leaf in remaining for index, batch in enumerate(shares[leaf])]
        # The leaves whose first session of this round is asked for performance files, and of them the
        # ones asked for nothing else: they have their tests and no original test to migrate.
        asks = {leaf for leaf in remaining if measurable(leaf) and leaf not in untimed}
        alone = {leaf for leaf in asks if (not lacks_tests(leaf) or leaf in measuring) and not shares[leaf][0]
                 and leaf not in revising and leaf not in prompted}
        # Scope "declared": the claims each of those sessions is given, which are the ones still open.
        handed_now = {leaf: open_claims(leaf) for leaf in asks} if by_claim is not None else {}
        sent = {}  # (leaf, batch) -> the refusals (the identity of their reasons) its session was given as feedback
        # The number this round's refused files are kept with (``earlier``): one for the round, whichever settling
        # of it refuses a file. (With a number for each settling, the files that an earlier wave of the round
        # refused were not the last round's to ``reworked``, and their leaf was not asked to correct them.)
        when = next(refusals)
        # In a design with waves: the benchmark files that passed the gates in a settling whose timing would run
        # on this machine beside the designers that still write. The round's last settling times them (settle).
        held_back = []
        tried_now = []  # the files this round's trials found valid so far (every settling's)
        first_at = {}  # leaf -> where its first session stands among the round's (the order a round reads answers in)
        for position, unit in enumerate(units):
            first_at.setdefault(unit[0], position)

        def told(leaf, index, batch):
            """The refusals of the leaf's files that the session of its batch ``index`` reads: all of
            them where the leaf has one session; else those of the files that stood for a test of
            ``batch``, and for the first session also those of files that stood for no test of
            another session's batch."""
            if leaf in revising:
                # The vetoes of the files it corrects: an older refusal of a test is not this session's to
                # answer. And what was said of its performance files, as any session reads it that is asked
                # for them (the caller drops these for a session that is not).
                return [item for item in feedback.get(leaf, []) if item.get("path") in measured_paths
                        or item["reasons"][0] in RETURNED and item.get("path") in revising[leaf]]
            if leaf in rework:  # what was said of the files it corrects, and of no other file of the leaf
                return [item for item in feedback.get(leaf, []) if item.get("path") in rework[leaf]]
            if len(shares[leaf]) == 1:
                return feedback.get(leaf, [])
            mine = {item["test"] for item in batch}
            others = {item["test"] for other in shares[leaf] for item in other} - mine
            return [item for item in feedback.get(leaf, [])
                    if "path" not in item  # of no file: the leaf's answers said nothing (NO_FILE), told to every session
                    or stood.get(item["path"], set()) & mine or index == 0 and not stood.get(item["path"], set()) & others]

        # What each session of this round starts from, beside the reasons: the refused files of its leaf's
        # earlier answers that its feedback speaks of, as they were ({path: text}, _earlier_files). Only files
        # of the kinds the session is asked for: no test for one that is asked for performance files alone, and
        # none for one that only corrects vetoed files, which has them in ``revise``. Nor a file of a kind
        # that no correction could have accepted here: a scenario file where none is asked for
        # (scenarios_not_offered), a benchmark file where nothing starts one (benchmarks_not_offered), a
        # count file in a job that measures what the project declares (count_files_not_offered). A file goes to one
        # session of its leaf, the first whose feedback speaks of it: two that returned it at its path would
        # cost one of them its file. (Before, only a revision had its files. Every other session that was asked
        # again read a path and the reasons and wrote the file again from nothing.)
        resumes = {}
        offered = ([] if starts is None else ["bench"]) + ([] if by_claim is not None else ["count"])
        for leaf, index, batch in units:
            timed = not index and leaf in asks
            # (A leaf whose benchmark generator is not the native one: what that generator offers.)
            kinds = ([] if leaf in alone or leaf in revising else ["test"] + ["scenario"] * (launched(leaf) is not None)) \
                + ((["bench"] + ["count"] * (generator(leaf).count_files and by_claim is None)
                    if not generator(leaf).native else offered) if timed else [])
            heard = {item.get("path") for item in told(leaf, index, batch) if timed or item.get("path") not in measured_paths}
            resumes[leaf, index] = _earlier_files(
                tree, leaf, earlier.get(leaf, {}), heard, kinds,
                {test["path"] for test in accepted} | set(revising.get(leaf, ())) | {
                    path for (other, _), files in resumes.items() if other == leaf for path in files}, file_form(leaf),
                located.get(leaf), language=spoken(leaf), timed=timed_in(leaf))

        def seat(leaf, index):
            """Where the first session of a designer of this round works. (A slug holds no "-", so the place of a
            further batch is no other leaf's.)"""
            return directory / f"round-{number}" / (_slug(leaf) + ("-b%d" % (index + 1) if index else ""))

        def asking(unit):
            """What the sessions of one designer of a leaf in this round are asked: their request and their
            instructions. Both read what the design holds when they are made (the files that are accepted, the
            room a claim has). A design with waves accepts files while sessions of the round are still to start
            (one that finishes another's files, one that waits for a worker), so it makes them for every session
            of the round before the first one starts (``requests``): a session is asked what its round found,
            whenever it starts, as it is without waves."""
            leaf, index, batch = unit
            timed = not index and leaf in asks  # this session is asked for performance files
            resumed = resumes[leaf, index]  # the earlier files of the leaf it starts from
            programs = graph_contract.program_paths(manifest, {leaf}) if graph else []
            payload = {"leaf": {key: nodes[leaf].get(key) for key in ("id", "label", "description", "features")},
                       # The only labels a test may carry in ``features``: none for a leaf without features.
                       "feature_ids": _offered_features(nodes[leaf]),
                       "knowledge": [{key: item[key] for key in ("id", "kind", "statement")}
                                     for item in _contracts(manifest, leaf)][:200],
                       "test_environment": {"argv": command(leaf)["argv"], "env": command(leaf).get("env", {}), **told_gpu,
                                            **declared_directories,
                                            # A leaf of a compiled language: its language, and how its session
                                            # builds and runs a draft (the command above is no program to start).
                                            **({"language": spoken(leaf), "build_shell": compiled[leaf]["shell"],
                                                "draft_command": ["sh", COMPILED_SCRIPT, "test", "<file>"]}
                                               if leaf in compiled else {})},
                       "directory": _directory(leaf, located.get(leaf)),
                       # The paths that are taken; a session that is not asked for performance files is told of none.
                       # Taken too: where another session of the leaf may return an earlier file in this round.
                       "existing_paths": [test["path"] for test in accepted if timed or not test.get("performance")]
                       + sorted(path for (other, position), files in resumes.items()
                                if other == leaf and position != index for path in files),
                       # (Not for a leaf of a compiled language: the lists are of names a Python or an ES
                       # module imports, and no gate holds such a leaf's files to them.)
                       **({"leaf_external_names": (graph_contract.names if exports is None and leaf not in own
                                                   else graph_contract.es_names)(manifest, {leaf})[:MAX_EXTERNAL_NAMES],
                           "external_names": own_shown if leaf in own else shown,
                           "external_names_file": EXTERNAL_NAMES_FILE}
                          if graph and leaf not in compiled else {}),
                       # The programs the contract lists for the leaf (files a user runs), where it lists any.
                       **({"leaf_programs": programs} if programs and leaf not in compiled else {}),
                       # Only where the trial's knockout is not the usual one: it also withholds what a preparation
                       # built from the leaf's files, or it has nothing to replace and a file is accepted without it.
                       **({"knockout": "extension", "extension_modules": through[leaf]} if leaf in through
                          else {"knockout": "built_product"} if leaf in prebuilt else {"knockout": "none"} if leaf in bare
                          else {}),
                       # The capabilities of the original under which this job leaves a file out of its edition:
                       # a file is also run without them and must pass there.
                       **({"left_out_capabilities": removed_told} if removed_told else {}),
                       # The leaf's files that the job keeps as the original's: the knockout leaves them as they are.
                       **(_kept_told(kept_told[leaf]) if leaf in kept_told else {}),
                       "feedback": [item for item in told(leaf, index, batch)
                                    if timed or item.get("path") not in measured_paths],
                       # The refused files of the leaf's earlier answers that are in the workspace as they
                       # were, for this session to start from; feedback gives the reasons of each.
                       **({"earlier_files": sorted(resumed)} if resumed else {}),
                       # The original tests of the leaf still to migrate, with why each could not stay:
                       # this session's batch of them.
                       **({"migration": batch} if leaf in migrate and leaf not in compiled
                          and (leaf not in revising or batch) else {}),
                       # Where scenario files are offered: both, or scenarios alone for a leaf that has its
                       # tests and nothing to migrate.
                       **({"wanted": "scenarios" if leaf in only and not batch else "tests_and_scenarios"}
                          if launched(leaf) is not None else {}),
                       # A leaf that needs nothing else and is asked only to correct the files the round
                       # before refused: they are among earlier_files, and feedback gives their reasons.
                       **({"wanted": "rework"} if leaf in rework else {}),
                       # Performance files, in a job that has performance acceptance on: what a timed workload
                       # is held to. A leaf that needs nothing else is asked for them alone.
                       **({"performance": {"tolerance_percent": generator(leaf).tolerance(performance),
                                           "min_seconds": kernel.MIN_CALL_SECONDS,
                                           "max_seconds": kernel.MAX_CALL_SECONDS,
                                           # A leaf whose benchmark generator is not the native one: what its
                                           # generator tells a session (a compiled language: the language of its
                                           # benchmark files, how one is named, how a draft is built and run).
                                           **generator(leaf).payload(timed_in(leaf), timed_record(leaf)),
                                           # Scope "declared": the claims of this capability that have no benchmark
                                           # yet (each with why its last one was refused, where one was), and how
                                           # many timed functions the job can accept of them now.
                                           **({"claims": [{**_claim_told(claim), **({"earlier": why[claim["id"]]}
                                                                                    if why.get(claim["id"]) else {})}
                                                          for claim in handed_now.get(leaf, [])],
                                               "max_benchmarks": most, "room": max(0, session_room(leaf))}
                                              if by_claim is not None else {})},
                           **({"wanted": "performance"} if leaf in alone else {})} if timed else {}),
                       # A further session of a leaf with more original tests than one session is given:
                       # asked for their migration alone, in files that cannot be named like another session's.
                       **({"wanted": "migration", "name_prefix": "test_b%d_" % (index + 1)} if index else {}),
                       # A leaf that keeps an accepted test and is asked only to correct what a review vetoed:
                       # the vetoed files are in its workspace as they were, and feedback gives the reasons.
                       **({"wanted": "revision", "revise": sorted(revising[leaf])} if leaf in revising else {})}
            prompt = _designer_prompt(policy["light_seconds"], graph, owned, scenarios=launched(leaf) is not None,
                                      migration=leaf in migrate and (leaf not in revising or bool(batch)),
                                      performance=performance if timed else None, revision=leaf in revising,
                                      earlier=bool(resumed), declared=by_claim is not None,
                                      kind=spoken(leaf) or asked_as(leaf)[0],
                                      runner=asked_as(leaf)[1]["runner"] if asked_as(leaf)[1] and leaf not in compiled else None,
                                      benchmarks=timed_in(leaf)) \
                + _edition_told(payload) + ("" if leaf in compiled else _benchmark_files_told(
                    timed, leaf, asks, accepted, leaf in es_timed))
            return payload, prompt

        def design(unit):
            """The sessions of one designer of a leaf in this round, in order: one, or two when the
            first ended without its answer (UNANSWERED) and left test files in its workspace.
            Those files are not lost with the answer: one finishing session, a fresh designer
            with the same payload and limit, starts with them in its workspace and their paths
            in ``drafts``. In one job two leaves ended both rounds without a test while every
            stopped session had eight finished files in its workspace. No session starts after
            the time rounds start in, a finishing one included."""
            leaf, index, batch = unit
            timed = not index and leaf in asks  # this session is asked for performance files
            resumed = resumes[leaf, index]  # the earlier files of the leaf it starts from
            if time.time() >= cutoff:  # it waited for a worker until the time to start was over
                return [{"status": "design_deadline"}]
            payload, prompt = requests[leaf, index] if waves else asking(unit)
            # By the reasons themselves (a refusal and what is said of it in feedback share them): another
            # entry of the same path, such as the note of functions that were cut, is not that refusal.
            sent[leaf, index] = {id(item["reasons"]) for item in payload["feedback"]}

            def session(where, drafts):
                def request():
                    """What the session is asked and the time it has, as the clock stands now."""
                    config = _bounded(designer, cutoff)
                    return {**payload, "drafts": sorted(drafts), "session_seconds": int(config["run_timeout"])}, config
                asked, config = request()
                receipt = _run("test_designer", tree, prompt, asked,
                               (CLAIMED_DESIGN_SCHEMA if by_claim is not None else PERFORMANCE_DESIGN_SCHEMA)
                               if timed else DESIGN_SCHEMA, where, config,
                               # The rules a file obeys before it runs, as a program the designer runs on its
                               # drafts, with what they need of the project: the leaf's directory and its modules.
                               {**({design_static.SCRIPT: checker,
                                    design_static.SETTINGS: design_static.settings(
                                        _directory(leaf, located.get(leaf)), owned, originals,
                                        # For a graph-contract manifest: what the one rule of the contract
                                        # gate that the program knows needs (design_static.dynamic_reads), and
                                        # the list by which a name is no private name. For a session that is
                                        # asked for performance files: the bounds their form is held to.
                                        project if graph else None, EXTERNAL_NAMES_FILE if graph else None,
                                        (kernel.MAX_CASES, MAX_MEASURED_DESCRIPTION) if timed else None)}
                                   if checker and leaf not in compiled and leaf not in own else {}),
                                # The same for a leaf that is asked for vitest or Jest files (the design's files, or
                                # those of a leaf with a command of its own: asked_as), with what that program
                                # needs: the name a file has, the project's own package and, where the job has a
                                # contract, its list and the files an import written by its path is laid to.
                                **({**es_checker,
                                    design_static_es.SETTINGS: design_static_es.settings(
                                        _directory(leaf, located.get(leaf)), _test_file(*asked_as(leaf)), _own_packages(tree),
                                        EXTERNAL_NAMES_FILE if (own_exports if leaf in own else exports) is not None else None,
                                        plan["inventory"] if (own_exports if leaf in own else exports) is not None else (),
                                        (asked_as(leaf)[1] or {}).get("name", "").replace("{stem}", ""),
                                        # And how a benchmark file of the leaf is named, where its benchmark files
                                        # are ES modules: the program holds a file so named to what a benchmark file
                                        # shares with a test file (it said of a valid one that it was misnamed).
                                        es_bench.pattern(es_records[leaf]["form"]) if leaf in es_timed else None)}
                                   if es_checker and leaf not in compiled and asked_as(leaf)[0] != ecosystems.PYTHON else {}),
                                # A compiled leaf's: the command that builds and runs a draft, and no list of names.
                                **({COMPILED_SCRIPT: _draft_script(compiled[leaf])} if leaf in compiled
                                   else (own_listing if leaf in own else listing) or {}),
                                **revising.get(leaf, {}), **resumed, **drafts},
                               # Only a design with waves changes the tree while sessions may still start. A
                               # session that waited (for a worker, or for the tree where no copy of it could be
                               # kept for the round) has the time that is left when it starts, and none starts
                               # once the time rounds start in is over. Its copy is the tree as the round found
                               # it: without the files the round's waves accepted meanwhile.
                               **({"turns": turns, "again": lambda: None if time.time() >= cutoff else request(),
                                   "began": (began, lambda: [test["path"] for test in accepted[held_before:]])}
                                  if waves else {}))
                return {**receipt, "workspace": where / "workspace"}

            # A slug holds no "-", so the workspace of a further batch is no other leaf's.
            where = seat(leaf, index)
            first = session(where, {})
            drafts = _drafts(first["workspace"], leaf, tree, timed, file_form(leaf), located.get(leaf),
                             language=spoken(leaf), timed=timed_in(leaf)) \
                if first["status"] in UNANSWERED else {}
            # A vetoed file that a revising session was given is no file it left while it is as it was given,
            # and neither is an earlier file that any other session started from.
            lent = {**revising.get(leaf, {}), **resumed}
            drafts = {path: text for path, text in drafts.items() if lent.get(path) != text}
            if not drafts or time.time() >= cutoff:
                return [first]
            try:
                finishing = session(where / "finish", drafts)
                if finishing["status"] == "design_deadline":
                    return [first]  # the time rounds start in ended while it waited for the tree (a design with waves)
                return [{**first, "drafts": len(drafts)}, {**finishing, "finishing": True}]
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                # Its workspace or its record could not be written: the round goes on without it.
                return [{**first, "drafts": len(drafts)}, {"status": "failed", "finishing": True}]

        # Every leaf's first session is queued before any further session of a leaf. A leaf with many
        # original tests has several sessions; queued leaf by leaf, they took the workers, and the time
        # rounds start in, from the leaves after it, whose only session then never started. What the
        # sessions answer is read in the order of ``units``, as before.
        # And of the first sessions, one that exists only for a note (``valued``: its leaf has its valid test) is
        # queued behind the others: it takes no worker, and no time rounds start in, from a leaf that lacks a test.
        order = sorted(range(len(units)), key=lambda position: (units[position][1], units[position][0] in valued))
        tell("designers", number, leaves=len(remaining), sessions=len(units))
        # A design with waves: what every session of the round is asked, made before one starts (asking), and
        # where the round began: the content of the tree its sessions' copies stand for, and how many files were
        # accepted then (what is accepted from here on is left out of a copy that is made later: _run).
        requests = {(unit[0], unit[1]): asking(unit) for unit in units} if waves else {}
        # (What names the tree's content in a session's key, read while the tree stands still: design_sessions.)
        began = design_sessions._tree(tree) if waves and design_sessions.of(directory) is not None else None
        held_before = len(accepted)

        def settle(units, receipts, wave, last=True):
            """What follows the sessions of ``units`` (``receipts``: theirs, in that order): their files are gated,
            tried together, timed, and accepted or refused, and their leaves are told what the next round reads.
            A round settles all its units at once, or, in a design with ``waves``, those of the leaves whose
            sessions have ended while the other designers still write (``wave``: which settling of the round
            this is, from 1; ``last``: no session of the round is still to be settled after it)."""
            nonlocal head, stale, latest, devices, gpu_limit
            noting = []  # the leaves this trial leaves the note for that their accepted files kill by error cases alone
            benchmarks = []  # the benchmark files of these units that passed the gates before a file runs
            mark = len(rejected)  # what is refused from here on is these units'
            # The refusals a session that answered was given: its designer read why each file was refused.
            # (The ones nobody was given are told to the caller at the end, ``unrevised``.)
            for (leaf, index, _), sessions in zip(units, receipts):
                if sessions[-1]["status"] == "completed":
                    returned.update((id(item), item) for item in rejected if id(item["reasons"]) in sent.get((leaf, index), ()))
            candidates, taken = [], {test["path"] for test in accepted}
            # The benchmark files of each leaf by module name: the accepted ones and the ones its answer of
            # this round offers. No test, scenario or count file of the leaf may import from one (_borrowed).
            modules = {}
            for test in accepted:
                if test.get("performance") == "time":
                    modules.setdefault(test["capability"], set()).add(Path(test["path"]).stem)
            for (leaf, index, _), sessions in zip(units, receipts):
                if not index and leaf in asks and sessions[-1]["status"] == "completed":
                    modules.setdefault(leaf, set()).update(Path(test["path"]).stem for test in (
                        sessions[-1]["result"].get("performance") or []) if test["kind"] == "time")
            for (leaf, index, batch), sessions in zip(units, receipts):
                receipt = sessions[-1]  # the answer is the last session's: the designer's, or the one that finished its files
                if sessions[0]["status"] != "design_deadline":  # its payload was made: these tests were given
                    handed.update(item["test"] for item in batch)
                failures.extend({"round": number, "capability": leaf, "status": item["status"],
                                 **({"batch": index + 1} if index else {}),
                                 **{key: item[key] for key in ("drafts", "finishing") if key in item},
                                 # Of a session that only corrected vetoed files, or the files a round refused
                                 # of a leaf that needs nothing else: the leaf has its valid test.
                                 **({"revision": True} if leaf in revising or leaf in rework or leaf in valued else {})}
                                for item in sessions if item["status"] != "completed")
                answer = receipt["result"] if receipt["status"] == "completed" else {}
                # What the answer says of the original tests its session was given, and of no other: a test
                # of another session's batch is that session's to answer for (two answers about one test
                # could settle it twice, as left out and as unverifiable). One it calls unverifiable is a
                # test no file of the answer stands for: a file that checks a part of it is a test of the
                # leaf, and its reviewer is not told to compare it with a test it cannot stand for whole.
                mine = {item["test"] for item in batch}
                cannot = {item["test"]: _reason(item["reason"]) for item in answer.get("unverifiable") or []
                          if item["test"] in mine and item["reason"].strip()}
                standable = mine - set(cannot)
                named = claimed.setdefault(leaf, set())
                stands_now = set()  # the original tests the files of this answer stand for
                for test in [*answer.get("tests", ()), *(answer.get("scenarios") or ())]:
                    stands = _standing_for(test, standable).get("migrates", ())
                    named.update(stands)
                    stands_now.update(stands)
                    stood.setdefault(test["path"], set()).update(stands)
                language = spoken(leaf)  # the compiled language the leaf's files are of, None for a leaf of the one command
                for test in answer.get("tests", ()):
                    test = _standing_for(_known_labels(test, leaf, nodes[leaf], manifest), standable)
                    if "content" not in test:  # the file as the session left it in its workspace
                        text = _written(receipt["workspace"], test["path"], leaf, place=located.get(leaf), language=language)
                        if text is None:
                            taken.add(test["path"])
                            # A leaf of a compiled language: a path that is no test file's of that language is said as
                            # that. (Its workspace may well hold the file: a session that read "pytest" wrote test_x.py.)
                            misnamed = language is not None and not _compiled_path(test["path"], leaf, language, "test")
                            rejected.append({"round": number, "capability": leaf, "path": test["path"],
                                             "reasons": _misnamed(leaf, language, "test") if misnamed else list(TOLD.NO_CONTENT)})
                            continue
                        test = {**test, "content": text}
                    held[test["path"]] = len(_content_tests(test["content"], test["path"]) or ())
                    if language is not None:
                        # A file of a compiled language: its path and what its toolkit reads in its text. No parser
                        # of the harness reads it, and no gate of names: what it includes is the reviewer's to judge.
                        reasons = _compiled_reasons(test, leaf, tree, taken, language) + _gpu_reasons(test, devices, gpu_limit)
                    else:
                        # By the ecosystem and the form of the leaf's own command (asked_as), with the list by which
                        # a name is no private name in a file of that ecosystem: the exports the contract fixes for
                        # a leaf with a command of its own, else the design's list (``fixed``).
                        reasons = _proposal_reasons(test, leaf, tree, taken, owned, asked_as(leaf)[0],
                                                    own_exports if leaf in own else fixed, plan["inventory"],
                                                    form=asked_as(leaf)[1], place=located.get(leaf)) \
                            + _borrowed(test["content"], modules.get(leaf))
                        if leaf in es_timed:
                            # A leaf that is asked for benchmark files of ES modules: its test files take nothing
                            # from one, as a pytest file takes nothing from a Python benchmark file.
                            reasons += es_benchmarks.borrowed(test["content"], test["path"])
                        reasons += _gpu_reasons(test, devices, gpu_limit)
                        if graph:
                            reasons += _contract_reasons(test["content"], project, external, known, runnable)
                        # The exports the contract fixes, for a file that takes exports. (Not bound to ``fixed``: that
                        # name is the design's list, which the scenario and performance files below are held to.)
                        taking = own_exports if leaf in own else exports
                        if taking is not None:
                            reasons += _es_contract_reasons(test, plan["inventory"], taking, tree)
                    taken.add(test["path"])
                    if reasons:
                        rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": reasons})
                    elif language is not None:
                        candidates.append({**test, "capability": leaf, "language": language,
                                           "check": _check(command(leaf), leaf, test, numbered())})
                    else:
                        # What the file calls of the project outside the callbacks of its tests (``loaded``), and of
                        # those calls and those in a hook that runs once before the tests the ones that cost the file
                        # its cases under the runner of the leaf's form (asked_as; ``late``, COSTS_CASES): what a trial
                        # says of each, and when, is _knockout_notes'.
                        if asked_as(leaf)[0] == ecosystems.PYTHON:
                            loaded, late = _calls_while_loaded(test["content"], roots), []
                        else:
                            loaded, late = (_es_calls_while_loaded(test["content"], test["path"], plan["inventory"], tree, places)
                                            for places in (None, COSTS_CASES.get(asked_as(leaf)[1]["runner"], ("top", "describe"))))
                        candidates.append({**test, "capability": leaf, **({"loaded": loaded} if loaded else {}),
                                           **({"late": late} if late else {}),
                                           # A file of a leaf with a command of its own: reviewed among files of its kind.
                                           **({"apart": asked_as(leaf)[0]} if leaf in own else {}),
                                           "check": _check(command(leaf), leaf, test, numbered())})
                # The scenario files of the answer: gated like the test files, with the rules of their own form.
                # Tests and scenario files together are at most MAX_TESTS for a leaf and round, as tests alone
                # were: what a round may cost to try and to review stays what it was.
                proposed = answer.get("scenarios") or []
                room = MAX_TESTS - len(answer["tests"]) if proposed else 0
                for test in proposed[max(0, room):]:
                    taken.add(test["path"])
                    rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": list(TOLD.TOO_MANY),
                                     "scenario": True})
                for test in proposed[:max(0, room)]:
                    test = _standing_for(_known_labels(test, leaf, nodes[leaf], manifest), standable)
                    if "content" not in test:
                        text = _written(receipt["workspace"], test["path"], leaf, place=located.get(leaf), language=language)
                        if text is None:
                            taken.add(test["path"])
                            misnamed = language is not None and not _compiled_path(test["path"], leaf, language, "scenario")
                            rejected.append({"round": number, "capability": leaf, "path": test["path"],
                                             "reasons": _misnamed(leaf, language, "scenario") if misnamed else list(TOLD.NO_CONTENT),
                                             "scenario": True})
                            continue
                        test = {**test, "content": text}
                    if language is not None:
                        # A scenario file of a compiled language: gated by its path and by what its toolkit reads
                        # in its text, its cases held to what a case of any scenario file is (_compiled_reasons).
                        # No function is taken out of it: no parser of the harness reads it.
                        held[test["path"]] = len(_compiled_cases(language, "scenario", test["content"]) or ())
                        reasons = ["scenarios_not_offered"] if launched(leaf) is None else (
                            _compiled_reasons(test, leaf, tree, taken, language, "scenario", originals)
                            + _gpu_reasons(test, devices, gpu_limit))
                        taken.add(test["path"])
                        if reasons:
                            rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": reasons,
                                             "scenario": True})
                        else:
                            candidates.append({**test, "capability": leaf, "scenario": True, "language": language,
                                               "check": _scenario_check(command(leaf), launched(leaf), leaf, test, numbered())})
                        continue
                    # A function the harness cannot use (its form, a name no case may have) is
                    # taken out of the file, and the file goes on with the others (_usable_scenarios). The
                    # leaf's later sessions, where it has any, are told, as of a refusal.
                    held[test["path"]] = len(_scenario_functions(test["content"]) or ())  # as its designer wrote it
                    started = launched(leaf)  # the leaf's own where it has a command of its own, else the one command's
                    test = _usable_scenarios(test, originals) if started is not None else test
                    if test.get("cut"):
                        feedback.setdefault(leaf, []).append({"path": test["path"], "reasons": _cut_note(test["cut"])})
                    reasons = ["scenarios_not_offered"] if started is None else (
                        _scenario_reasons(test, leaf, tree, taken, owned, originals, fixed)
                        + _borrowed(test["content"], modules.get(leaf)) + _gpu_reasons(test, devices, gpu_limit))
                    if graph and started is not None:
                        reasons += _contract_reasons(test["content"], project, external, known, runnable)
                    taken.add(test["path"])
                    if reasons:
                        rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": reasons,
                                         "scenario": True})
                    else:
                        candidates.append({**test, "capability": leaf, "scenario": True,
                                           # (Of a leaf with a command of its own: carried as its test files carry it.)
                                           **({"apart": asked_as(leaf)[0]} if leaf in own else {}),
                                           "check": _scenario_check(command(leaf), started, leaf, test, numbered())})
                # The performance files of the answer, where the session was asked for them: gated like the
                # test files, with the rules of their kind. A count file is tried with the tests; a benchmark
                # file is timed after them (performance.trial).
                listed = (answer.get("performance") or []) if not index and leaf in asks else []
                measured_paths.update(test["path"] for test in listed)
                in_files = set()  # scope "declared": the claims the files of this answer name, as their gate reads them
                for test in listed[kernel.MAX_FILES:]:
                    taken.add(test["path"])
                    rejected.append({"round": number, "capability": leaf, "path": test["path"],
                                     "reasons": list(TOLD.TOO_MANY_PERFORMANCE), "performance": test["kind"]})
                for test in listed[:kernel.MAX_FILES]:
                    kind = test["kind"]
                    test = {"path": test["path"], "kind": kind, **({"content": test["content"]} if "content" in test else {}),
                            # Scope "declared": which claim each bench_ function measures, as the answer says it.
                            **({"claims": test.get("claims") or []} if by_claim is not None else {}),
                            # A leaf of a compiled language: the language its files are read in (the gates, _measures).
                            **({"language": timed_in(leaf)} if timed_in(leaf) else {})}
                    if "content" not in test:
                        # (At the leaf's place, as its test and scenario files are read: _written.)
                        text = _written(receipt["workspace"], test["path"], leaf, True, located.get(leaf), spoken(leaf),
                                        timed_in(leaf))
                        if text is None:
                            taken.add(test["path"])
                            rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": list(TOLD.NO_CONTENT),
                                             "performance": kind})
                            continue
                        test = {**test, "content": text}
                    if by_claim is not None:
                        # In the answer's entry, or in the comment above a benchmark of a language that has that line;
                        # and, where no benchmark of such a file can be read, in any comment line of it (_claim_lines).
                        in_files.update(_claims_named(test).values())
                        in_files.update(_claim_lines(test))
                    reasons = _performance_reasons(test, leaf, tree, taken, owned, starts, collected, called,
                                                   claims=None if by_claim is None else handed_now.get(leaf, []),
                                                   listed=fixed, record=timed_record(leaf), place=located.get(leaf))
                    if kind == "count":
                        reasons += _borrowed(test["content"], modules.get(leaf))
                    if graph:
                        reasons += _contract_reasons(test["content"], project, external, known, runnable)
                    if exports is not None and timed_in(leaf) == languages.NODE:
                        # A benchmark file of ES modules enters through the external contract as a test file of
                        # the design does: by the exports of the project's files that the contract fixes.
                        reasons += _es_contract_reasons(test, plan["inventory"], exports, tree)
                    taken.add(test["path"])
                    if reasons:
                        rejected.append({"round": number, "capability": leaf, "path": test["path"], "reasons": reasons,
                                         "performance": kind})
                        continue
                    found = {"path": test["path"], "content": test["content"], "capability": leaf, "performance": kind,
                             "functions": _measures(test), **({"language": timed_in(leaf)} if timed_in(leaf) else {}),
                             # A file that runs under the command of its leaf's own carries it, as the leaf's test files
                             # do: a benchmark file of another generator than the native one (of ES modules: it runs
                             # under that command's test runner), which is then reviewed among the leaf's files, by that
                             # command's instructions, where its files ran and with its list. A count file and a native
                             # benchmark file are started by the one command whatever the leaf (their checks, below),
                             # and carry none. (A job gives a command of its own to leaves of ES modules alone, whose
                             # generator is never the native one: for a job this is every performance file of such a leaf.)
                             **({"apart": asked_as(leaf)[0]} if leaf in own and not generator(leaf).native else {})}
                    if by_claim is not None:
                        # The file's claims, as its reviewer is told them, and its device: its claims' (the gate
                        # let no file through that has two).
                        handed_claims = {claim["id"]: claim for claim in handed_now.get(leaf, [])}
                        found["claimed"] = [_claim_told(handed_claims[name]) for name in dict.fromkeys(
                            function["claim"] for function in found["functions"])]
                        found["device"] = "gpu" if any(claim["device"] == "gpu" for claim in found["claimed"]) else "cpu"
                        if len(found["functions"]) > most:
                            # More functions than the job accepts in all: it can never be taken, so it is refused
                            # before it is tried, with the room the job has. (Every other file is tried and held
                            # to the cap when it is accepted: one that does not fit then waits, since a review may
                            # still take away what the job holds.)
                            rejected.append({"round": number, "capability": leaf, "path": test["path"], "performance": kind,
                                             "reasons": _beyond(most, most - holding(), len(found["functions"]))})
                            capped.append((rejected[-1], leaf, [function["name"] for function in found["functions"]]))
                            why.update(dict.fromkeys((function["claim"] for function in found["functions"]),
                                                     "beyond_max_benchmarks"))
                            continue
                    suffix = numbered()
                    if kind == "count":
                        candidates.append({**found, "check": _count_check(template, leaf, test, suffix)})
                    else:
                        name = "performance-" + _slug(leaf) + "-" + suffix
                        benchmarks.append({**found, "check": (
                            kernel.benchmark_check(template, starts, name, leaf, test["path"], found.get("device"))
                            if generator(leaf).native else
                            generator(leaf).check(command(leaf), name, leaf, test["path"], found.get("device"), timed_record(leaf)))})
                said = (answer.get("performance_none") or "").strip() if not index and leaf in asks else ""
                if said and by_claim is not None:
                    # Scope "declared": the designer says why it writes no benchmark, and that holds for every
                    # claim of its session that no file of this answer names, also beside a file for another
                    # claim. Such a claim is declined: nobody is asked for it again.
                    named_now = in_files | {entry.get("claim") for test in listed for entry in test.get("claims") or []
                                            if isinstance(entry, dict)}
                    dropped = [claim["id"] for claim in handed_now.get(leaf, []) if claim["id"] not in named_now]
                    closed.update(dict.fromkeys(dropped, "designer_declined"))
                    if dropped:
                        declined[leaf] = _reason(answer["performance_none"])  # (a file that waits for them: replaced)
                elif said and not listed:
                    declined[leaf] = _reason(answer["performance_none"])  # nothing of the leaf is worth measuring
                # The original tests this answer leaves out whole, with its reason: the leaf's latest answer
                # stands. Not a test that a file of the leaf stands for, or stood for in an earlier answer:
                # what the answer says of it in excluded is the part that file left out, and the test is
                # open until an accepted file stands for it (see the docstring). Nor one it calls unverifiable.
                for key in named | set(cannot):
                    left.get(leaf, {}).pop(key, None)
                # Nor does an earlier answer's word of a part it left out stand, for a test this answer's file
                # stands for: said again below where this answer says it, else the file stands for all of it.
                for key in stands_now:
                    parted.get(leaf, {}).pop(key, None)
                for item in answer.get("excluded") or []:
                    if item["test"] in mine and item["reason"].strip() and item["test"] not in cannot:
                        # Kept apart where it does not count, so that the record can say why such a test stays unverified.
                        (parted if item["test"] in named else left).setdefault(leaf, {})[item["test"]] = _reason(item["reason"])
                unverifiable.setdefault(leaf, {}).update(cannot)
            # Where the timing would run on this machine while other designers of the round still write, the
            # benchmark files wait for the round's last settling (the docstring says why); that one times them
            # with its own, in the order a round without waves has them.
            if not last:
                if benchmarks and (by_claim is not None or _timed_here(timing)):
                    held_back.extend(benchmarks)
                    benchmarks = []
            elif held_back:
                benchmarks = sorted(held_back + benchmarks, key=lambda test: first_at[test["capability"]])
                held_back.clear()
            if (candidates or benchmarks) and time.time() >= tried_by:
                rejected.extend(_rejection(number, test, ["design_deadline"]) for test in candidates + benchmarks)
            elif candidates or benchmarks:
                tell("trial", number, files=len(candidates) + len(benchmarks))
                _commit(tree, head, candidates + benchmarks)
                passed, failed, survived = _trial(
                    tree, plan, candidates, trying,
                    directory / (f"baseline-{number}.json" if wave == 1 else f"baseline-{number}-w{wave}.json"),
                    number, tried_by, oracles=oracles, **lending, **wording) if candidates else ([], [], [])
                rejected.extend(failed)
                tried_now.extend(passed)
                wanted = {test["path"]: test.get("gpus") or 1 for test in candidates}
                starved = [wanted.get(item["path"], 1) for item in failed if NO_GPU in item["reasons"]]
                if devices and starved:
                    # Files of the round asked for GPUs and their batches got none. What a designer was told came
                    # from the job's settings (on a node, nothing can be asked of a device before a batch is sent);
                    # the trial is what found out. The rounds after this one are not offered what was not had: one
                    # more batch that waits its time out for every round would buy nothing. Files are tried in
                    # batches by the number they ask for, so a file that asked for more than the others says
                    # nothing of what fewer can have: a file may then ask for one less than the fewest that were
                    # not had, and the two roles are told that number. Only where a file that asked for one got
                    # none is no GPU offered any more, and a file that asks for one is then refused before it
                    # runs (GPU_NOT_OFFERED).
                    gpu_limit = min(gpu_limit, min(starved) - 1)
                    devices = gpu_limit > 0
                    for told in (told_gpu, environment or {}, *environments.values()):  # the designers, and the reviewers
                        told.pop("gpus", None)
                        told["gpu"] = devices
                        if devices:
                            told["gpus"] = gpu_limit
                # The benchmark files of the round, timed on the original and on the original with their leaf
                # slowed: a function that noticed the slowdown is a criterion. A file with a function that is
                # none goes back whole, with why, where its leaf will be asked again: a round may follow and the
                # leaf has no other performance file from this round (a leaf that has one is not asked again, so
                # the feedback would have no reader). Otherwise it is kept for the functions that are criteria.
                # A file sent back for a part of it is kept aside (reserve).
                measurements = _timed(tree, plan, benchmarks, performance, policy, tried_by, timing, prepared) if benchmarks else []
                # (The count files of the whole round: a benchmark file that waited for the round's last settling
                # is timed after the settling that tried its leaf's count file.)
                settled = {test["capability"] for test in tried_now if test.get("performance")} | {
                    test["capability"] for test, others in measurements if not others}
                # Scope "declared": the claims that have a benchmark, or get one from a file of this round whose
                # functions are all criteria; and the files of the round that are to be accepted (``ready``), which
                # are held to the cap below, in the owner's order of their claims.
                benchmarked = benched([test for test, others in measurements if not others]) if by_claim is not None else set()
                good, ready = [], []
                for test, others in measurements:
                    cases = test["trial"]["cases"]
                    if any(case.get("reason") == kernel.SLOWED_NOT_BUILT for case in cases):
                        # The original with this leaf slowed gives no program: no workload of the leaf can be shown
                        # to measure it. That is final for the leaf and no fault of the file: nobody is asked for
                        # it again, and the contract says why its claims are not measured.
                        rejected.append(_rejection(number, test, [kernel.SLOWED_NOT_BUILT, *others]))
                        unslowable[test["capability"]] = kernel.SLOWED_NOT_BUILT
                        if by_claim is not None:
                            closed.update({claim["id"]: kernel.SLOWED_NOT_BUILT for claim in open_claims(test["capability"])})
                        continue
                    if by_claim is not None and test["trial"].get("reason") == "no_gpu_available":
                        # No GPU could be had for the file's batch. That is final for its claims, and no fault of
                        # the file: nobody is asked for them again (the contract says why they are not measured).
                        rejected.append(_rejection(number, test, ["no_gpu_available", *others]))
                        closed.update(dict.fromkeys((function["claim"] for function in test["functions"]), "no_gpu_available"))
                        continue
                    # Scope "declared": a file that was timed on the original is a measurement of its claim also
                    # where none of its functions is a criterion (it goes back like any file with such a function
                    # while a round may follow, and is kept at the end).
                    usable = any(case.get("criterion") for case in cases) or (
                        by_claim is not None and any(kernel.timed_on_original(case) for case in cases))
                    # Whether somebody would read why the file went back: its leaf is asked again (a claim of the
                    # file has no other benchmark; under "leaves": the leaf has no other performance file).
                    reread = (not {function["claim"] for function in test["functions"]} <= benchmarked) if by_claim is not None \
                        else test["capability"] not in settled
                    refused = (["no_performance_criterion", *others] if not usable
                               else ["benchmark_not_a_criterion", *others] if others and more and reread else None)
                    if by_claim is not None:  # why a claim of the file has no benchmark from it
                        for case in cases:
                            if not kernel.timed_on_original(case) or refused is not None and not case.get("criterion"):
                                why[case.get("claim")] = case.get("reason")
                    if refused is None:
                        (ready if by_claim is not None else good).append(test)
                        continue
                    rejected.append(_rejection(number, test, refused))
                    if refused[0] == "benchmark_not_a_criterion" and by_claim is not None:
                        waiting.append((test, rejected[-1]))
                    elif refused[0] == "benchmark_not_a_criterion":
                        aside = reserve.setdefault(test["capability"], [])
                        # (Where the leaf stands among those the end may take a file back for: fall_back.)
                        reserved_at.setdefault(test["capability"], (number, first_at[test["capability"]]))
                        if aside and aside[0][1]["round"] != number:  # an earlier round's: this round's replace them
                            aside.clear()
                        aside.append((test, rejected[-1]))
                # Scope "declared": the cap counts what is accepted. The round's files are taken in the owner's
                # order of their claims, each while it fits beside what the job holds and what is kept for the
                # other claims that have no benchmark yet. One that does not fit now waits: it is refused with
                # the room it had, its designer may send a smaller one, and the end takes it if it then fits.
                for test in sorted(ready, key=lambda test: min(rank_of[function["claim"]] for function in test["functions"])):
                    file_claims = {function["claim"] for function in test["functions"]}
                    fits = most - holding(good) - kept_for_others(file_claims, good, min(rank_of[name] for name in file_claims))
                    if len(test["functions"]) <= fits:
                        good.append(test)
                        for case in test["trial"]["cases"]:
                            if kernel.timed_on_original(case):
                                why.pop(case.get("claim"), None)
                        continue
                    rejected.append(_rejection(number, test, _beyond(most, fits, len(test["functions"]))))
                    capped.append((rejected[-1], test["capability"], [function["name"] for function in test["functions"]]))
                    waiting.append((test, rejected[-1]))
                    why.update(dict.fromkeys(file_claims - benched(good), "beyond_max_benchmarks"))
                if by_claim is not None:
                    # What this round's trial timed and the job holds or lets wait: a later word of its designer
                    # on the claims of a file that waits (replaced, below). The files of one round stand beside
                    # each other, and one whose later file the trial refused keeps waiting: it is still the claim's.
                    timed_files.extend((number, test) for test in [*good, *(
                        test for test, rejection in waiting if rejection["round"] == number)])
                # A round replaces what an earlier one left of a leaf only when a file of the leaf was tried in
                # it: an empty answer, files refused before they ran or a round too late to be tried show nothing.
                # Nor does a round that only corrected vetoed files of a leaf: it asked for no new test of it.
                for leaf in {test["capability"] for test in tested(candidates)} - alone - set(revising):  # asked for tests
                    survivors.pop(leaf, None)
                    spare.pop(leaf, None)
                for test in tested(survived) if graph else ():  # a count file is never kept as a pinned test
                    if test.get("language"):
                        continue  # nor a file of a compiled language: no gate showed that it enters through the contract
                    survivors.setdefault(test["capability"], []).append(
                        (test, next(item for item in failed if item["path"] == test["path"])))
                # The survivors ran beside files that are now dropped. A refused benchmark file is none: it ran
                # in a process of its own, and no file of its leaf imports from it (_borrowed).
                stale |= bool(passed and failed)
                accepted.extend(passed + good)
                head = _commit(tree, head, passed + good)
                # The leaves this round leaves that note for, by the docstring's rule: asked for tests, not told
                # before, and every accepted test file of theirs marked by its trial.
                for leaf in sorted({test["capability"] for test in tested(passed)} - only - set(revising) - noted_errors) \
                        if more else ():
                    files = [test for test in tested(accepted) if test["capability"] == leaf]
                    if all(test.get(ERRORS_ONLY) for test in files):
                        noting.append(leaf)
                # Not a leaf that was asked with the note: it has a valid test, which fails by behavior with the leaf
                # knocked out, so importing does not need the leaf whatever a later file of it showed alone; given
                # up as broken, a veto of that test would not go back to its designer.
                lost = {item["capability"] for item in failed if BREAKS_IMPORT in item["reasons"]} - prompted
                if more:  # said, so a leaf given up never reads as a designer that was not needed
                    failures.extend({"round": number + 1, "capability": leaf, "status": BREAKS_IMPORT} for leaf in sorted(lost))
                broken.update(lost)
                # A leaf without an accepted test whose files of this round all failed on the original for what is
                # not there where the checks run: no designer could change that, so none is asked for it again.
                # Every refusal of the leaf in this round is read, also of a file that was refused before it ran:
                # that one can still be corrected, so the leaf is asked again.
                for leaf in sorted({item["capability"] for item in failed} - {test["capability"] for test in tested(accepted)}):
                    if not imports:
                        imports.append(_project_imports(tree, set(plan["inventory"])))
                    missing = _environment_lacks([item for item in rejected
                                                  if item["round"] == number and item["capability"] == leaf],
                                                 imports[0], set(plan["inventory"]))
                    if missing:
                        absent[leaf] = missing
                        if more:
                            failures.append({"round": number + 1, "capability": leaf, "status": ENVIRONMENT_MISSING,
                                             "missing": missing})
                        if lacking is not None:
                            try:
                                lacking(leaf, missing)
                            except OSError:
                                pass
            # The files of this round's answers, each as the harness read it: as it ran, for one that passed the
            # gates before a run; else as its answer gave it or its session left it (_listed_files). The refused
            # ones are kept for the session that is asked again about their leaf (earlier): the latest refusal
            # of a path stands. A file's text is its own leaf's alone, whatever path an answer wrote.
            read = {(test["capability"], test["path"]): test["content"] for test in candidates + benchmarks}
            latest = when
            for (leaf, index, _), sessions in zip(units, receipts):
                if sessions[-1]["status"] == "completed":
                    for path, text in _listed_files(sessions[-1]["result"], sessions[-1]["workspace"], leaf,
                                                    not index and leaf in asks, located.get(leaf), spoken(leaf),
                                                    timed_in(leaf)).items():
                        read.setdefault((leaf, path), text)
            if by_claim is not None:
                replaced()  # after the round's files and its declines: a round without a file may decline a claim
            for item in rejected[mark:]:
                if item["round"] == number:
                    feedback.setdefault(item["capability"], []).append({"path": item["path"], "reasons": item["reasons"]})
                    if _kept_as_file(read.get((item["capability"], item["path"]))):
                        earlier.setdefault(item["capability"], {})[item["path"]] = (
                            when, read[item["capability"], item["path"]])
            # A leaf whose answers of this round said nothing at all (no file, no original test left out) is
            # told so in its next request (NO_FILE), which would otherwise be the same request again.
            answers = {}
            for (leaf, _, _), sessions in zip(units, receipts):
                if sessions[-1]["status"] == "completed":
                    answers.setdefault(leaf, []).append(sessions[-1]["result"])
            for leaf, given in answers.items():
                # The entry speaks of the leaf's last round, so an earlier one goes when the leaf has answered
                # again: left in, it told a later request that no answer listed a file after one had. And it
                # is said only where something would stay unverified: not to a leaf that has its valid tests
                # and no original test open, which is asked for what it may add.
                if leaf in feedback:
                    feedback[leaf] = [item for item in feedback[leaf] if "path" in item]
                # Nor to a leaf that was only asked to correct refused files: it gave them up, and lacks nothing.
                if (leaf not in only or pending(leaf)) and leaf not in rework and leaf not in valued and not any(
                        answer.get(key) for answer in given for key in (
                            "tests", "scenarios", "excluded", "unverifiable", "performance", "performance_none")):
                    feedback.setdefault(leaf, []).append({"reasons": list(TOLD.NO_FILE)})
            # Last, so that it stands in the leaf's next request: an entry of no file, as NO_FILE is.
            for leaf in noting:
                noted_errors.add(leaf)
                reminded.add(leaf)
                feedback.setdefault(leaf, []).append(
                    {"reasons": list(TOLD.ERROR_CASES if asked_as(leaf)[0] == ecosystems.PYTHON else TOLD.ES_ERROR_CASES)})

        # The sessions of the round, all at once, and what follows them. Without ``waves`` as it always was: what
        # follows comes when the last session has ended and the pool is closed. Where a session raises, or the
        # design is stopped while they run, the round is left at once and the sessions that still wait for a
        # worker are not started (Executor.map cancels them); the ones that run end as they end.
        if not waves:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                answered = dict(zip(order, pool.map(design, [units[position] for position in order])))
            settle(units, [answered[position] for position in range(len(units))], 1)
            return
        # In a design with ``waves``: what follows comes for the leaves whose sessions have ended, while the others
        # still write (a leaf's sessions are settled together). Whatever is settled, it is in the order of ``units``.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            started = {position: pool.submit(design, units[position]) for position in order}
            unsettled, turn = set(started), 0

            def due():
                """The sessions to settle now: those of the leaves whose sessions have all ended."""
                writing = {units[position][0] for position in unsettled if not started[position].done()}
                return sorted(position for position in unsettled if units[position][0] not in writing)
            try:
                while unsettled:
                    wait([started[position] for position in unsettled], return_when=FIRST_COMPLETED)
                    chosen = due()
                    if not chosen:  # a session of a leaf ended whose other sessions go on
                        wait([started[position] for position in unsettled if not started[position].done()],
                             return_when=FIRST_COMPLETED)
                        continue
                    turn += 1
                    if turn == 1 and time.time() < cutoff and len(chosen) < len(unsettled):
                        # The round's first settling, and not its last: a session of the round may still start. It
                        # waits for a worker (more sessions than workers) or its worker took it this moment, and a
                        # worker is free when a session ends, which is when a settling begins; or it is asked for
                        # later, to finish the files of a session that still runs and ends without its answer. Such
                        # a session would wait for a whole settling to copy the tree, and sessions and trials would
                        # take turns. The tree still is what the round found: a copy of it is kept, and the sessions
                        # that ask from here on copy that one, whatever is being settled, so no session of a round
                        # waits for a settling. (A copy was kept only where a session had not asked for its own
                        # yet: in a round whose sessions all had a worker a finishing session still waited. Once
                        # the time rounds start in is over no session starts, and after the round's last settling
                        # none is left: a copy would have no reader.)
                        turns.keep(tree, directory / "kept" / "tree")
                    with turns.changing():
                        # The wave's leaves, chosen once more now that the settling has the tree: the round's copy
                        # took its time (half a minute for a small tree, minutes for a large one), and so does a
                        # session's copy that the settling waited for, and designers ended meanwhile. Their leaves
                        # are of this wave. (They were not, chosen before the copy: their files waited for the
                        # whole trial of the first wave and were tried in a wave of their own, and a call that is
                        # taken again, whose sessions all return within moments, ran two trials where one does.)
                        chosen = due()
                        try:
                            settle([units[position] for position in chosen],
                                   [started[position].result() for position in chosen], turn, last=len(chosen) == len(unsettled))
                        except BaseException:
                            turns.leave()  # said while the settling still has the tree: a session that waits sees it
                            raise
                    unsettled.difference_update(chosen)
                    if unsettled:  # said again: after a wave's trial the design waits for its designers, as before it
                        tell("designers", number, leaves=len({units[position][0] for position in unsettled}),
                             sessions=len(unsettled))
            except BaseException:
                # The design is being left (a wave's trial raised, the worker is stopped) while sessions of the round
                # may still wait for a worker or for the tree, which a settling that did not end leaves at the commit
                # of its candidates. None of them starts: what it wrote would be no call's. A session that runs ends
                # as it ends, before the error leaves the design (a call that is taken again takes it over).
                turns.leave()
                for session in started.values():
                    session.cancel()
                raise
            finally:
                pool.shutdown(wait=True)  # the sessions that run have ended: none copies the kept tree any more
                turns.drop()
        # The files the round accepted, in the order a round without waves has them (the tests in the order of the
        # round's sessions, then the benchmark files), whichever designer ended first: what a later session is told
        # of them, and so its key, and the order of the checks the plan gets do not follow the clock. (Under scope
        # "declared" the benchmark files were taken by one settling, in the owner's order.)
        mine = accepted[held_before:]
        accepted[held_before:] = sorted(
            mine, key=lambda test: (test.get("performance") == "time",
                                    first_at[test["capability"]] if by_claim is None or test.get("performance") != "time" else 0))

    def noted(files, offered, answered=()):
        """What a review is told of each of ``files`` (accepted ones) and of the survivors ``offered``
        beside the file itself (_review's ``notes``): what the knockout of its leaf showed (WITHHELD
        for a file that passed with the leaf's functions knocked out and failed only without what a
        preparation built from the leaf's files, which its trial marked: _trial), and, in
        the review after a veto went back, the vetoes of the first review that the file answers
        (``answered``: those vetoes, [(file, reasons)]): the one of the file that lay at its path, and
        those of files that stood for an original test it stands for (a session that is asked again
        may write another file for such a test). A benchmark file has no knockout: its trial timed it.
        And of the original tests a file stands for, those that were marked for their designer as
        depending on a clock or a helper inside the project, with their marks (``marked``): the
        designer was told to change how such a test makes time pass, and the reviewer, told nothing,
        was to veto a file that no longer gives the input the original gave. And of those original
        tests, the ones of which the file's designer said it left a part out, with what it said
        (``left_out``): a part that needs a device which cannot be had is no reason for a veto only
        where the designer declared it, since only what is declared is recorded as checked by nothing."""
        notes = {}
        for test in [*files, *offered]:
            entry = {} if test.get("performance") == "time" else {
                "knockout": "survived" if any(test is item for item in offered)
                else WITHHELD if test.get("knockout") == WITHHELD
                else "extension" if test.get(extension_knockout.PAIR)
                else "none" if test["capability"] in functionless else "failed"}
            earlier_vetoes = [{"path": old["path"], "reason": reasons[1]} for old, reasons in answered
                              if reasons[0] == "reviewer_veto" and old["capability"] == test["capability"]
                              and (old["path"] == test["path"]
                                   or set(old.get("migrates", ())) & set(test.get("migrates", ())))]
            if earlier_vetoes:
                entry["earlier_vetoes"] = earlier_vetoes
                # Where the refused file lay at this path: which functions of this file (of a vitest file: which
                # of its cases) are what the first reviewer read. A session that is asked again may correct that
                # file, or write another at its path, and what the first reason calls sound holds only of what
                # did not change.
                before = [old["content"] for old, reasons in answered if reasons[0] == "reviewer_veto"
                          and old["capability"] == test["capability"] and old["path"] == test["path"]]
                if before:
                    entry["unchanged"] = _unchanged(before[-1], test["content"], test["path"])
            marks = [{"test": key, **marked[key]} for key in test.get("migrates", ()) if key in marked]
            if marks:
                entry["marked"] = marks
            # What the file's designer said it left out of an original test the file stands for (parted): the
            # reviewer was told that the job records such a part, and could not see whether anything was said.
            parts_said = [{"test": key, "reason": parted[test["capability"]][key]} for key in test.get("migrates", ())
                          if key in parted.get(test["capability"], {})]
            if parts_said:
                entry["left_out"] = parts_said
            if entry:
                notes[test["path"]] = entry
        return notes

    def review(fresh, leaves, where, number, answered=()):
        """Review ``number``, in ``where``: of ``fresh`` (accepted tests no review has seen) and, beside them,
        of the survivors of ``leaves``, also of a leaf that has an accepted test: the same review may
        veto that test, or the run of the tests together may drop it, and what the leaf's other files
        showed would then be lost unreviewed. What it vetoes is dropped; a survivor it accepts is
        kept aside (``spare``). ``answered``: the vetoes of the review before this one that went back
        to a designer, which the files of this one answer (noted). Returns the vetoes (_review); []
        without a file."""
        nonlocal accepted, head, stale
        offered = [pair for leaf in leaves if leaf not in broken for pair in survivors.pop(leaf, ())]
        if not fresh and not offered:
            return []
        if offered:  # in the tree, where the reviewer reads the files
            _commit(tree, head, [test for test, _ in offered])
        tell("review", number, files=len(fresh) + len(offered))
        vetoes = _review(tree, nodes, fresh + [test for test, _ in offered], where, reviewer, end, workers, listing,
                         environment, noted(fresh, [test for test, _ in offered], answered),
                         kind=written or ecosystems.PYTHON, runner=form["runner"] if form else None,
                         manifest=manifest, **({"left_out": removed_told} if removed_told else {}),
                         environments=environments,
                         listings={asked_as(leaf)[0]: own_listing for leaf in own} if own_listing else None)
        rejected.extend(_rejection("review", test, reasons) for test, reasons in vetoes)
        vetoed = [test for test, _ in vetoes]
        ran = [test for test in accepted if test.get("performance") != "time"]  # the files that ran together
        stale |= 0 < len([test for test in ran if test in vetoed]) < len(ran)
        accepted = [test for test in accepted if test not in vetoed]
        for test, rejection in offered:
            if test not in vetoed:
                # One file for a path: a later round may have written a file where an earlier one's lay.
                aside = spare.setdefault(test["capability"], [])
                aside[:] = [pair for pair in aside if pair[0]["path"] != test["path"]] + [(test, rejection)]
        head = _commit(tree, base, accepted)
        return vetoes

    def out_of_scope(tests, label):
        """The files of ``tests`` (accepted ones) that fail in the job's scope baseline tree (``scope``),
        each with why, as vetoes are returned: [(test, reasons)]. They are dropped from the accepted
        files and are rejections of round ``label``. [] without ``scope``, and when the time for trials
        is over: the files are then held to the scope by the capture that follows the design."""
        nonlocal accepted, head, stale
        chosen = [test for test in tests if test.get("performance") != "time" and test["check"]["name"] in oracles]
        # Like any trial, it does not start in the time kept for the review that follows it (tried_by).
        if scope is None or not chosen or time.time() >= tried_by:
            return []
        # The design's other accepted files are in the tree meanwhile: a file may import from one of its leaf.
        # With files of a compiled language among them, the trial is told what the run before the sessions
        # found for each language in a tree that holds what a candidate holds (``editions``): a file whose own
        # build fails without the removed capabilities is the file's fault only where the project builds.
        built = {language: edition.get("built") for language, edition in editions.items()}
        refused = scope(chosen, oracles, [test for test in accepted if all(test is not item for item in chosen)],
                        **({"editions": built} if built and any(test.get("language") for test in chosen) else {}))
        found = [(test, refused[test["path"]]) for test in chosen if test["path"] in refused]
        if not found:
            return []
        rejected.extend(_rejection(label, test, reasons) for test, reasons in found)
        gone = [test for test, _ in found]
        ran = [test for test in accepted if test.get("performance") != "time"]  # the files that ran together
        stale |= 0 < len([test for test in ran if test in gone]) < len(ran)
        accepted = [test for test in accepted if test not in gone]
        head = _commit(tree, base, accepted)
        return found

    # Before any designer of vitest files is asked: whether a file where a designed one stands runs at all
    # with the command (_uncollected). Where it does not, nobody is asked, and each leaf's failure says why.
    # For a design of Jest files it also settles which of Jest's two words for a pattern the project's
    # configuration takes: the command is the step's from here on, for every file. And for a design of
    # vitest files, where the project's configuration collects no file under DESIGNED_TESTS, where each
    # leaf's files stand instead (``located``); a leaf with no such place is asked nothing (due).
    if written not in (None, ecosystems.PYTHON) and time.time() < cutoff and any(
            due(leaf) for leaf in targets if leaf not in compiled and leaf not in own):
        asking = [leaf for leaf in targets if leaf not in compiled and leaf not in own and due(leaf)]
        uncollected, template, found = _uncollected(tree, template, manifest.get(dependencies.FIELD) or (), plan, asking,
                                                    cutoff)
        if environment is not None:
            # The reviewers are told where the tests ran: with the command the step goes on with, as the
            # designers are. Before, a review of Jest files was shown the command Jest had refused.
            environment["argv"] = template["argv"]
        failures += [{"round": 1, "capability": leaf, "status": NOT_COLLECTED, "detail": uncollected[leaf]}
                     for leaf in asking if leaf in uncollected]
        unplaced.update(uncollected)
        located.update(found)
        if placed is not None:
            placed.update(found)
    # The same run for the leaves with a command of their own (``own``), with that command: once for the leaves
    # of one command. What it settles (the word Jest takes for a pattern) is those leaves' command from here on.
    for started in {json.dumps(own[leaf], sort_keys=True): own[leaf] for leaf in targets if leaf in own}.values():
        asking = [leaf for leaf in targets if leaf in own and own[leaf] == started and due(leaf)]
        if not asking or time.time() >= cutoff:
            continue
        uncollected, settled, found = _uncollected(tree, started, manifest.get(dependencies.FIELD) or (), plan, asking, cutoff)
        failures += [{"round": 1, "capability": leaf, "status": NOT_COLLECTED, "detail": uncollected[leaf]}
                     for leaf in asking if leaf in uncollected]
        unplaced.update(uncollected)
        located.update(found)
        own.update({leaf: settled for leaf in own if own[leaf] == started})
        # The reviewers of these leaves' files are told where the files ran: with the command the step goes on
        # with, as their designers are, and as the one command's reviewers are (above). Before, the review of the
        # Jest files of a leaf with a command of its own was shown the command Jest had refused. (The entry that
        # was made of this command: none where the design has no reviewer.)
        for ran_under in environments.values():
            if ran_under.get("argv") == started["argv"]:
                ran_under["argv"] = settled["argv"]
        if placed is not None:
            placed.update(found)
    # Before any designer of a compiled language's files is asked: whether a file of that language builds and
    # runs where the job's checks run, with the language's command (_compiled_probe: the toolchain is there,
    # the project builds with its build shell). Asked once a language. Where it does not, no leaf of that
    # language is asked (due), each one's failure says why, and the leaf stays what it is without designed
    # tests. What this run built of the tree, every trial of the design builds on.
    editions = {}  # language -> {"built": whether its first file built in a tree that holds what a candidate holds}
    owned_sources = own_sources(plan) if any(leaf in compiled for leaf in targets) else {}  # once, for every language
    for language in dict.fromkeys(spoken(leaf) for leaf in targets if leaf in compiled):
        asking = [leaf for leaf in targets if spoken(leaf) == language and due(leaf)]
        if not asking or time.time() >= cutoff:
            continue
        # Against the original, and then in a tree that holds what a candidate holds: a file the build needs
        # and no candidate will have fails every candidate, and is said now (_edition_probe). Whether the
        # file built in that tree is kept by language (editions), for what asks it of a designed file later.
        editions[language] = {"commit": base, "plan": plan, "prepared": prepared}
        status, said = _compiled_probe(tree, compiled[asking[0]], cutoff,
                                       [name for leaf in asking for name in owned_sources.get(leaf, ())],
                                       edition=editions[language])
        # Where it built, the tree has its first build, and what a build shell could not say before one is
        # known now (under a CMake shell: which source files the configured build compiles). The language's
        # leaves whose own source no knockout reaches are asked again: a designer of one that is named now
        # would be told that the knockout is skipped, and its file could never be shown to enter the leaf.
        late = {} if status is not None else {leaf: entry for leaf, entry in compiled_unreached(plan, tree).items()
                                               if leaf in compiled and compiled[leaf]["language"] == language}
        if status is not None or late:
            # No file of this language can be built here, or none for these leaves can be shown to enter them:
            # they are what they were before a job designed for the language. None of them is a compiled leaf
            # of this design any more; one that the one command asks is asked with it in the rounds below, as
            # it always was, and the others get no designer.
            leaving = [leaf for leaf, record in compiled.items() if record["language"] == language
                       and (status is not None or leaf in late)]
            members = [leaf for leaf in (*targets, *covered) if leaf in leaving]
            why = {leaf: (status, said) if status is not None else (late[leaf]["reason"], late[leaf]["detail"])
                   for leaf in leaving}
            for leaf in leaving:
                del compiled[leaf]
                if leaf in wants:
                    # Nor is it a benchmark target of this call any more: its benchmark files were its language's,
                    # which nothing builds here or whose slowdown would reach nothing of it, and the one command
                    # starts no benchmark file of a leaf of that language. Nobody is asked for one (also not the
                    # one command's designer, where that asks the leaf for its tests), and the design says why in
                    # the step's own words for such a leaf (execution: before a call that knows it).
                    unslowable[leaf] = "no_own_compile_unit" if leaf in late else "no_build_shell"
                    if by_claim is not None:
                        closed.update({claim["id"]: unslowable[leaf] for claim in by_claim.get(leaf, ())
                                       if claim["id"] not in closed})
            back = [leaf for leaf in members if leaf not in evidence and template is not None
                    and asked(nodes[leaf].get("files") or (), written)]
            out = [leaf for leaf in members if leaf not in back]
            failures += [{"round": 1, "capability": leaf, "status": why[leaf][0], "detail": why[leaf][1]}
                         for leaf in asking if leaf in out and leaf not in evidence]
            unplaced.update({leaf: why[leaf][1] for leaf in out})
            # What a knockout can replace in them is read as for any leaf of the one command.
            functionless = _nothing_to_knock_out(tree, plan, targets, compiled)
            prebuilt = set(withheld(plan, prepared)) & functionless
            bare = functionless - prebuilt
            through = _through_extension(tree, plan, policy, prepared, functionless, {
                leaf: command(leaf) for leaf in functionless if leaf not in compiled and asked_as(leaf)[0] == ecosystems.PYTHON})
            # And so is which leaf is told of the files the job keeps: one with nothing to knock out is told of none.
            kept_told = {leaf: files for leaf, files in kept_sources(plan).items() if leaf not in functionless}
            if status is not None and fallen is not None:
                fallen[language] = {"status": status, "detail": said, "leaves": sorted(set(members)),
                                    "asked_with_the_one_command": sorted(set(back))}
            elif status is None and unreached is not None:
                unreached.update({leaf: {**late[leaf], "asked_with_the_one_command": leaf in back} for leaf in leaving})
    for number in range(1, rounds + 1):
        remaining = [leaf for leaf in targets if due(leaf)]
        if not remaining:
            break
        if time.time() >= cutoff:  # recorded, so a short window never reads as designers that found nothing
            # A leaf that was due only for the rework of a refused file lacks nothing: marked as a revision is,
            # so that it is not counted as a design attempt that gave nothing (its file is among the unrevised).
            failures += [{"round": number, "capability": leaf, "status": "design_deadline",
                          **({} if lacks(leaf) else {"revision": True})} for leaf in remaining]
            break
        ask(number, remaining, number < rounds,
            rework={leaf: reworked(leaf) for leaf in remaining if not lacks(leaf) and leaf not in reminded})
    def fall_back():
        """Take the benchmark files that were sent back for a part of them (reserve) for the leaves
        that have no performance file now: no later round gave the leaf one, or a review vetoed
        the one it had. Such a file is kept for the functions that are criteria, as in a last
        round, also where the designer then said that nothing of the leaf is worth measuring: the
        trial showed that something is."""
        nonlocal head
        # Scope "declared": the files that wait (sent back for a function that is no criterion, or too large
        # for the room the job had), in the owner's order of their claims. One is taken when a claim it
        # timed on the original still has no benchmark and it fits into what the cap has left: no round
        # follows, so nothing is kept for other claims now. One that does not fit ends refused for the cap.
        # Then the files that passed their trial and only lacked room, whose claims have a benchmark by
        # now (files of one answer for one claim): each is taken if it fits, so that no file ends refused
        # for the cap in a job that has room. One file stands for a path and for a designer's later word
        # on a claim: what a later round's file replaced was withdrawn when that file was timed (ask).
        ordered = sorted(waiting, key=lambda pair: min(rank_of[function["claim"]] for function in pair[0]["functions"])) \
            if by_claim is not None else []
        for needed in (True, False):
            for pair in ordered:
                test, rejection = pair
                if not any(pair is item for item in waiting):
                    continue  # taken in the first turn
                wanted = {case.get("claim") for case in test["trial"]["cases"] if kernel.timed_on_original(case)} - benched()
                if needed and not wanted:
                    continue  # another file measures its claims: it stays what its round made of it, but see below
                if not needed and (wanted or rejection["reasons"][0] != "beyond_max_benchmarks"):
                    continue  # it did not fit above, or it went back for a function that is no criterion
                fits = most - holding()
                if len(test["functions"]) > fits:
                    if rejection["reasons"][0] != "beyond_max_benchmarks":
                        rejection["reasons"][:] = _beyond(most, fits, len(test["functions"]))
                        capped.append((rejection, test["capability"], [function["name"] for function in test["functions"]]))
                    why.update(dict.fromkeys(wanted, "beyond_max_benchmarks"))
                    continue
                waiting.remove(pair)
                rejected.remove(rejection)
                accepted.append(test)
                head = _commit(tree, head, [test])
                for claim in wanted:
                    why.pop(claim, None)
        have = {test["capability"] for test in accepted if test.get("performance")}
        # In the order in which the rounds' sessions stand, not in the one their designers ended in: without waves
        # the two are one (a round's files are sent back by one settling, in the order of its sessions); with waves
        # each settling adds its leaves, and what the record lists, what a review is given and what a later
        # session is told is taken followed the clock.
        leaves = [leaf for leaf in (sorted(reserve, key=lambda leaf: reserved_at.get(leaf, (math.inf, 0)))
                                    if waves else list(reserve)) if leaf not in have]
        for leaf in leaves:
            reserved_at.pop(leaf, None)
        for test, rejection in [pair for leaf in leaves for pair in reserve.pop(leaf)]:
            rejected.remove(rejection)
            accepted.append(test)
            head = _commit(tree, head, [test])

    fall_back()
    if reviewer is None:
        out_of_scope(list(accepted), "scope")  # refused and dropped: without a reviewer no round follows the rounds
    if reviewer is not None:
        valid = list(accepted)
        # Before the review: what fails without the removed capabilities goes back like a veto, unreviewed.
        outside = out_of_scope(valid, "scope")
        vetoes = outside + review([test for test in valid if all(test is not item for item, _ in outside)],
                                  targets, directory / "review", 1)
        # A veto goes back to the designer once. The leaves the review left without an accepted test,
        # by vetoing a valid file of theirs, or a surviving one when it accepted no other, get one more
        # round with the reviewer's reasons as their feedback, while a round may still start; what it
        # writes is tried and reviewed like any round's, and no round follows that review. So does a
        # leaf whose vetoed file stood for original tests that are open again, whatever else it keeps.
        # A review that gave no verdict has no reason to give, and a leaf whose files broke importing
        # is not asked again.
        kept = {test["capability"] for test in tested(accepted)}

        def unmeasured(leaf):
            """Whether a veto took a performance file of ``leaf``, and the leaf has none left."""
            return measurable(leaf) and any(test["capability"] == leaf and reasons[0] in RETURNED
                                            and test.get("performance") for test, reasons in vetoes)

        def reopened(leaf):
            """Whether a veto took a file that stood for original tests of ``leaf``, and one of them is open again."""
            still = {item["test"] for item in pending(leaf)}
            return any(test["capability"] == leaf and reasons[0] in RETURNED and still & set(test.get("migrates", ()))
                       for test, reasons in vetoes)

        def untested(leaf):
            """Whether the review left ``leaf`` without an accepted test by a veto of a test of it."""
            return leaf not in kept and any(
                test["capability"] == leaf and reasons[0] in RETURNED and not test.get("performance")
                and (test in valid or leaf not in spare) for test, reasons in vetoes)

        # The valid test and scenario files the review vetoed of a leaf that keeps an accepted test and
        # is asked for nothing else of the kind: {leaf: {path: text}}. The leaf's designer corrects them,
        # and writes nothing new (ask). A file that only survived its knockout is none: it is no valid
        # test, and correcting what a reviewer said of it would not make it one.
        revising, standing = {}, {}
        for test, reasons in vetoes:
            leaf = test["capability"]
            if (reasons[0] in RETURNED and not test.get("performance") and test in valid and leaf in kept
                    and leaf not in broken):
                revising.setdefault(leaf, {})[test["path"]] = test["content"]
        # A leaf whose vetoed file stood for original tests that are open again corrects it too, and is
        # given those tests beside it (``standing``), so that the corrected file stands for them again.
        # Not where that is no one revision: more files than a session corrects, more tests than a
        # session is given, or a test that the veto of a file which only survived its knockout opened
        # again. Such a leaf is asked as a leaf that lacks them (the ordinary session, with all its
        # open tests in batches).
        for leaf in [leaf for leaf in revising if reopened(leaf)]:
            still = {item["test"] for item in pending(leaf)}
            mine, every = (
                {key for test, reasons in vetoes if test["capability"] == leaf and reasons[0] in RETURNED
                 and (not corrected or test["path"] in revising[leaf] and test in valid)
                 for key in test.get("migrates", ())} & still for corrected in (True, False))
            if len(revising[leaf]) > MAX_TESTS or len(mine) > MAX_MIGRATIONS or every - mine:
                del revising[leaf]
            else:
                standing[leaf] = [item for item in pending(leaf) if item["test"] in mine]
        # An answer lists at most MAX_TESTS files, so a session is given no more to correct: the first by
        # path. The others are given to nobody, and end among ``unrevised``.
        revising = {leaf: dict(sorted(files.items())[:MAX_TESTS]) for leaf, files in revising.items()}
        again = [leaf for leaf in targets if leaf not in broken and (
            reopened(leaf) or unmeasured(leaf) or untested(leaf) or leaf in revising)]
        # A leaf that is asked again for its vetoed performance file alone is asked for nothing else: a
        # round that tried new tests of it would replace what its earlier rounds left for a pinned test.
        measuring = frozenset(leaf for leaf in again
                              if not reopened(leaf) and not untested(leaf) and leaf not in revising)
        when = next(refusals)
        for test, reasons in vetoes:
            if test["capability"] in again and reasons[0] in RETURNED:
                feedback.setdefault(test["capability"], []).append({"path": test["path"], "reasons": reasons})
                # As the reviewer read it (or as it ran without the removed capabilities): what the session
                # that is asked again starts from, also where the leaf is asked for more than a revision.
                if _kept_as_file(test["content"]):
                    earlier.setdefault(test["capability"], {})[test["path"]] = (when, test["content"])
        late = bool(again) and time.time() >= cutoff
        if late:
            failures += [{"round": rounds + 1, "capability": leaf, "status": "design_deadline",
                          **({"revision": True} if leaf in revising else {})} for leaf in again]
        # Scope "declared": the room this review freed by taking a benchmark file away is offered to the
        # files that wait also where no round follows it (a review that gave no verdict goes back to
        # nobody, and a round may come too late to start). What is taken then is reviewed like a round's
        # files: no file is frozen that no review read.
        freed = by_claim is not None and bool(waiting) and any(test.get("performance") == "time" for test, _ in vetoes)
        if again and not late or freed:
            reviewed = list(accepted)
            if again and not late:
                # A leaf that corrects its vetoed files is asked for performance files beside them only
                # where the review also took its performance file: otherwise this round asks it for no more.
                ask(rounds + 1, again, False, measuring, revising,
                    frozenset(leaf for leaf in revising if not unmeasured(leaf)), standing)
            fall_back()  # a leaf whose performance file the review vetoed, and that got no other
            fresh = [test for test in accepted if test not in reviewed]
            # What this round wrote is tried without the removed capabilities too; no round follows a refusal now.
            outside = out_of_scope(fresh, "scope-2")
            # The second review is a fresh session: it is told why the first one refused what these files answer.
            review([test for test in fresh if all(test is not item for item, _ in outside)], again,
                   directory / "review-2", 2, [pair for pair in vetoes if pair[0]["capability"] in again])
    def tried(tests):
        """``tests`` run once more together, as committed: the accepted ones that are still valid, the
        pinned ones that stay (they pass and survive again, or fail by behavior now: still pinned, never
        promoted, see the docstring), and the rejections of the others."""
        nonlocal attempt
        attempt += 1
        together = [test for test in tests if test.get("performance") != "time"]
        tell("final_trial", files=len(together))
        passed, failed, survived = _trial(tree, plan, together,
                                          policy, directory / f"baseline-final-{attempt}.json", "final", end,
                                          oracles=oracles, **lending, **wording)
        staying = [test for test in pinned if test in tests and (test in survived or test in passed)]
        # A benchmark file ran in a process of its own and was timed by itself: it stays as it was found.
        return ([test for test in accepted if test in passed or test.get("performance") == "time"], staying,
                [item for item in failed if item["path"] not in {test["path"] for test in staying}])

    # Publish only tests found valid together in the commit that is published: when files that ran
    # beside the accepted ones were dropped, the accepted ones run again together.
    attempt, confirmed = 0, False
    while together and stale and any(test.get("performance") != "time" for test in accepted):
        if time.time() >= end:  # too late to run them together: none is published (a benchmark file ran alone)
            rejected += [_rejection("final", test, ["design_deadline"]) for test in accepted
                         if test.get("performance") != "time"]
            accepted = [test for test in accepted if test.get("performance") == "time"]
            head = _commit(tree, base, accepted) if accepted else base
            break
        valid, _, failed = tried(accepted)
        rejected += failed
        stale = bool(failed)  # what stays ran beside the files that are dropped now
        if failed:
            accepted, head = valid, _commit(tree, base, valid)
    # Now it is known which leaves end without a valid test: what a review accepted of their survivors
    # becomes their pinned tests, no longer rejections of their round. A leaf that has a valid test keeps none.
    kept = {test["capability"] for test in tested(accepted)}
    for test, rejection in [pair for leaf in targets if leaf not in kept and leaf not in broken
                            for pair in spare.get(leaf, ())]:
        pinned.append(test)
        rejected.remove(rejection)
    if pinned and scope is not None and time.time() < end:
        # A pinned file is a frozen check too: one that fails without the removed capabilities is dropped.
        chosen = [test for test in pinned if test["check"]["name"] in oracles]
        refused = scope(chosen, oracles, list(accepted)) if chosen else {}
        rejected += [_rejection("final", test, refused[test["path"]]) for test in pinned if test["path"] in refused]
        pinned = [test for test in pinned if test["path"] not in refused]
    if pinned:
        head = _commit(tree, base, accepted + pinned)
    # A pinned test ran beside the files of its round, not as committed, so it always runs once more,
    # without the accepted tests: they were found valid as they are, and a run that is only there to
    # confirm pinned files must never cost a leaf its valid test.
    while pinned and not confirmed:
        if time.time() >= end:  # too late: the pinned ones are not published, the accepted ones stay
            rejected += [_rejection("final", test, ["design_deadline"]) for test in pinned]
            pinned, head = [], _commit(tree, base, accepted)
            break
        _, staying, failed = tried(pinned)
        rejected += failed
        confirmed = not failed
        if failed:
            pinned, head = staying, _commit(tree, base, accepted + staying)
    files = [test for test in accepted if test.get("performance")]
    accepted = tested(accepted)
    if measured is not None and performance is not None:
        have = {test["capability"] for test in files}
        measured.update(
            files=[{"path": test["path"], "content": test["content"], "kind": test["performance"],
                    "capability": test["capability"], "check": test["check"],
                    # The language of a file whose benchmark generator is not the native one (timed_in): said by
                    # the design itself, whatever a trial gives back of what it was handed.
                    **({"language": test["language"]} if test.get("language") else {}),
                    # A benchmark file: what its trial said of it, as it said it. A count file: its tests.
                    **({key: value for key, value in test["trial"].items() if key not in ("path", "capability", "check")}
                       if test["performance"] == "time" else
                       # Every test of the file that passed on the original is a criterion. One that did not
                       # run there (skipped, not collected) can show nothing of a candidate: it is kept, never one.
                       {"cases": [{"function": item["name"], "measures": item["measures"],
                                   **({} if test.get("ran") is None or item["name"] in test["ran"]
                                      else {"criterion": False, "reason": "not_run_on_original"})}
                                  for item in test["functions"]]})}
                   for test in files],
            leaves={leaf: unslowable[leaf] if leaf in unslowable else "designer_declined" if leaf in declined
                    else "no_accepted_file" for leaf in sorted(wants - have)},
            declined={leaf: declined[leaf] for leaf in sorted(set(declined) - have)},
            place=timing["place"], seconds=timing["seconds"])
        if by_claim is not None:
            # Scope "declared": why a claim that was given to a session has no benchmark in an accepted file,
            # where the design knows it (the contract says the rest: performance.build_contract).
            measures = benched(files)
            # The claims that end declined: one that a file its designer kept waiting for another claim then
            # measured after all is measured, and the record says nothing else of it.
            dropped = {leaf: [claim["id"] for claim in items
                              if closed.get(claim["id"]) == "designer_declined" and claim["id"] not in measures]
                       for leaf, items in by_claim.items()}
            measured.update(
                claims={claim["id"]: closed.get(claim["id"]) or why.get(claim["id"]) or "no_accepted_file"
                        for claim in ranked if claim["id"] not in measures},
                # A capability without a file: its designer declined every claim of it, or no file was accepted.
                leaves={leaf: unslowable[leaf] if leaf in unslowable
                        else "designer_declined" if dropped.get(leaf) and len(dropped[leaf]) == len(by_claim[leaf])
                        else "no_accepted_file" for leaf in sorted(wants - have)},
                # The designers' sentences, for the capabilities of which a claim ends declined.
                declined={leaf: declined[leaf] for leaf in sorted(declined) if dropped.get(leaf)},
                # The functions the cap refused, each once: of the files that end refused for it (not one its
                # designer replaced or declined: withdraw), those the job does not hold.
                refused=len({(leaf, name) for rejection, leaf, names in capped for name in names
                             if rejection["reasons"][0] == "beyond_max_benchmarks"
                             and any(rejection is item for item in rejected)}
                            - {(test["capability"], function["name"]) for test in files
                               if test.get("performance") == "time" for function in test["functions"]}),
                **({"gpu_place": timing["gpu_place"]} if timing.get("gpu_place") else {}),
                # The trials that could not run at all (the place of the job's checks could not be used, or
                # the measurement failed), each with what was said: their files were asked for again.
                **({"unavailable": timing["unavailable"]} if timing.get("unavailable") else {}),
                # The trials whose batch of GPU files was given no GPU: the executor's cause and sentence.
                **({"gpu_not_had": timing["gpu_not_had"]} if timing.get("gpu_not_had") else {}))
    if given is not None:
        given.extend(item["test"] for items in migrate.values() for item in items if item["test"] in handed)
    if left_out is not None or not_migrated is not None:
        # What the designers left out whole, but for what an accepted file stands for after all. With a
        # reviewer each exclusion needs its verdict: this is the last thing the design does, in what is
        # left of its time, so that no trial of an accepted test waits for it.
        stood = {key for test in accepted + pinned for key in test.get("migrates", ())}
        whole = {leaf: {key: reason for key, reason in items.items() if key not in stood} for leaf, items in left.items()}
        if reviewer is not None and any(whole.values()):
            tell("exclusion_review", tests=sum(len(items) for items in whole.values()))
        verdicts = _review_exclusions(tree, nodes, whole, directory / "review-exclusions", reviewer, end,
                                      workers, listing, kind=written or ecosystems.PYTHON, manifest=manifest,
                                      runner=form["runner"] if form else None) if reviewer is not None else {}
        for leaf, items in whole.items():
            for key, reason in items.items():
                accept, said = verdicts[leaf][key] if reviewer is not None else (True, None)
                if accept and left_out is not None:
                    left_out.append({"capability": leaf, "test": key, "reason": reason})
                elif not accept and not_migrated is not None:
                    not_migrated.append({"capability": leaf, "test": key, "reason": reason,
                                         **({"state": "exclusion_not_reviewed"} if said is None
                                            else {"state": "exclusion_refused", "review": said})})
        if not_migrated is not None:
            not_migrated.extend({"capability": leaf, "test": key, "state": "unverifiable", "reason": reason}
                                for leaf, items in unverifiable.items() for key, reason in items.items() if key not in stood)
            # What the owner's setting settled before any designer read it: a state of its own.
            not_migrated.extend({"capability": leaf, "test": key, "state": CLOCK_SETTLED, "reason": reason}
                                for leaf, items in unattempted.items() for key, reason in items.items())
            # An exclusion that did not count because a file stood for the test, where no file stands for it now.
            not_migrated.extend({"capability": leaf, "test": key, "state": "exclusion_after_part", "reason": reason}
                                for leaf, items in parted.items() for key, reason in items.items()
                                if key not in stood and key not in unverifiable.get(leaf, {}))
    if parts is not None:
        # What a designer said it left out of a test that a file of the design stands for.
        standing = {key for test in accepted + pinned for key in test.get("migrates", ())}
        parts.extend({"capability": leaf, "test": key, "reason": reason}
                     for leaf, items in parted.items() for key, reason in items.items() if key in standing)
    if not accepted and not pinned and not files:
        _git(tree, "checkout", "--quiet", "--detach", base)
    if unrevised is not None:
        unrevised.extend({"round": item["round"], "capability": item["capability"], "path": item["path"],
                          **{key: item[key] for key in ("scenario", "performance") if key in item},
                          **({"cases": held[item["path"]]} if held.get(item["path"]) else {})}
                         for item in rejected if id(item) not in returned)
    # A test or scenario file of a compiled language that was accepted for a leaf in which nothing can be knocked
    # out (its code is all in headers): no knockout made it a test of the leaf. It counts for the leaf without
    # dynamic evidence, as the leaf's own checks do, and whoever reads what was accepted is told so.
    for test in accepted:
        if test.get("language") and not test.get("performance") and test["capability"] in functionless:
            test["knockout_skipped"] = True
    return [_named(test) for test in accepted] + [
        {**_named(test), "pinned": True, "check": {**test["check"], "pinned": True}} for test in pinned], \
        rejected, failures, head


def _answer(receipt):
    """What a session that leaves nothing but its answer answered (a reviewer of designed tests or of
    the tests a designer leaves out), or None without an answer that can be read.

    A run that completed, and one that ended cleanup_pending: the runner changes a completed run to
    that when a process the session started is not known to have ended, after it has read the
    answer, checked it against the schema and put it into the receipt (effort_runner.run_agent). Such
    a session leaves nothing but that answer, so a process of its that lives on changes nothing the
    job reads. (A review of eight files answered every one, one of its nineteen processes was still
    alive, and all eight were recorded as not reviewed: two leaves ended without a valid test.) A
    designer's session is another matter: its files are read from its workspace after the run, and
    such a process may still write there (UNANSWERED)."""
    if receipt["status"] in ("completed", "cleanup_pending") and isinstance(receipt.get("result"), dict):
        return receipt["result"]
    return None


def _review(tree, nodes, tests, directory, reviewer, end=math.inf, workers=None, listing=None, environment=None,
            notes=None, kind=ecosystems.PYTHON, manifest=None, left_out=None, runner=None, environments=None,
            listings=None):
    """The ``tests`` an independent reviewer does not accept, each with the reasons of its rejection.

    One reviewer reads at most REVIEW_BATCH files, ``workers`` reviewers at a time, each with the
    reviewer's whole timeout: how many tests were designed no longer decides whether their review
    can end. A review that ended without its answer (UNANSWERED: its session failed or was
    stopped at its limit, or its answer could not be read) or whose answer is incomplete or
    ambiguous (not one verdict per path) is tried once more, its files in two halves, each with
    the whole timeout again (a single file alone): a reviewer that was stopped before its first
    verdict lost every file it had been given, and their leaves ended without tests. What the second try leaves
    without a verdict was not reviewed, and neither were the files of a review that could not be
    set up or could not start before ``end`` (epoch seconds; it bounds every review too), which
    is not tried in halves. Nor is any review once less than half the reviewer's limit is left before
    ``end`` (_room): the design keeps one reviewer's limit for its review, so a review that was
    stopped at its limit has used it, and halves started then would be stopped as it was, for
    two more sessions. The other reviews stand, also one whose session answered while a process
    of it is not known to have ended (_answer).

    A leaf whose files all ended without a verdict after that (every review that had one of them
    gave nothing, both tries, or could not be set up) is reviewed once more, its files alone, at
    most REVIEW_BATCH to a reviewer, in ``leaf-<leaf>`` beside the reviews, while half the
    reviewer's limit is still left (_room). Such a review ends by half of what is left before
    ``end``: the design runs its accepted tests once more together after a review, and a
    session that used all the time would cost the leaves that have their verdicts every test.
    The verdicts of that review stand; a file it leaves without one was not reviewed, with how
    that last review ended. A leaf that keeps a verdict for one of its files is not reviewed
    again: it lost files, not its review. Nor is a leaf whose files an earlier try already had
    as the same units (its files alone, in a review or in a half): the same sessions a third
    time are no other chance. (Before, nothing followed the two tries, and a leaf whose files
    shared their reviews with other leaves' ended without a test however much time was left.)

    ``environment`` (_environment: the owner's command for one test file, its environment and
    the distributions found beside its interpreter) is put into every payload as
    ``test_environment``, and the instructions say that it is where the tests ran. A reviewer
    runs nothing; without it one that wanted to know whether an import of a test is there looked
    for an environment on the machine, and in one job on tqdm such a review left a process
    behind (its eight verdicts were not read then).

    ``listing`` (a graph-contract manifest's: {EXTERNAL_NAMES_FILE: every name of the external
    contract, one a line}, what each designer's workspace holds) is put into every reviewer's
    workspace too, the payload names the file, and the instructions say that a name on it is
    public interface (_reviewer_prompt): the frozen contract is the one definition of public for
    both roles. A designer was told to enter through exactly those names, and a reviewer that
    had neither the list nor a word about it vetoed tests of contract names that the original's
    documentation calls private.

    ``notes`` ({path: {key: value}}, design_tests' noted) is what the design knows of a file beside
    the file, put into the file's entry of the payload. ``knockout``: what the trial showed with
    the file's leaf knocked out ("failed": the file failed by behavior; "survived": it passed
    again, and is reviewed to be kept as a pinned check; "none": the leaf has nothing a knockout
    can replace). A reviewer was never told, and held a migrated file that had failed its knockout
    to more than the original test it stands for asserts. ``earlier_vetoes`` ([{"path",
    "reason"}]), in the review after a veto went back: the reasons of the first review that the
    file answers, with a paragraph of the instructions on what to do with them (_reviewer_prompt's
    ``earlier``). That review is a fresh session; told nothing of the first, it refused a file for
    what the first reviewer had asked for, or for a function the first had called sound.
    ``marked`` ([{"test", "internal_clock", "internal_helper"}]): the original tests the file
    stands for that were marked for their designer (_clock_marked), each with its marks.

    ``kind``, ``runner``: the ecosystem whose test files the design writes (designed_for) and the
    test runner of its form (form_of), which the design gives its designers' instructions too: the
    reviewer's instructions are made for the files of that ecosystem and runner (_reviewer_prompt).
    Before ``kind`` was given on, nothing told this function which files it reviews; before
    ``runner`` was, a design of Jest files told its designers what a Jest file is, and its reviewers
    read what a vitest file is (_designer_prompt says what both sides read then).

    ``manifest`` (the design's): what its reviewed contract states of a file's leaf is put into
    the file's entry (_stated): of the leaf's ``statements`` exactly the ones the file's check
    names (``knowledge_ids``, what its designer said the file covers), and its ``leaf_programs``.
    A designer was given both and a reviewer neither: in 15 of 60 recorded
    vetoes a reviewer refused a test of what a statement says as a test of how the original is
    written, and a file corrected after such a veto no longer tested the statement. The
    statements are the contract's, frozen before the design: a designer still writes nothing
    about its test, and nothing of that kind stands beside a file. A file's own statements and
    not its leaf's whole list, which for the reviews on record was two thirds more text at the
    median. Without a manifest (a review outside a design) an entry has neither.

    The files of a compiled language (a file's ``language``: design_tests' ``compiled``) are reviewed
    apart from every other file, a language by itself: one reviewer reads files of one kind, with
    the instructions of that kind (_reviewer_prompt's ``language``) and what holds of where they ran
    (``environments``: {language: what _compiled_environment says of it}, in the place of
    ``environment``; each file's entry says its ``language``). So are the files of a leaf that was
    asked with a command of its own (a file's ``apart``: the ecosystem of that command's files;
    design_tests' ``own``), with the environment of that command (``environments``, by that
    ecosystem) and, for a graph-contract manifest, the list of what the contract fixes for such
    files (``listings``, by that ecosystem, in the place of ``listing``). The instructions for the
    files of such a command are made for that ecosystem and for that command's runner, in the
    place of ``kind`` and ``runner``, which are the one command's: the words of such a file's
    check are its command's, and they name the runner (form_of). What the contract states of a
    file's leaf (``manifest``) and what the job leaves out (``left_out``) are said in every review
    alike. A review without such a file is batched, told and instructed as it always was.
    The files of two commands of their own that start different runners (vitest, Jest) are reviewed
    apart as well, each with the instructions of its runner: in one batch all were instructed for the
    runner of the first file. (A job gives every such leaf the same command: execution._own_templates.
    ``environments`` has one entry for an ecosystem: handed two such commands, the reviews of both are
    told where the files of one of them ran.)
    """
    # One kind of file to a reviewer: the files of the one command first, in their order, then each compiled
    # language's and each other command's. (Without such a file these are the batches there always were.)
    def compiled_language(test):
        """The compiled language ``test`` is of, or None: a benchmark file of ES modules names its language
        too (design_tests' timed_in) and is no file to set apart for it: it is read with its leaf's tests."""
        return test.get("language") if languages.generator(test.get("language"), "test") == "compiled" else None
    kinds = {}
    for test in tests:
        # (The files of two commands of their own that start different runners are two kinds: a review is
        # instructed for one runner's files.)
        own = test.get("apart") and test["apart"] + " " + str((form_of(test["check"]) or {}).get("runner"))
        kinds.setdefault(compiled_language(test) or own, []).append(test)
    batches = [group[start:start + REVIEW_BATCH] for _, group in sorted(kinds.items(), key=lambda item: item[0] or "")
               for start in range(0, len(group), REVIEW_BATCH)]
    notes, environments = notes or {}, environments or {}

    def review(unit, until):
        where, batch = unit
        if time.time() >= end:
            return {"status": "deadline"}
        language = compiled_language(batch[0])  # one kind of file to a review: None, or the compiled language
        # The language of the batch's benchmark files of ES modules, where it holds one (the reviewer is told
        # how such a file is read, and the file's entry says its language).
        timed = next((test["language"] for test in batch
                      if test.get("performance") and test.get("language") and compiled_language(test) is None), None)
        sort = language or batch[0].get("apart")  # or the ecosystem of the files of a leaf with a command of its own
        told = environments.get(sort) if sort else environment
        # No list for the files of a compiled language: the lists are of names a Python or an ES module imports.
        named = (listings or {}).get(sort) if sort else listing
        payload = {"tests": [{"path": test["path"], "capability": test["capability"],
                              "label": nodes[test["capability"]]["label"],
                              **({"language": language} if language else
                                 {"language": test["language"]} if test.get("performance") and test.get("language") else {}),
                              **({"scenario": True} if test.get("scenario") else {}),
                              # A performance file: its kind, and what each of its functions says it measures.
                              **({"performance": test["performance"], "measures": _reviewed_measures(test)}
                                 if test.get("performance") else {}),
                              # Of a job of scope "declared": the claims the file's functions measure.
                              **({"claims": test["claimed"]} if test.get("claimed") else {}),
                              # The original tests the file stands for, at their places in this copy.
                              **({"migrates": test["migrates"]} if test.get("migrates") else {}),
                              # How many GPUs the file's check asks for, where its designer marked it.
                              **({"gpus": test["gpus"]} if test.get("gpus") else {}),
                              # What the contract states of the file's leaf: the statements its check names, its programs.
                              **_stated(manifest, test["capability"], bool(listing),
                                        (test.get("check") or {}).get("knowledge_ids") or ()),
                              # What the design knows of the file beside it: its knockout, the vetoes it answers.
                              **notes.get(test["path"], {})} for test in batch],
                   **({"test_environment": told} if told else {}),
                   # What the job leaves out, as the designers of these files were told it (``left_out``: _left_out;
                   # design_tests' docstring says what a reviewer that did not know it made of such a file).
                   **({"left_out_capabilities": left_out} if left_out else {}),
                   **({"external_names_file": EXTERNAL_NAMES_FILE} if named else {})}
        try:
            return _run("test_reviewer", tree, _reviewer_prompt(any(test.get("scenario") for test in batch),
                                                                any(test.get("migrates") for test in batch),
                                                                graph=bool(named),
                                                                performance=any(test.get("performance") for test in batch),
                                                                declared=any(test.get("claimed") for test in batch),
                                                                earlier=any("earlier_vetoes" in notes.get(test["path"], {})
                                                                            for test in batch),
                                                                # The files of a leaf with a command of its own are of
                                                                # that command's ecosystem (``apart``) and runner, which
                                                                # the words of their check name (form_of).
                                                                kind=batch[0].get("apart") or kind,
                                                                runner=(form_of(batch[0]["check"]) or {}).get("runner")
                                                                if batch[0].get("apart") else runner,
                                                                language=language, benchmarks=timed)
                        # What the knockout through a built extension module replaces, where an entry says that
                        # knockout: the paragraph its designer read (_extension_told).
                        + _extension_told(any(notes.get(test["path"], {}).get("knockout") == "extension" for test in batch)),
                        payload, REVIEW_SCHEMA, where,
                        _bounded(reviewer, None if until == math.inf else until), *([named] if named else []))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return {"status": "failed", "set_up": False}  # its workspace or its record could not be written

    def reviewed(units, until=end):
        """The reviews of ``units`` ([(directory, files)]), ``workers`` at a time, each ending by
        ``until``: for each, {path: its verdict} where the review gave one verdict a file, else None,
        and how the review ended."""
        with ThreadPoolExecutor(max_workers=workers or WORKERS) as pool:
            receipts = list(pool.map(lambda unit: review(unit, until), units))
        found = []
        for (_, batch), receipt in zip(units, receipts):
            answer = _answer(receipt)
            items = answer["verdicts"] if answer else []
            whole = sorted(item["path"] for item in items) == sorted(test["path"] for test in batch)
            found.append(({item["path"]: item for item in items} if whole else None,
                          "incomplete" if answer is not None else receipt["status"], receipt))
        return found

    first = [(directory if len(batches) == 1 else directory / str(number), batch)
             for number, batch in enumerate(batches, 1)]
    outcomes = reviewed(first)
    # Once more, in halves, for a review that gave its files nothing though it could be set up and had time.
    room = _room(reviewer, end)
    again = [(where / ("again-" + str(index)), half)
             for (where, batch), (verdicts, status, receipt) in zip(first, outcomes)
             if room and verdicts is None and (status in UNANSWERED or status == "incomplete") and receipt.get("set_up", True)
             for index, half in enumerate([batch[:(len(batch) + 1) // 2], batch[(len(batch) + 1) // 2:]], 1) if half]
    second = {test["path"]: (verdicts, status)
              for (_, half), (verdicts, status, _) in zip(again, reviewed(again) if again else []) for test in half}
    # path -> the verdicts of the review that had the file (None when it gave none), and how that review ended.
    found = {test["path"]: (verdicts, status) if verdicts is not None else second.get(test["path"], (None, status))
             for (_, batch), (verdicts, status, _) in zip(first, outcomes) for test in batch}
    # Once more for a leaf that has no verdict for any of its files: its files alone, in the time that is left.
    # Not a leaf whose files an earlier try had as these very units, and half of that time stays for the run
    # that follows a review.
    files = {}
    for test in tests:
        files.setdefault(test["capability"], []).append(test)
    had = {frozenset(test["path"] for test in batch) for _, batch in [*first, *again]}
    alone = [(directory / ("leaf-" + _slug(leaf) + ("-" + str(number) if len(mine) > REVIEW_BATCH else "")), chunk)
             for leaf, mine in files.items() if all(found[test["path"]][0] is None for test in mine)
             for chunks in [[mine[start:start + REVIEW_BATCH] for start in range(0, len(mine), REVIEW_BATCH)]]
             if not all(frozenset(test["path"] for test in chunk) in had for chunk in chunks)
             for number, chunk in enumerate(chunks, 1)]
    if alone and _room(reviewer, end):
        until = end if end == math.inf else time.time() + (end - time.time()) / 2
        for (_, chunk), (verdicts, status, _) in zip(alone, reviewed(alone, until)):
            found.update((test["path"], (verdicts, status)) for test in chunk)
    vetoes = []
    for test in tests:
        verdicts, why = found[test["path"]]
        if verdicts is None:
            vetoes.append((test, ["not_reviewed", "review_" + why]))
        elif not verdicts[test["path"]]["accept"]:
            vetoes.append((test, ["reviewer_veto", verdicts[test["path"]]["reason"]]))
    return vetoes


def _stated(manifest, leaf, graph, ids=None):
    """What the reviewed contract of ``manifest`` states of ``leaf``, for a reviewer's payload, under
    the keys a reviewer is told of; {} without a manifest. ``statements``: the leaf's interface
    entries and behaviors as its designer is given them (the designer's ``knowledge``: id, kind,
    statement, at most 200), or of all the leaf has exactly the ones ``ids`` names (a designed
    file's ``knowledge_ids``; none for a file that names none). ``leaf_programs``, for a
    graph-contract manifest (``graph``): the programs the contract lists for the leaf, as the
    designer's payload has them. A key without anything to say is left out."""
    if manifest is None:
        return {}
    known = [{key: item[key] for key in ("id", "kind", "statement")} for item in _contracts(manifest, leaf)]
    named = None if ids is None else set(ids)
    statements = known[:200] if named is None else [item for item in known if item["id"] in named]
    programs = graph_contract.program_paths(manifest, {leaf}) if graph else []
    return {**({"statements": statements} if statements else {}), **({"leaf_programs": programs} if programs else {})}


def _room(reviewer, end):
    """Whether another try of a review can still end before ``end`` (epoch seconds): at least half
    the reviewer's limit is left, for halves of what the first try was given, or a leaf's files."""
    return end == math.inf or end - time.time() >= reviewer["run_timeout"] / 2


def _environment(template, tree=None):
    """What a reviewer is told of where the tests of a design ran: the owner's command for one test
    file and its environment, as a designer is given them, and ``packages``, the distributions
    found beside the command's interpreter, where any can be read (_installed): at most
    MAX_PACKAGES of them, with ``packages_more`` for how many the list leaves out. The list is
    what one place holds, not all that the interpreter can import (a path of the environment, a
    system directory, a package without its own record), and the reviewer is told so."""
    packages = _installed(template["argv"][0], template.get("env"), tree)
    return {"argv": template["argv"], "env": template.get("env", {}),
            **({"packages": packages[:MAX_PACKAGES]} if packages else {}),
            **({"packages_more": len(packages) - MAX_PACKAGES} if len(packages) > MAX_PACKAGES else {})}


def _installed(program, env=None, tree=None):
    """The distributions installed where the Python interpreter ``program`` (the first word of a
    check's command) lives, each as ``name==version``, sorted: read from the names of the
    ``*.dist-info`` and ``*.egg-info`` entries of its site-packages. Nothing is run for it.

    [] when the program is no interpreter by its name, is not found as a file, or its place has
    no such directory. A bare name is looked up on the PATH of ``env`` (the check's environment),
    else on this process's; a relative path is taken from ``tree``. In a virtual environment the
    place of the program decides, not what the link there points to: its interpreter is a link
    to the one it was made from, and the packages are the environment's. Anywhere else a link
    is followed to the interpreter it stands for."""
    from .runtime_guard import PYTHON_NAME
    try:
        if not PYTHON_NAME.fullmatch(re.sub(r"(?i)\.exe$", "", Path(program).name)):
            return []
        if Path(program).name == program:
            program = shutil.which(program, path=(env or {}).get("PATH") or os.environ.get("PATH"))
            if program is None:
                return []
        place = Path(program) if os.path.isabs(program) else Path(tree or ".") / program
        if not place.is_file():
            return []
        prefix = place.absolute().parent.parent
        if not (prefix / "pyvenv.cfg").is_file():
            prefix = place.resolve().parent.parent
        found = set()
        for directory in (*sorted(prefix.glob("lib/python*/site-packages")), prefix / "Lib" / "site-packages",
                          *sorted(prefix.glob("lib/python*/dist-packages"))):
            for item in directory.iterdir() if directory.is_dir() else ():
                stem, kind = os.path.splitext(item.name)
                if kind == ".dist-info":  # name-version
                    name, _, version = stem.rpartition("-")
                elif kind == ".egg-info":  # name-version, or name-version-pyX.Y
                    name, _, rest = stem.partition("-")
                    version = rest.partition("-")[0]
                else:
                    continue
                if name and version:
                    found.add((name + "==" + version)[:MAX_PACKAGE])
        return sorted(found, key=lambda item: (item.lower(), item))
    except (OSError, ValueError):
        return []


def _review_exclusions(tree, nodes, left, directory, reviewer, end=math.inf, workers=None, listing=None,
                       kind=ecosystems.PYTHON, manifest=None, runner=None):
    """Whether an independent reviewer accepts each original test that a designer left out whole
    (``left``: leaf -> {test: the designer's reason}): {leaf: {test: (accepted, the reviewer's reason)}}.

    A file that stands for an original test is compared with it by the file's reviewer. A test left
    out whole was read by its designer alone, and "nothing of it is public behavior" is the one
    statement that takes a test out of the job's evidence for good: in one job on requests, tests
    of HTTP behavior that needed a server were left out with that as the reason. So a reviewer
    reads each such test at its place and accepts the exclusion only when every assertion of it is
    about internal state. One reviewer reads at most MAX_MIGRATIONS tests of one leaf, ``workers``
    reviewers at a time. A review that ended without its answer (UNANSWERED: its session failed or
    was stopped at its limit, or its answer could not be read) is tried once more, its tests in
    two halves, each with the reviewer's whole timeout again, as a review of designed files is
    (_review): the tests of a session that was stopped stayed unverified with nothing tried again.
    What the second try leaves without a verdict, and the tests of a review that could not be set
    up or could not start before ``end`` (epoch seconds; it bounds every review too), which is not
    tried again (and none is with less than half the reviewer's limit left before ``end``: _room),
    are not accepted, with None for the reason; so is a test for which a review gave
    no verdict, or more than one (the ids are long and up to forty: a slip in one costs that one).

    ``listing`` (a graph-contract manifest's: {EXTERNAL_NAMES_FILE: every name of the external
    contract}) is put into the reviewer's workspace, and the reviewer is told that what those
    names show is the behavior a user can observe: the contract is the one definition of public
    for the designer, the reviewer of its files (_review) and this one. Without it "public" was
    this reviewer's own reading of the original's source and documentation.

    ``kind``, ``runner``: as _review is given them, for the instructions (_exclusion_reviewer_prompt).

    ``manifest`` (the design's): what its reviewed contract states of the leaf is put into the
    payload as its designer was given it (_stated: its ``statements`` and ``leaf_programs``).
    Of a leaf whose contract is stated in words or as a program no name says what a user can
    observe, and this reviewer had nothing else to read it from.
    """
    units = [(leaf, chunk, len(items) > MAX_MIGRATIONS) for leaf, items in left.items()
             for chunk in [list(items.items())[start:start + MAX_MIGRATIONS] for start in range(0, len(items), MAX_MIGRATIONS)]]

    def review(unit):
        where, leaf, chunk = unit
        if time.time() >= end:
            return {"status": "deadline"}
        payload = {"capability": leaf, "label": nodes[leaf]["label"],
                   "excluded": [{"test": key, "reason": reason} for key, reason in chunk],
                   **_stated(manifest, leaf, bool(listing)),
                   **({"external_names_file": EXTERNAL_NAMES_FILE} if listing else {})}
        try:
            return _run("test_reviewer", tree, _exclusion_reviewer_prompt(bool(listing), kind=kind, runner=runner), payload,
                        EXCLUSION_REVIEW_SCHEMA, where, _bounded(reviewer, None if end == math.inf else end),
                        *([listing] if listing else []))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return {"status": "failed", "set_up": False}  # its workspace or its record could not be written

    def reviewed(units):
        with ThreadPoolExecutor(max_workers=workers or WORKERS) as pool:
            return list(pool.map(review, units))

    first = [(directory / (_slug(leaf) + "-" + str(number) if several else _slug(leaf)), leaf, chunk)
             for number, (leaf, chunk, several) in enumerate(units, 1)]
    receipts = reviewed(first)
    # Once more, in halves, for a review that ended without its answer though it could be set up and had time.
    room = _room(reviewer, end)
    again = [(where.with_name(where.name + "-again-" + str(index)), leaf, half)
             for (where, leaf, chunk), receipt in zip(first, receipts)
             if room and receipt["status"] in UNANSWERED and receipt.get("set_up", True)
             for index, half in enumerate([chunk[:(len(chunk) + 1) // 2], chunk[(len(chunk) + 1) // 2:]], 1) if half]
    found = {}
    for (_, leaf, chunk), receipt in [*zip(first, receipts), *zip(again, reviewed(again) if again else [])]:
        items = (_answer(receipt) or {}).get("verdicts", [])
        # Read by test: one of the review's tests that has exactly one verdict takes it. (Before, an
        # answer that missed one test, named one twice or misspelt one lost every verdict of its session.)
        named = [item["test"] for item in items]
        verdicts = {item["test"]: item for item in items if named.count(item["test"]) == 1}
        for key, _ in chunk:
            if key in verdicts:  # also the verdict of a second try, over what the first one left
                found.setdefault(leaf, {})[key] = (verdicts[key]["accept"], _reason(verdicts[key]["reason"]))
            else:
                found.setdefault(leaf, {}).setdefault(key, (False, None))
    return found


def freeze_estimate(root, plan, policy, sized, performance=None):
    """What the freeze steps of a job are expected to cost, for its owner before the job is submitted.

    ``sized`` (leaf_test_validity.sized_budget: the retained checks, the selected leaves and the
    seconds each run of knockouts may take) with what the steps ask of the
    model, counted for the plan's scope: ``model_calls``, the fewest and the most calls of
    leaf test design, the one freeze step that asks a model (a
    designer for each selected leaf that the baseline leaves without a valid test, in at most two
    rounds and one more after a review that vetoed a file of it, each followed by one finishing
    session when it ended without its answer, and a reviewer for every
    REVIEW_BATCH of the at most MAX_TESTS files accepted for a leaf, once more for that last
    round, each followed by two more where it ended without its answer (_review tries it again in
    halves), and in each of the two reviews one more for the files of a leaf that no review gave
    a verdict: none when every leaf has a valid test; for a leaf that is given more original
    tests to migrate than one session takes, MAX_MIGRATIONS, the same again for each further
    session of a round, counted in ``migration_sessions`` when there is one; such a leaf is
    asked in every round while a test of it is open, so its sessions may have files accepted in
    both rounds, and a reviewer more reads those; and one reviewer more for every
    MAX_MIGRATIONS original tests of a leaf, for the ones its designer leaves out whole, followed
    by two more where it ended without its answer, _review_exclusions). ``performance``: the
    settings of a job with performance acceptance on.
    Its designers also write performance files, for every selected leaf that can have a
    criterion (performance_targets), so each of those leaves has a session at least, also one
    that has its valid tests, and a reviewer reads up to performance.MAX_FILES files more for a
    session; ``performance_leaves`` says how many leaves they are. Under scope "declared" (the
    settings' ``scope``) the sessions for performance files are those of the capabilities the
    project's claims name and that can carry a benchmark (claim_targets; whether a GPU can be had
    is known only when the job runs, so a claim of device "gpu" counts): ``performance_leaves``
    counts those, ``performance_claims`` the claims they are given, and a project that declares
    nothing adds no session and no file. An estimate: nothing is
    executed, and nothing of ``root`` (the reviewed original) is read."""
    leaves = sized["leaves"] if policy["design"] else 0
    # With scenarios "all" every selected leaf gets a designer, also one that has its valid tests.
    least = leaves if policy.get("scenarios") == "all" else 0
    # The original tests to migrate: a session takes MAX_MIGRATIONS of a leaf's, so a leaf with more has
    # further sessions in every round, and what a session leaves out whole is reviewed once.
    queues = [math.ceil(len(tests) / MAX_MIGRATIONS) for tests in migration_targets(plan)[0].values()] \
        if leaves and plan["manifest"].get("original_checks") else []
    further = sum(queues) - len(queues)
    sessions = leaves + further
    # Performance files: a session for each leaf that can have a criterion, and more files to review.
    timed = performance is not None and bool(leaves)
    declared = timed and performance.get("scope") == "declared"
    given = claim_targets(plan, policy, performance.get("claims") or [])[1] if declared else {}
    measured = (len(given) if declared else len(performance_targets(plan, policy)[0])) if timed else 0
    files = MAX_TESTS + (kernel.MAX_FILES if timed and (measured or not declared) else 0)
    return {**sized, "budget_seconds": float(policy["budget_seconds"]),
            **({"migration_sessions": further} if further else {}),
            **({"performance_leaves": measured} if timed else {}),
            **({"performance_claims": sum(len(claims) for claims in given.values())} if declared else {}),
            "model_calls": {"leaf_test_design": [max(least, measured),
                                                 6 * sessions + 6 * math.ceil(files * sessions / REVIEW_BATCH)
                                                 + 2 * leaves * math.ceil(files / REVIEW_BATCH)
                                                 + 3 * math.ceil(files * sum(queues) / REVIEW_BATCH) + 3 * sum(queues)]}}


def freeze_note(estimate):
    """``estimate`` (freeze_estimate) as the one line a review page shows before a job is submitted; None without one."""
    if not isinstance(estimate, dict) or "model_calls" not in estimate:
        return None
    design = estimate["model_calls"]["leaf_test_design"]
    hours, minutes = divmod(round(estimate["budget_seconds"] / 60), 60)
    time_text = (str(hours) + " h " if hours else "") + (str(minutes) + " min" if minutes or not hours else "")
    def count(number, one, many):
        return str(number) + " " + (one if number == 1 else many)

    parts = []
    if design[1]:
        further = estimate.get("migration_sessions", 0)
        parts.append("leaf test design takes at most " + str(design[1]) + " model calls for the selected leaves that lack "
                     "a valid test" + (", " + count(further, "designer session", "designer sessions") + " more in every "
                                       "round among them for the leaves with more than " + str(MAX_MIGRATIONS)
                                       + " original tests to migrate" if further else "")
                     # Scope "declared": the benchmark files of the project's own claims; none where it declares nothing.
                     + (", and benchmark files for " + count(estimate["performance_claims"], "performance claim",
                                                             "performance claims")
                        + " of the project are written in the sessions of "
                        + count(estimate["performance_leaves"], "selected leaf", "selected leaves")
                        + " (a leaf that has its valid tests gets a session for them alone)"
                        if estimate.get("performance_claims") else "" if "performance_claims" in estimate else
                        ", and performance files for " + count(estimate["performance_leaves"], "selected leaf",
                                                               "selected leaves")
                        + " are written in these sessions (a leaf that has its valid tests gets a session for them alone)"
                        if "performance_leaves" in estimate else ""))
    return ("Freeze estimate for the default scope (" + count(estimate["checks"], "retained check", "retained checks") + ", "
            + count(estimate["leaves"], "selected leaf", "selected leaves") + "): " + ("; ".join(parts) + "; " if parts else "")
            + "each run of knockouts may take up to " + time_text.strip()
            + ("; leaf test design ends within half of the time the job has left when it starts" if design[1] else "")
            + ". The scope you submit decides the final numbers.")


def _content_tests(content, path=None):
    """The tests pytest would collect from a test file's text, each without the file: ``function`` for
    one of the module, ``Class::function`` for one of a Test class. None for text that does not parse.
    For a file of an ES-module project (by ``path``): the cases its report names
    (design_static_es.test_names). For a designed test file of a compiled language (by its name:
    languages.designed): the cases its toolkit reads in its text, as its report names them
    (_compiled_cases)"""
    if path is not None and design_static_es.is_es(path):
        return design_static_es.test_names(content, path)
    language, kind = languages.designed(path) if path is not None else (None, None)
    if kind == "test" and languages.generator(language, kind) == "compiled":
        return _compiled_cases(language, kind, content)
    found = _count_functions(content)
    return None if found is None else [name for name, _ in found]


def _named(test):
    """``test`` (an accepted or pinned file of a design) with ``names``: what its owner knows it by. A
    scenario file's cases as its trial recorded them (``cases``), a test file's test functions as
    its text holds them (_content_tests); at most MAX_NAMES, each cut at MAX_LISTED_NAME."""
    names = test.get("cases") or [] if test.get("scenario") else _content_tests(test["content"], test["path"]) or []
    # Without what a trial marked for the rounds alone (ERRORS_ONLY): no record of a design holds it.
    return {**{key: value for key, value in test.items() if key != ERRORS_ONLY},
            "names": [name[:MAX_LISTED_NAME] for name in names[:MAX_NAMES]]}


def _setup(path, base_ref, state_root, prefix):
    root = Path(path).expanduser().resolve(strict=True)
    if not isinstance(base_ref, str) or not base_ref or base_ref.startswith("-") or "\x00" in base_ref:
        raise ValueError("base_ref must identify a commit")
    commit = _git(root, "rev-parse", "--verify", "--end-of-options", base_ref + "^{commit}")
    state = Path(state_root).expanduser().resolve()
    common = Path(_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    if state.is_relative_to(root) or state.is_relative_to(common.parent):
        raise ValueError("Test design state must be outside the repository")
    identity = uuid.uuid4().hex
    directory = state / (prefix + "-" + identity)
    directory.mkdir(mode=0o700, parents=True)
    return root, commit, directory, identity


def _git(root, *argv):
    result = run_git(Path(root), "-c", "commit.gpgsign=false", "-c", "user.name=nanolize",
                     "-c", "user.email=nanolize@localhost", *argv, timeout=120)
    if result.returncode:
        raise RuntimeError("Git " + argv[0] + " failed: " + result.stderr.decode("utf-8", "replace")[:500])
    return result.stdout.decode("utf-8").strip()


def _private_repository(root, commit, tree):
    """An independent repository at ``commit``; runs and commits never touch the caller's.

    The repository lies beside the tree (``<tree>.git``) and the tree is a worktree of it. What
    runs in the tree (the original's tests, designed tests) can write the tree, and Git reads a
    repository's settings before it does anything, so nanolize runs Git there only on the
    repository it finds from outside the tree (repository.run_git): never on one the tree holds."""
    result = run_git(root, "rev-parse", "--show-prefix", timeout=120)
    if result.returncode:
        raise RuntimeError("Git rev-parse failed: " + result.stderr.decode("utf-8", "replace")[:500])
    prefix = os.fsdecode(result.stdout).removesuffix("\n")
    if prefix and tree.name not in DESIGN_TREES:  # by that name a directory of the tree finds the tree (repository.run_git)
        raise RuntimeError("A tree named " + tree.name + " cannot hold a project that is a directory of its repository")
    # From the caller's Git directory where a repository outside the caller's tree names it (a job's worktree).
    source = git_source(checkout_root(root, prefix))
    if source is None:
        raise RuntimeError("Git fetch failed: " + str(root) + " has no .git entry")
    store = repository_beside(tree)
    store.mkdir(mode=0o700)
    # References as files, whatever the account's settings say: the branch this repository is made with is
    # read from its HEAD file (repository.made_by_nanolize).
    _git(store, "-c", "init.defaultRefFormat=files", "init", "--quiet", "--bare", "--template=",
         "--initial-branch=" + OWN_BRANCH)
    # The repository is named outright: Git is not left to find one that has no ``.git`` (repository.run_git).
    _git(store.parent, "--git-dir=" + store.name, "fetch", "--quiet", "--no-tags", str(source), commit)
    _git(store.parent, "--git-dir=" + store.name, "worktree", "add", "--quiet", "--detach", str(tree), commit)
    os.chmod(tree, 0o700)
    return tree / prefix


def _commit(tree, parent, tests):
    """Check out ``parent`` and commit ``tests`` on top of it; returns the new commit."""
    _git(tree, "checkout", "--quiet", "--detach", parent)
    return commit_tests(tree, tests) if tests else parent


def commit_tests(tree, tests):
    """Write ``tests`` as new files, never through a symbolic link, and commit them on ``tree``'s HEAD."""
    for test in tests:
        if _traverses_symlink(tree, test["path"]):
            raise ValueError("Test path traverses a symbolic link: " + test["path"])
        target = Path(tree) / test["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(test["content"])
    _git(tree, "add", "--force", "--", *(test["path"] for test in tests))
    _git(tree, "commit", "--quiet", "--no-verify", "-m", "Add designed leaf tests")
    return _git(tree, "rev-parse", "HEAD")


def _assess(tree, manifest, policy, output, deadline=math.inf):
    """The validity of ``manifest``'s checks in ``tree``, their knockouts ending by ``deadline`` (epoch seconds)."""
    return _captured(tree, manifest, policy, output, deadline)["validity"]


def _captured(tree, manifest, policy, output, deadline=math.inf, selection=None, vary=False, prepared=None):
    """The baseline of ``manifest``'s checks in ``tree`` with their validity (capture_capability_baseline's
    record, which names the sealed original baseline), their knockouts ending by ``deadline``.
    ``vary``: each repeated run of a check takes another hash seed than its first (a trial's).
    ``prepared``: what the exports of the knockouts are lent from ``tree`` (a trial's: _trial).

    ``selection`` is a plan's (its retain_percent, locked and excluded): the leaves knocked out
    are then that plan's selected leaves, and a file is a leaf's own as that plan's baseline
    finds it (a file an excluded capability shares is owned by the leaf alone). Without one,
    every capability is kept."""
    plan = plan_capabilities(tree, manifest, **(selection or {"excluded": []}))
    return scoped.capture_capability_baseline(tree, plan, output=output, allow_execution=True,
                                              check_validation=policy, _require_readiness=False,
                                              _deadline=time.monotonic() + deadline - time.time(), _vary=vary,
                                              _prepared=prepared)


def _selection(plan):
    """What a plan selects, as plan_capabilities takes it: so a trial judges the leaves of the
    plan a job's baseline judges, under the same selection."""
    return {key: plan[key] for key in ("retain_percent", "locked", "excluded")}


def _trial(tree, plan, tests, policy, output, label, deadline, oracles=None, prepared=None, kind=ecosystems.PYTHON,
           runner=None):
    """Run ``tests``, committed at the tree's HEAD, together on the original with ``policy``,
    knocking out only each test's own leaf by ``deadline`` (epoch seconds).

    ``plan`` is the plan the tests are designed for (design_tests'): its manifest, and its
    selection, so each leaf is knocked out as the job's baseline knocks it out later. A trial of
    every capability judged other leaves: a capability whose children the selection excludes,
    a selected leaf with files of its own, was no leaf there and had no knockout, and a file an
    excluded capability shares was no leaf's own there, so a test of it counted as valid without
    any knockout and the job's baseline then found it weak.

    ``prepared``: what the baseline of the job recorded of the entries its original's preparation
    left beside the source (baseline_guard._prepared). The tree was lent them (execution's design),
    and the exports this trial knocks leaves out in are lent them from the tree, so a designed
    test that imports a generated module reproduces there as the original's checks do.

    ``kind``: the ecosystem of the tests' files (design_tests' ``written``): what a rejection says after
    its code is worded for a file of that ecosystem (_knockout_notes, _unstable_note, _left_note). For
    vitest files, a leaf whose files all lost their cases is no leaf that breaks importing where the
    text of one of them calls the project while it is loaded: each such file is refused as one that
    lost its cases (import_only_knockout_failure), with the calls its own text shows. ``runner``: the
    test runner of the design's form (form_of: vitest or jest; None for pytest files), where a note
    names what is the runner's own (_unstable_note). Every other note after a trial or a knockout is
    true of a Jest file as it is of a vitest file: both runners call a knocked-out function the same
    way, and Jest's report names a case as vitest's does (case_reports.read_file). A file of a
    compiled language (its ``language``: design_tests' ``compiled``) is told in the words of its
    language whatever ``kind`` is (_knockout_notes, _unstable_note, _left_note; COMPILED_STRAY_CASES),
    with the cases that did not pass on the original (_failed_cases_note), and one that gave no
    program there is told that alone (_unbuilt). The files of a leaf with a command of its own
    (``apart``: the ecosystem of that command's files) are told in the words of that command's ecosystem
    and runner, as _review instructs their reviewer, whatever ``kind`` and ``runner`` are: each note is
    worded, and the file's text read (_killed_by_errors, _some_error_note), by the file's own ecosystem,
    and its runner is the one that the words of its check name (form_of). Worded by ``kind``, a vitest
    file of such a leaf in a design whose one command runs pytest files was told Python's sentence of
    what a module runs while it is loaded, around the calls the reader of ES modules had found in it,
    and of hash seeds and pytest's tmp_path; it was never told the calls that cost it its cases, and
    never marked as a file whose killed cases all expect an error.

    Only these tests run, without knowledge links. Returns the tests that are light,
    valid evidence for their leaf, rejections (round ``label``) for the others, and which of
    those others only survived: light, nothing wrong with them but that they passed again with
    their leaf knocked out (what design_tests may keep as pinned). A
    rejection for a file that did not pass on the original says what its run reported, where the
    harness kept anything of it (_failure: the rejection's ``failure``, and a sentence after the
    code); one for a knockout that only broke importing says so in a sentence after its code
    (KNOCKOUT_NOTES); one for a test that passed the knockout names what may be why: the
    calls of the project the file makes while it is loaded (a test's ``loaded``, see
    _calls_while_loaded), or the functions a plain knockout kept, and for a leaf with functions
    in a file it shares the functions the knockout replaced there, and for a leaf whose own files
    a preparation builds from that the file passed without what was built too, and for a leaf
    with files the job keeps as the original's that no knockout touches those, and after a
    knockout of ES modules what it left as it is (_knockout_notes);
    one for a
    file no knockout gave a verdict on (NOT_RUN: too slow, not reproduced in a clean export, a
    run that never ended) says that nothing is known of its strength, and why (NOT_RUN_NOTE).
    They go back to the designer, who cannot tell any of these from a weak test.

    A test that is valid because it failed without what a preparation built from its leaf's own
    files, and by no knockout of the leaf's functions (leaf_test_validity.WITHHELD), is marked:
    its ``knockout`` is WITHHELD, said anew by every trial of the file, and no other test has that
    key. It is weaker evidence, so the reviewer of the file and the record of the design say
    which kind it was. (A file the design keeps as pinned is tried once more at the end, and
    carries the mark where that run killed it so: it stays pinned, and no count of the tests
    that are valid this way includes it.)

    The repeated runs of a trial take other hash seeds than the first (verification.REPEAT_SEEDS),
    where neither the check nor the environment it inherits fixes one: a file whose result
    follows the order in which a set of strings is iterated is then usually refused here, where
    its designer can still change it (VARIED_NOTE), and not accepted to hold every candidate to
    an order the project does not define. Only a trial does this: the job's baseline and its
    comparisons run every check under the one default seed.

    A test that leaves the project other than it found it (a file it writes in its working
    directory, a file of the project it changes: _leaving) is refused too (LEAVES_FILES), and is
    never a survivor: the job runs an accepted test in the original's worktree, whose sealed
    tree such a file changes under the original's baseline. The tree is as it was before the
    trial once it returns.

    Where the job's checks run with more than one worker, the files run beside each other, each
    in a private copy of the tree, and one that passed, repeated the same and left its copy as
    it was is settled there (verification._tried_in_copies; its result says ``ran_in`` copy).
    The others run again in the tree, in order, and that run is what is judged here: a file is
    never refused for what only a copy showed. What a copy settles is a pass the tree was not
    asked about, so one worker and several need not agree on every file. A file that passes in
    its copy and would not in the tree (it needs, or cannot bear, what an earlier file left in a
    place the comparison of a tree skips) is accepted with several workers and refused with one;
    and where what was left in the tree came only once, one worker refuses every file of the
    trial (_leaving) and several name the one. The job's baseline after the design runs every
    accepted file again.
    """
    # Only these tests: nothing of the manifest that speaks of its other checks goes into the trial. That is
    # its knowledge, and its record of the original checks that left acceptance, where a recovered test
    # names the check that stands for it (a manifest that names a check it does not hold is refused).
    trial = _with_tests({key: value for key, value in plan["manifest"].items()
                         if key not in {"checks", "knowledge", "original_checks"}},
                        [{**test, "check": {key: value for key, value in test["check"].items()
                                            if key != "knowledge_ids"}} for test in tests], tree)
    before = _resources(tree)
    record = _captured(tree, trial, {**policy, "knockout_scope": "declared"}, output, deadline, _selection(plan),
                       vary=True, **({"prepared": prepared} if prepared else {}))
    recorded = _recorded(record)
    # The files a private copy settled did not run in the tree: each left its copy as it was, alone.
    elsewhere = {test["path"] for test in tests
                 if (recorded.get(test["check"]["name"]) or {}).get("ran_in") == "copy"}
    leaving = _leaving(tree, before, trial, tests, deadline, elsewhere)
    validity = record["validity"]
    if oracles is not None and isinstance(record.get("original_baseline_path"), str):
        # ``oracles`` (a dict the caller gives): each check's sealed original baseline of this trial.
        oracles.update({test["check"]["name"]: record["original_baseline_path"] for test in tests})
    # What the original showed, for the scenarios among the tests (their cases) and the count files, and for
    # a file that did not repeat (under which seeds).
    shown = recorded if any(
        test.get("scenario") or test.get("performance")
        or validity["checks"][test["check"]["name"]].get("stability") == "unstable" for test in tests) else {}
    gates, survived, reported = [], [], {}
    # leaf -> its files the job keeps as the original's, for the note of a file that passed the knockout
    # (a plan without a selection keeps none).
    carried = kept_sources(plan) if plan.get("selection") and plan.get("capabilities") else {}
    # The leaves of vitest or Jest files of which a file of this trial calls the project where a knocked-out
    # function throws before a test ran (``late``: _es_calls_while_loaded, COSTS_CASES): see below.
    calling = {test["capability"] for test in tests
               if test.get("late") and (test.get("apart") or kind) != ecosystems.PYTHON}
    for test in tests:
        item = validity["checks"][test["check"]["name"]]
        pair = validity["matrix"][test["check"]["name"]].get(test["capability"], {})
        # The ecosystem and the test runner of this file: its own command's for a file of a leaf with a command
        # of its own (``apart``; the words of its check name the runner, as _review reads them), else the design's.
        sort = test.get("apart") or kind
        ran_by = (form_of(test["check"]) or {}).get("runner") if test.get("apart") else runner
        problems = test_problems(item, pair)
        if test["capability"] in calling:
            # A knocked-out function of an ES module throws where a test file calls it in such a place, so a
            # round whose files of a leaf all lost their cases loses every case of the leaf, which reads as a
            # leaf that breaks importing (BREAKS_IMPORT: a pytest file cannot end so, its own top level runs the
            # leaf as written). Said as what it is, a file that lost its cases, with the calls of the file that
            # shows them: the leaf is asked again.
            problems = ["import_only_knockout_failure" if code == BREAKS_IMPORT else code for code in problems]
        # Which knockout validated it, where it was the weaker one: said anew by every trial of the file.
        test.pop("knockout", None)
        if not problems and pair.get("kill_kind") == WITHHELD:
            test["knockout"] = WITHHELD
        # And where the functions of a built extension module raised under it: said anew by every trial as well.
        test.pop(extension_knockout.PAIR, None)
        if not problems and pair.get("kill_kind") == "behavior" and pair.get(extension_knockout.PAIR):
            test[extension_knockout.PAIR] = pair[extension_knockout.PAIR]
        # Whether every case its leaf's knockout made fail expects an error: said anew by every trial too.
        test.pop(ERRORS_ONLY, None)
        if not problems and _killed_by_errors(test, pair, sort):
            test[ERRORS_ONLY] = True
        result = shown.get(test["check"]["name"])
        failure = _failure(recorded.get(test["check"]["name"])) if "not_passing_on_original" in problems else None
        if failure:
            reported[test["path"]] = failure
        if test.get("scenario"):
            _record_scenario(test, result)
        if test.get("performance") == "count":
            _record_count(test, result)
        language = test.get("language")  # a file of a compiled language (design_tests' ``compiled``), else None
        if language and core.build_outcome(recorded.get(test["check"]["name"]) or {}) is not None:
            # The file did not build against the original (or the toolchain was not there for it): nothing of
            # it ran, so that is the one thing its designer is told, with the compiler's places in the file.
            gates.append(_unbuilt(test, recorded[test["check"]["name"]]))
            continue
        stray = TOLD.COMPILED_STRAY_CASES if language else TOLD.STRAY_CASES
        gates.append([part for code in problems
                      for part in (code, *_knockout_notes(code, pair, test.get("loaded", ()),
                                                          carried.get(test["capability"], ()), sort, test.get("late", ()),
                                                          language=language),
                                   # (No file of a compiled language is a vitest or Jest file, whatever ``kind`` is.)
                                   *(_some_error_note(test) if sort != ecosystems.PYTHON and not language
                                     and code == "no_behavioral_knockout_failure" else ()),
                                   *_unstable_note(code, test, result, sort, ran_by, item.get("stability") == "unstable"),
                                   *((TOLD.NO_GPU_NOTE,) if code == NO_GPU else ()),
                                   *(_failure_note(failure) if failure and code == "not_passing_on_original" else ()),
                                   # A file of a compiled language: which of its cases did not pass.
                                   *(_failed_cases_note(recorded.get(test["check"]["name"]))
                                     if language and code == "not_passing_on_original" else ()))]
                     # A file that never ran (its batch got no GPU) took no time: that says nothing of its weight.
                     + ([] if item.get("light") or item.get("not_run") else ["not_light"])
                     + ([stray[0], stray[1] % test["strays"]] if test.get("strays") else [])
                     + (_left_note(leaving[test["path"]], sort, language=language) if test["path"] in leaving else []))
        if (problems == ["no_behavioral_knockout_failure"] and pair.get("outcome") == "survived" and item.get("light")
                and test["path"] not in leaving and not test.get("strays")):
            survived.append(test)
    return ([test for test, reasons in zip(tests, gates) if not reasons],
            [{**_rejection(label, test, reasons),
              **({"failure": reported[test["path"]]} if test["path"] in reported else {})}
             for test, reasons in zip(tests, gates) if reasons], survived)


def _failure(result):
    """What the run of a designed file on the original reported of its failure, as far as the harness
    keeps it (``result``: the check's result in the trial's baseline): {"errors": [...], "more"},
    or None where it kept nothing. An error is what failure_digest reduces a failing case, or a
    traceback of the plain output, to, and of that only ``type`` (a built-in exception's name, or
    one of the digest's own few), ``origin`` (whose code raised it: failure_digest.describe; here
    the "candidate" is the original), ``missing`` (the dotted module or name an import error says
    could not be imported) and ``missing_file`` (the file of the tree that could not be opened),
    with ``cases``, how often it came. At most MAX_FAILURE_ERRORS distinct errors, the most
    frequent first; ``more`` counts the occurrences beyond them. ``passed``: how many cases of
    the file passed in that run, where any did (a file with one failing test beside others that
    pass is no file whose every test fails: _environment_lacks). Every value is of a closed
    vocabulary or held to the form of a name (failure_digest), so nothing a test wrote into an
    exception's message is passed on."""
    from . import failure_digest
    if not isinstance(result, dict):
        return None
    cases = result.get("case_errors")
    errors = list(cases.values()) if isinstance(cases, dict) and cases else result.get("output_errors") or []
    kept = [{key: error[key] for key in ("type", "origin", "missing", "missing_file") if isinstance(error.get(key), str)}
            for error in errors if isinstance(error, dict) and isinstance(error.get("type"), str)]
    listed, more = failure_digest.summarize(kept, MAX_FAILURE_ERRORS)
    status = result.get("case_status")
    passed = sum(value == "passed" for value in status.values()) if isinstance(status, dict) else 0
    return {"errors": listed, **({"more": more} if more else {}), **({"passed": passed} if passed else {})} \
        if listed else None


def _failure_note(failure):
    """The sentences a rejection says after not_passing_on_original for what the file's run reported
    (``failure``, _failure), for the designer who is asked to correct the file."""
    from . import failure_digest
    # What an error names as missing is a module or a name that could not be imported, or, for an
    # AttributeError, an attribute that a module does not have: said as what it is.
    own, imported, found, opened = (prompts.text("test_designer.feedback.trial.failure.own_code"),
                                    prompts.text("test_designer.feedback.trial.failure.could_not_import"),
                                    prompts.text("test_designer.feedback.trial.failure.found_no"),
                                    prompts.text("test_designer.feedback.trial.failure.could_not_open"))
    said = [error["type"] + (" " + own if error.get("origin") in failure_digest.OWN else "")
            + (", " + (imported if error["type"] in ("ModuleNotFoundError", "ImportError") else found) + " "
               + error["missing"] if "missing" in error else "")
            + (", " + opened + " " + error["missing_file"] if "missing_file" in error else "")
            + " (%d)" % error["cases"] for error in failure["errors"]]
    return (prompts.render("test_designer.feedback.trial.failure", reported="; ".join(said) + (
        "; " + prompts.render("test_designer.feedback.trial.failure.more", count="%d" % failure["more"])
        if failure.get("more") else "") + (
        "; " + prompts.render("test_designer.feedback.trial.failure.passed", count="%d" % failure["passed"])
        if failure.get("passed") else "")),)


def _project_imports(tree, files):
    """The modules the project's own Python files (``files``, under ``tree``) import, as dotted names:
    each module an import statement names, the names taken from it (``from . import _ext`` may take
    a module), and a relative import as the absolute one it stands for (graph_contract.package_of).
    A file that cannot be read or parsed, lies behind a link or is larger than MAX_TEST_SOURCE
    imports nothing here. What _environment_lacks holds a missing module against: one of these, or
    a package above one, is a module the original itself asks for."""
    found = set()
    for path in sorted(files):
        target = Path(tree) / path
        try:
            if not path.endswith(".py") or _traverses_symlink(tree, path) or not target.is_file() \
                    or target.stat().st_size > MAX_TEST_SOURCE:
                continue
            module = ast.parse(target.read_text(encoding="utf-8-sig", errors="replace"))
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        package = graph_contract.package_of(path, files)
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = graph_contract._relative(package, node.level, node.module) if node.level else node.module
                if base:
                    found.update([base, *(base + "." + alias.name for alias in node.names if alias.name != "*")])
    return found


def _environment_lacks(rejections, imports, files):
    """What is not there where the job's checks run, when that alone is why every one of
    ``rejections`` failed on the original (the refusals of all the files of one leaf in a round,
    those refused before they ran included): the sorted things, each as ``module <name>``; []
    where anything else may be the cause, and for no rejection.

    Every rejection must say that the file did not pass on the original and hold the whole record
    of why (its ``failure``, with nothing beyond the errors it lists and no case that passed),
    and every error of it must have come out of the original's own code (failure_digest.OWN: a
    test that imports a module which is not there has written a wrong test) and be an import
    error that names a module the project's own files import, or a package above one
    (``imports``, _project_imports: a dependency that is not installed, an extension that was
    not built; a module whose name the test handed to the project is neither), and that is no
    module the tree itself holds the source of (``files``: its files by name). A designer can
    change none of these, and a round that asks again gets the same refusal: in one job two
    sessions built an extension in their own workspaces that the trial's tree did not hold, all
    ten of their files failed, and a second round asked both leaves again.

    Whatever a designer could still change leaves the leaf to the next round, which reads what
    the run reported (_failure_note). So nothing is given up for a file of which one test fails
    beside others that pass (the function it reaches has an import of its own; the leaf has
    more to test), for a leaf with another file that was refused before it ran (that file can be
    corrected), for a module that lies in the tree (the test ran a program of the project in a
    way that does not find the module beside it), or for a file that could not be opened (its
    name may come from what the test handed in, in a form its text does not show)."""
    from . import failure_digest
    held = {name[:-len(ending)].replace("/", ".") for name in files for ending in ("/__init__.py", ".py")
            if name.endswith(ending)}
    found = set()
    for item in rejections:
        failure = item.get("failure")
        if ("not_passing_on_original" not in item["reasons"] or not failure or failure.get("more")
                or failure.get("passed")):
            return []
        for error in failure["errors"]:
            module = error.get("missing")
            if (error.get("origin") not in failure_digest.OWN or not module
                    or error["type"] not in ("ModuleNotFoundError", "ImportError")
                    or not any(name == module or name.startswith(module + ".") for name in imports)
                    or any(name == module or name.endswith("." + module) for name in held)):
                return []
            found.add("module " + module)
    return sorted(found)


def _resources(tree, own=None):
    """The files of ``tree`` as the seal of a job's original binds them (execution._candidate_tree):
    every tracked and every untracked, non-ignored file, by name, without nanolize's private state
    and runtime caches. None when the tree holds something that is no file (no seal binds it).

    ``own``: for a private copy of a tree in which a trial's files run beside each other
    (verification._tried_in_copies), the Git directory of the tree it was copied from
    (repository.git_directory). The copy is then read as a working tree of that directory
    (_copied): the same files by the same rule, and nothing the copy says of its own repository
    is read."""
    from .execution import _candidate_tree
    try:
        return _candidate_tree(tree)["files"] if own is None else _copied(tree, own)
    except ValueError:
        return None


def _copied(copy, own):
    """What _resources binds, of ``copy``: a private copy of a tree whose Git directory is ``own``.

    A copy holds the tree's ``.git`` entry, which names the tree's repository, and the checks that
    ran in the copy could have written that entry: Git is never left to find a repository from it
    (repository.run_git says why). Git is given ``own`` outright, with the copy as the working
    tree. It lists by name: what the tree's index tracks, and what the copy holds beside that
    and its ignore rules do not leave out. Nothing is written there (no optional lock is taken),
    so several copies are read at once. Each name is then bound as execution._candidate_tree
    binds it, which this repeats line for line (a test holds the two to the same answer):
    ValueError for what is no file."""
    from .execution import _GITLINK_HELD, _git as git, _private_or_cache
    place = ("--git-dir", str(own), "--work-tree", os.path.realpath(copy))
    names, gitlinks = set(), {}
    for entry in filter(None, git(copy, *place, "ls-files", "--stage", "-z").stdout.decode().split("\0")):
        meta, name = entry.split("\t", 1)
        names.add(name)
        if meta.startswith("160000 "):
            gitlinks[name] = meta.split()[1]
    names.update(filter(None, git(copy, *place, "ls-files", "--others", "--exclude-standard", "-z")
                        .stdout.decode().split("\0")))
    files = {}
    for name in sorted(names):
        if _private_or_cache(name):
            continue
        path = Path(copy) / name
        if path.is_symlink():
            files[name] = {"kind": "symlink", "target": os.readlink(path)}
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[name] = {"kind": "file", "sha256": digest.hexdigest(), "mode": path.stat().st_mode & 0o777}
        elif not path.exists():
            files[name] = {"kind": "missing"}
        elif name in gitlinks and path.is_dir() and not any(path.iterdir()):
            files[name] = {"kind": "gitlink", "commit": gitlinks[name]}
        else:
            raise ValueError("Cannot bind non-file candidate resource: " + name + _GITLINK_HELD * (name in gitlinks))
    return files


def _changed(before, tree):
    """The names whose files in ``tree`` are no longer as ``before`` (_resources) has them, sorted;
    NOT_A_FILE when the tree now holds something that is no file."""
    after = _resources(tree)
    if after is None:
        return [NOT_A_FILE]
    return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


def _restore(tree, before):
    """Make ``tree`` hold the files ``before`` (_resources) again: its tracked files as committed, and
    no untracked, non-ignored file it did not have. RuntimeError when that does not give them back."""
    from .execution import _git as git, _private_or_cache
    tree = git_worktree(tree)  # ``before`` names the files of the whole checkout
    git(tree, "reset", "--quiet", "--hard", "HEAD")
    for name in git(tree, "ls-files", "--others", "--exclude-standard", "-z").stdout.decode().split("\0"):
        path = Path(tree) / name
        if name and name not in before and not _private_or_cache(name) and (path.is_symlink() or not path.is_dir()):
            path.unlink()
    if _changed(before, tree):
        raise RuntimeError("The private copy of the original could not be returned to its files after a trial")


def _leaving(tree, before, manifest, tests, deadline, elsewhere=frozenset()):
    """The tests among ``tests`` that leave ``tree`` other than ``before`` (_resources) after the trial
    of ``manifest`` they ran in: {test path: the names they left, added or changed}. Empty when the
    trial left the tree as it was.

    A trial runs its tests together, so when the tree changed it is first made as it was again,
    and each test runs once more, alone and by ``deadline`` (epoch seconds), on that tree: those
    after which it differs are named, with what each left. A trial of one test needs no such run.
    A test there was no time left to run alone is named with what the trial left, and so is
    every test when none alone leaves anything (what was left needed two of them, or came only
    once): none of them can be said to leave the project as it found it. The tree is as it was
    before the trial when this returns. Nothing is named for a tree whose files could not be
    bound before the trial (``before`` None). A file runs alone in this process, whatever runs the
    job's checks; a file of a compiled language (its ``language``) runs where the job's checks
    run, since it is built first and this process's machine need not have its toolchain.

    ``elsewhere``: the paths of the tests that the trial settled in a private copy of the tree
    (verification._tried_in_copies). Such a test did not run in the tree, and it left its copy as
    it was, alone. So what the trial left in the tree came from the others, and those are the
    ones that run alone: a trial with eight workers does not run every file once more because
    one of them left something. Only when none of the others leaves anything alone (or none ran
    in the tree at all) do the tests of ``elsewhere`` run alone in the tree too, as every test
    did before: a file can reach the tree from a copy by the tree's full name. When no test
    alone leaves anything, those that ran in the tree are named where there are some, else
    every test."""
    left = [] if before is None else _changed(before, tree)
    if not left:
        return {}
    _restore(tree, before)
    if len(tests) == 1:
        return {tests[0]["path"]: left}
    checks = {check["name"]: check for check in scoped._all_checks({"manifest": manifest})}
    found, clean = {}, set()

    def alone(group):
        """Run each test of ``group`` alone in the tree; whether there was time for all of them."""
        for test in group:
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            check = checks[test["check"]["name"]]
            one = {**check, "timeout": min(check["timeout"], remaining), "_until": time.monotonic() + remaining}
            if test.get("language"):
                # A file of a compiled language is built before it runs: where the job's checks run, as the trial
                # ran it (the toolchain is there, and what the trial built of the tree is built on), not here.
                core._run_checks(tree, [one], {})
            else:
                core._run_check(tree, one)
            paths = _changed(before, tree)
            if paths:
                found[test["path"]] = paths
                _restore(tree, before)
            else:
                clean.add(test["path"])
        return True

    here = [test for test in tests if test["path"] not in elsewhere]  # these ran in the tree
    asked = here
    if alone(here) and not found:
        asked = tests
        alone([test for test in tests if test["path"] in elsewhere])
    unknown = [test for test in asked if test["path"] not in clean and test["path"] not in found]
    return {**{test["path"]: left for test in (unknown if found or unknown else here or tests)}, **found}


def _left_note(paths, kind=ecosystems.PYTHON, language=None):
    """A rejection's code and sentence for a test that left the project other than it found it (_leaving).
    ``kind``: the ecosystem of the file (_trial), which says how such a file makes a temporary directory.
    ``language``: the compiled language of the file, where it is of one: where such a file writes
    (COMPILED_LEFT_NOTE), whatever ``kind`` is."""
    named = [path[:MAX_NAME] for path in paths[:MAX_NAMED]]
    more = len(paths) - len(named)
    return [LEAVES_FILES, prompts.render("test_designer.feedback.trial.leaves_files.left", files=", ".join(named) + (
        " and %d more" % more if more else "")) + " " + (
            TOLD.COMPILED_LEFT_NOTE if language else TOLD.LEFT_NOTE if kind == ecosystems.PYTHON else TOLD.ES_LEFT_NOTE)]


def _failed_cases_note(result):
    """The sentence a refusal says after not_passing_on_original for a file of a compiled language
    (``result``: its check's result on the original): which of its cases did not pass, by the names a
    report gives them (at most MAX_NAMED), and how many passed. The verifier's runner reports a case
    by its name and how it ended, so nothing else of the run is told. () where the run reported no case."""
    statuses = result.get("case_status") if isinstance(result, dict) else None
    if not isinstance(statuses, dict):
        return ()
    failed = [str(case).rpartition("::")[2][:MAX_NAME] for case, status in statuses.items()
              if status not in ("passed", "skipped")]
    passed = sum(status == "passed" for status in statuses.values())
    if not failed:
        return ()
    return (prompts.render("test_designer.feedback.trial.compiled.failed_cases", cases=", ".join(failed[:MAX_NAMED]) + (
        " and %d more" % (len(failed) - MAX_NAMED) if len(failed) > MAX_NAMED else "") + (
        "; " + prompts.render("test_designer.feedback.trial.compiled.failed_cases.passed", count="%d" % passed)
        if passed else "")),)


def _unbuilt(test, result):
    """The reasons of a designed file of a compiled language that gave no program on the original
    (``result``: its check's result, whose build verification.build_outcome reads): BUILD_FAILED with
    the compiler's places in the file itself, then those elsewhere (_build_note); where the programs
    that build the language were not there for it, TOOLCHAIN_MISSING, which no correction of the
    file meets."""
    outcome = core.build_outcome(result)
    if outcome == "unavailable":
        missing = [str(item) for item in (result.get("build") or {}).get("missing") or ()]
        return [TOOLCHAIN_MISSING, prompts.render(
            "test_designer.feedback.trial.compiled.toolchain_not_available",
            missing=" (missing: " + ", ".join(missing[:MAX_NAMED]) + ")" if missing else "")
            + " " + prompts.text("test_designer.feedback.trial.nothing_known")]
    if outcome == "timed_out":
        return [BUILD_FAILED, prompts.render("test_designer.feedback.trial.compiled.build_failed_on_original",
                                             build=_build_note(result, test["path"]))
                + " " + prompts.text("test_designer.feedback.trial.compiled.build_failed_on_original.timed_out")]
    build = result.get("build") if isinstance(result.get("build"), dict) else {}
    places = [place for place in build.get("places") or () if isinstance(place, dict)]
    if places and not any(place.get("file") == test["path"] for place in places):
        # No place in the file itself: what the compiler names lies in the project, as this file includes or uses it.
        return [BUILD_FAILED, prompts.render("test_designer.feedback.trial.compiled.build_failed_on_original.elsewhere",
                                             build=_build_note(result, test["path"]))
                + " " + prompts.render("test_designer.feedback.trial.compiled.build_failed_on_original.places", advice=prompts.text(
                    "test_designer.feedback.trial.compiled.build_failed_on_original.places.elsewhere"))]
    return [BUILD_FAILED, prompts.render("test_designer.feedback.trial.compiled.build_failed_on_original",
                                         build=_build_note(result, test["path"]))
            + " " + prompts.render("test_designer.feedback.trial.compiled.build_failed_on_original.places", advice=prompts.text(
                "test_designer.feedback.trial.compiled.build_failed_on_original.places.in_file"))]


def _calls_while_loaded(content, project):
    """The calls of the project (as written; the names of ``project``, its top-level modules, reached
    through any import of the file) that a test file makes while it is loaded: at its top
    level, in a class body, a default value, a decorator or its arguments."""
    from .leaf_test_validity import _import_calls
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not getattr(node, "level", 0):
            for alias in node.names:
                bound.setdefault(alias.asname or alias.name.split(".")[0], set()).add(
                    (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0])
    try:
        called_while_loaded = _import_calls(tree)
    except RecursionError:  # nested too deep to follow: nothing is said
        return []
    found = []
    for called in called_while_loaded:
        parts, base = [], called.func if isinstance(called, ast.Call) else called
        while isinstance(base, ast.Attribute):
            parts.insert(0, base.attr)
            base = base.value
        if isinstance(base, ast.Name) and bound.get(base.id, set()) & set(project):
            found.append(".".join([base.id, *parts])[:MAX_NAME])
    return list(dict.fromkeys(found))[:MAX_NAMED]


HOOKS = ("beforeEach", "afterEach", "beforeAll", "afterAll")  # what a vitest file registers to run with its tests
# A hook that runs once before the tests of a file or a suite: what it calls is called once the file is loaded.
ONCE_HOOKS = ("beforeAll",)
# By the test runner of a design's form: the places outside a test's callback (_es_calls_while_loaded: "top",
# "describe", "once") where a knocked-out function that a test file calls throws before a test of the file ran,
# so that the runner reports no case of the file. A knockout marks the test files its plan's checks name, and
# the files on trial are among them: what a marked file runs while it is loaded runs as written, and what runs
# afterwards throws (es_knockout). As the real runners showed it on a designed file (vitest 4.1.5, Jest 30.5.2):
# - vitest loads the file as a module and calls the callback of a describe once it is loaded: a call at the top
#   (a table of cases built there too) runs as written; one in a describe callback throws and no case is left;
#   one in a beforeAll throws and the cases are skipped. A beforeEach or a test's callback gives a failed case.
# - Jest runs a CommonJS test file as the program's entry (require.main is the file itself), and the mark does
#   not count the entry: a call at the top, in a describe callback or in a table throws while the file is
#   loaded, and no case is left. A beforeAll, a beforeEach or a test's callback gives a failed case. In its
#   ES-module mode (--experimental-vm-modules in a package of type module: what test_designer.jest describes)
#   the same Jest opens the mark, the file having no require: a call at the top and one in a describe callback
#   ran as written. The table does not know the mode (it would have to be read from the command and the
#   package), so it reads such a file as a CommonJS one: a leaf whose files of that mode all lost their cases
#   for another cause is told its calls and asked again, and one that kept its cases is told rightly. (An
#   older Jest, in which a CommonJS test file's require.main is not the file, was not run: there the mark
#   would open too.)
# A runner without an entry is read as one under which every such call may cost the file its cases.
COSTS_CASES = {"vitest": ("describe", "once"), "jest": ("top", "describe")}


def _expects_errors_only(content):
    """The test functions of a pytest file's text that check nothing but that calls raise, by the name
    a case of them is known by (performance._function: without the class and the parameters): a
    name that two tests of the file share is left out, and so is every function of a text that
    does not parse.

    A knockout's report names cases and a text holds functions, so a function is judged whole,
    for every row it is run with. It expects errors only when every statement of its body is one
    of these, and at least one is of the first two kinds: a ``with`` block of ``raises`` calls
    (RAISES: pytest's, unittest's) whose own body holds no ``assert``; the call form
    ``raises(Error, function, ...)`` as a statement of its own; an ``assert`` that names what such
    a block caught (an ``as`` name) and nothing else but the built-in exceptions and the few
    built-in functions an error is read with (ERROR_READERS), which is an assertion on the error;
    a docstring, ``pass``, and an assignment of a value that calls nothing. Anything else may
    check a result (a helper that asserts by itself, an ``assert`` inside the block, one that
    opens a file after it), and the function is then none of these: where this reader cannot
    tell, it does not say "errors only". A block that names SystemExit anywhere in its call is no
    such block either: the exit of a program is its result, with its status."""
    import builtins
    try:
        module = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()

    def raises(call):
        if not isinstance(call, ast.Call) or not isinstance(call.func, (ast.Attribute, ast.Name)):
            return False
        name = call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id
        return name in RAISES and not any(getattr(node, "id", getattr(node, "attr", None)) == "SystemExit"
                                          for argument in (*call.args, *(keyword.value for keyword in call.keywords))
                                          for node in ast.walk(argument))
    readers = ERROR_READERS | {name for name, value in vars(builtins).items()
                               if isinstance(value, type) and issubclass(value, BaseException)}

    def only_errors(function):
        caught, found = set(), False
        for statement in function.body:
            if isinstance(statement, (ast.With, ast.AsyncWith)) and all(raises(item.context_expr) for item in statement.items):
                if any(isinstance(node, ast.Assert) for inner in statement.body for node in ast.walk(inner)):
                    return False  # a result asserted inside the block, before the call that raises
                found = True
                caught.update(item.optional_vars.id for item in statement.items if isinstance(item.optional_vars, ast.Name))
            elif isinstance(statement, ast.Expr) and raises(statement.value) and len(statement.value.args) > 1:
                found = True
            elif isinstance(statement, ast.Assert):
                names = {node.id for node in ast.walk(statement.test) if isinstance(node, ast.Name)}
                if not names & caught or not names <= caught | readers:
                    return False
            elif isinstance(statement, ast.Pass) or isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
                continue
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None and not any(
                    isinstance(node, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom)) for node in ast.walk(statement.value)):
                continue
            else:
                return False
        return found
    tests = [node for node in module.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")]
    tests += [item for node in module.body if isinstance(node, ast.ClassDef) for item in node.body
              if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test")]
    names = [function.name for function in tests]
    return {function.name for function in tests if names.count(function.name) == 1 and only_errors(function)}


def _arguments(text):
    """The arguments of a call's text between its parentheses, cut at the commas that stand in no
    bracket and no string; None where a bracket or a string of it does not close as this reads it
    (a pattern that holds a quote), so that nothing is concluded from a wrong cut."""
    parts, depth, quote, start, index = [], 0, None, 0, 0
    while index < len(text):
        character = text[index]
        if quote:
            index += character == "\\"
            quote = None if character == quote else quote
        elif character in "'\"`":
            quote = character
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and not depth:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    return None if quote or depth else [part.strip() for part in (*parts, text[start:]) if part.strip()]


def _met_by_knockout(expected):
    """Whether what a vitest matcher is given as the error it expects (``expected``: its text) is met
    by what a knocked-out function of an ES module throws, a plain ``Error`` with the knockout's own
    message (es_knockout): True for nothing at all, for ``Error`` itself, and for words or a pattern
    that this message holds; False for another name (a class other than Error) and for words or a
    pattern the message does not hold; None for anything else (an object, a function, a pattern
    that Python's reader does not take): not known."""
    from .es_knockout import KNOCKED
    text = expected.strip()
    if not text or text == "Error":
        return True
    if re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", text):
        return False
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"`" and "\\" not in text and "${" not in text \
            and text[0] not in text[1:-1]:
        return text[1:-1] in KNOCKED
    pattern = re.fullmatch(r"/(.+)/([a-z]*)", text, re.S)
    if pattern:
        try:
            return re.search(pattern.group(1), KNOCKED, re.I if "i" in pattern.group(2) else 0) is not None
        except re.error:
            return None
    return None


def _es_cases(content, path):
    """What each case of a vitest file's text expects, by the name its report gives the case
    (``suite > test``): "some_error" where every expectation of it is that something throws or
    rejects and the plain Error of a knocked-out function meets each of them (_met_by_knockout:
    ``toThrow()`` without an argument or with ``Error`` itself or a pattern any message meets,
    ``rejects.toBeInstanceOf(Error)``, ``assert.throws`` and ``assert.rejects`` with one argument
    or such a second one); "error" where every expectation is that something throws or rejects
    and one of them names another class or words the knockout's message does not hold; "value"
    where one expects anything else. Only the cases that can be laid to their text: a test with
    a plain string for its name that no other test of the file has under the same suites, not the
    rows of ``test.each`` and no test whose name a run computes, with at least one ``expect`` or
    ``assert`` call in its own callback, each ``expect`` followed by its matcher, each expected
    error one this reader can judge, and no call of a function the file itself defines or takes
    from a file beside it (a helper may assert by itself), by an import or, as a CommonJS file of a
    design of Jest files does, by a ``require`` (_require_bound). A module that the callback itself
    loads (a ``require`` there, or an ``import()``) is read the same under both runners: one of the
    project is no helper and the case is judged by what it expects; a file beside the test, or a
    name only a run knows, makes the case unknown. Nor a test that passes when its body fails or runs
    by a condition only a run knows (design_static_es.NOT_SURE: vitest's ``fails``, Jest's
    ``failing``), itself or by its suite: what its body expects is not what its case reports. Every
    other case is unknown and is not in the answer; {} for a text that does not close what it opens.
    The names are those of the report of either runner (case_reports.read_file gives a case of
    Jest's report the form of vitest's)."""
    record = es_modules.read(content, path)
    if not record["complete"]:
        return {}
    calls = es_modules.calls(content, path)
    tokens = es_modules._Module(content, path).tokens
    helpers = {function["name"] for function in record["functions"]} | {
        name["as"] for item in record["imports"] if (item["specifier"] or "").startswith("./") for name in item["names"]} | {
        name for item in record["imports"] if item["form"] == "require" and (item["specifier"] or "").startswith("./")
        for name in _require_bound(tokens, item)}
    sure = {call["start"] for call, _ in design_static_es._tests(calls, sure=True)}
    found, seen = {}, []
    for call, around in design_static_es._tests(calls):
        if call["first"] is None or "()" in call["name"]:
            continue
        name = " > ".join([*around, call["first"]])
        seen.append(name)
        if call["start"] not in sure:
            continue
        inside = [item for item in calls if call["start"] < item["start"] and item["end"] <= call["end"]]
        # What the callback loads by itself: a file beside the test may assert there, and a name that only a
        # run knows may be such a file.
        beside = any(item["form"] in ("require", "dynamic") and call["start"] < item["start"] and item["end"] <= call["end"]
                     and (item["specifier"] is None or item["specifier"].startswith("./")) for item in record["imports"])
        kinds = [None] if beside or any(item["name"].split(".")[0] in helpers for item in inside) else []

        def judged(expected):
            met = _met_by_knockout(expected)
            return None if met is None else "some_error" if met else "error"
        for item in inside:
            parts = design_static_es._parts(item["name"])
            if item["name"] == "expect":
                # Its matcher: the call of a member of what expect gave back, written right behind it.
                matcher = next((other for other in inside if other["name"].startswith(".")
                                and "".join(content[item["end"]:other["start"]].split()) == other["name"]), None)
                chain = design_static_es._parts(matcher["name"])[1:] if matcher is not None else None
                given = content[matcher["start"] + 1:matcher["end"] - 1] if matcher is not None else ""
                if chain is None:
                    kinds.append(None)
                elif "not" in chain or "resolves" in chain:
                    kinds.append("value")
                elif chain[-1] in ("toThrow", "toThrowError") or chain[-2:] == ["rejects", "toBeInstanceOf"]:
                    kinds.append(judged(given))
                elif chain[-1] in design_static_es.INLINE_SNAPSHOTS[1:]:
                    # The words of an error, written into the file: the knockout's own message is none of them.
                    kinds.append("error")
                else:  # another matcher on what was rejected says something of the error that is not read here
                    kinds.append(None if "rejects" in chain else "value")
            elif parts[0] == "assert":
                given = _arguments(content[item["start"] + 1:item["end"] - 1])
                kinds.append("value" if parts[1:] not in (["throws"], ["rejects"]) else None if given is None
                             else judged(given[1]) if len(given) == 2 else "some_error" if len(given) == 1 else None)
        if kinds and None not in kinds:
            found[name] = "value" if "value" in kinds else "error" if "error" in kinds else "some_error"
    return {name: kind for name, kind in found.items() if seen.count(name) == 1}


def _some_error_note(test):
    """What a vitest file that passed the knockout is told of its cases that only expect some error
    (_es_cases): ES_SOME_ERROR_NOTE with their names, at most MAX_NAMED; nothing where its text
    shows none, or is not there to read."""
    names = [name for name, kind in _es_cases(test["content"], test["path"]).items() if kind == "some_error"] \
        if isinstance(test.get("content"), str) else []
    return (TOLD.ES_SOME_ERROR_NOTE % (", ".join(name[:MAX_NAME] for name in names[:MAX_NAMED])
                                  + (" and %d more" % (len(names) - MAX_NAMED) if len(names) > MAX_NAMED else "")),) \
        if names else ()


def _killed_by_errors(test, pair, kind=ecosystems.PYTHON):
    """Whether every case of the designed test file ``test`` that the knockout of its leaf made fail
    (the ``pair``'s ``failed_cases``) expects an error, as far as the file's text says
    (_expects_errors_only; for a vitest file _es_cases). False where a case cannot be laid to the
    text, where the pair names no case or as many as it keeps (there may be more), for a
    scenario or a performance file, which assert nothing, and for a file of a compiled language
    (its ``language``), whose text no reader of this module reads: what is not known gives no note."""
    from .leaf_test_validity import MAX_FAILED_CASES
    cases = pair.get("failed_cases") or ()
    if (pair.get("kill_kind") != "behavior" or not cases or len(cases) >= MAX_FAILED_CASES
            or test.get("scenario") or test.get("performance") or test.get("language")
            or not isinstance(test.get("content"), str)):
        return False
    if kind == ecosystems.PYTHON:
        errors = _expects_errors_only(test["content"])
        return all(kernel._function(str(case)) in errors for case in cases)
    known = _es_cases(test["content"], test["path"])
    return all(known.get(str(case).split("::", 1)[-1]) in ("error", "some_error") for case in cases)


def _require_bound(tokens, item):
    """The names a ``require`` of a test file binds, where the text says them: the one name it is
    assigned to (``const calc = require(path)``, also where one member of it is taken, ``const add =
    require(path).add``) or the names of the plain pattern it is taken apart into (``const { add, sub:
    minus } = require(path)``: add and minus). [] for a require that stands anywhere else (an
    argument, the value of a member) and for a pattern that is more than names: what such a one binds
    is not followed. ``tokens``: the file's (es_modules._Module); ``item``: the require's entry among
    its record's imports."""
    is_ = design_static_es._is
    at = next((index for index, token in enumerate(tokens)
               if token[0] == "name" and token[1] == "require" and token[2] == item["start"]), None)
    if at is None or not is_(tokens, at - 1, "punct", "="):
        return []
    if is_(tokens, at - 2, "name"):
        return [] if is_(tokens, at - 3, "punct", ".", "?.") else [tokens[at - 2][1]]
    if not is_(tokens, at - 2, "punct", "}"):
        return []
    opened = next((index for index in range(at - 3, -1, -1) if tokens[index][0] == "punct" and tokens[index][1] in "{}"), None)
    if opened is None or tokens[opened][1] != "{":
        return []
    names, part = [], []
    for token in [*tokens[opened + 1:at - 2], ("punct", ",")]:
        if token[0] == "punct" and token[1] == ",":
            shape = [(kind, value if kind == "punct" else None) for kind, value, *_ in part]
            if shape == [("name", None)]:
                names.append(part[0][1])
            elif shape in ([("name", None), ("punct", ":"), ("name", None)], [("string", None), ("punct", ":"), ("name", None)]):
                names.append(part[2][1])
            elif part:
                return []
            part = []
        else:
            part.append(token)
    return names


def _es_calls_while_loaded(content, path, files, root=None, places=None):
    """_calls_while_loaded for a vitest file: the calls, as written, of names the file imports from
    the project's files (``files``: the plan's source, by path; a specifier is laid to a file as
    the contract gate lays it, design_static_es._target, with the tree ``root`` for a name that
    is no path) that stand outside every test: not in the callback of a test, an it or a hook
    (HOOKS), and not in the body of a function the file defines by a name, which runs when
    something calls it. What is left runs outside the file's tests: the file's top, the callback
    of a describe, the table of a ``test.each`` (while the file is loaded, or for the callback of
    a describe once it is, by the runner: ``places``). At most MAX_NAMED names; [] for a text that does
    not close what it opens. The names an import statement binds, and those a ``require`` binds
    where the text says them (_require_bound: how a CommonJS file of a design of Jest files takes
    the project; before, such a file was read as one that calls nothing of the project). And a call
    made where a ``require`` of a project file stands, which binds
    no name: of the module itself (``require(path)()``, how a module that is one function is taken)
    and of a member of it (``require(path).build()``); each is named as it is written, with the path.
    A name bound by ``import()`` is not followed. Not read either, because the reader lists no call
    for them or none that can be laid to the require: a member taken with brackets or with ``?.``
    (``require(p)["build"]()``, ``require(p).build?.()``), a require in brackets of its own
    (``(require(p))()``, and a class built where it is required: ``new (require(p))()``,
    ``new (require(p).Table)()``; ``new Table()`` of a bound name is read), a comment between the
    require and the member, and in a TypeScript file ``(require(p) as any).build()`` and
    ``require(p)!.build()``. A file that calls the project in one of these forms is told nothing of
    that call.

    ``places``: where the calls stand that are wanted, of "top" (the file's top: outside every
    callback of a describe), "describe" (in the callback of a describe, SUITES, also the one of what
    ``describe.each(...)`` gave back) and "once" (in the callback of a hook that runs once before the
    tests, ONCE_HOOKS). None for the first two: what stands outside every test and every hook. A call
    stands in a callback only from where the callback's function begins (_callback): one in the name
    or the options of a describe or a test, or in what a mark is given (``describe.runIf(make())``),
    stands where that call stands; a function of the file that a hook or a describe is given by its
    name is that call's callback. Not read: what a function of the file calls where the file itself
    calls that function at its top (``function rows() { return build(); }`` and ``const all = rows();``),
    which under Jest costs the file its cases like a call written there. Which of the places cost a file
    its cases under the knockout is the test runner's matter (COSTS_CASES)."""
    from . import es_imports
    record = es_modules.read(content, path)
    if not record["complete"]:
        return []
    project = None if root is None else es_imports.Project(root, es_imports._OnDisk(root, files))
    tokens = es_modules._Module(content, path).tokens
    required = [item for item in record["imports"] if item["form"] == "require" and item["specifier"] is not None
                and design_static_es._target(item["specifier"], path, files, project)[0]]
    bound = {name["as"] for item in record["imports"]
             if item["form"] == "static" and not item["type_only"] and item["specifier"] is not None
             and design_static_es._target(item["specifier"], path, files, project)[0]
             for name in item["names"] if not name["type_only"]} | {
        name for item in required for name in _require_bound(tokens, item)}
    calls = es_modules.calls(content, path)
    # The calls made where such a require stands, by where they start: the call of what it gave (the reader
    # names it ``require()``, right behind the require) and the call of a member written right behind it.
    direct = {}
    for item in required:
        for call in calls:
            if call["name"] == "require()" and call["start"] >= item["end"] and not content[item["end"]:call["start"]].strip():
                direct[call["start"]] = 'require("%s")()' % item["specifier"]
            elif call["name"].startswith(".") and call["start"] > item["end"] \
                    and "".join(content[item["end"]:call["start"]].split()) == call["name"]:
                direct[call["start"]] = 'require("%s")%s()' % (item["specifier"], call["name"])
    # A test's own call, with its callback, is ``test(...)`` or the call of what ``test.each(...)`` gave back;
    # the callback is what follows the first function among the call's arguments, or the body of a function
    # of the file that the call is given by its name.
    named = {function["name"]: (function["body_start"], function["body_end"]) for function in record["functions"]
             if function["body"] in ("block", "expression") and function.get("name")}

    def callbacks(names):
        return [span for span in (_callback(tokens, call, named) for call in calls
                                  if design_static_es._parts(call["name"])[0] in names
                                  and call["name"].rpartition(".")[2] not in ("each", "for")) if span is not None]

    def within(spans, call):
        return any(start <= call["start"] < end for start, end in spans)
    once = callbacks(ONCE_HOOKS)
    tests = callbacks((*design_static_es.TESTS, *(name for name in HOOKS if name not in ONCE_HOOKS)))
    inside = callbacks(design_static_es.SUITES)
    # The body of a function the file defines by a name runs when something calls it: not read, but where
    # the file hands the function to a hook that runs once or to a describe, which then is what calls it.
    bodies = [span for span in named.values() if span not in once and span not in inside]
    wanted = ("top", "describe") if places is None else tuple(places)
    found = [direct.get(call["start"], call["name"])[:MAX_NAME] for call in calls
             if (call["start"] in direct or call["name"].split(".")[0] in bound) and not within(tests, call)
             and (within(once, call) or not within(bodies, call))
             and ("once" if within(once, call) else "describe" if within(inside, call) else "top") in wanted]
    return list(dict.fromkeys(found))[:MAX_NAMED]


def _callback(tokens, call, named=None):
    """(start, end) of the callback a call of a test file's own vocabulary is given (``call``: an entry of
    es_modules.calls for a ``describe``, a ``test`` or a hook; ``tokens``: the file's): from the first
    function among the call's arguments, an arrow or the word ``function``, to the call's end. The
    function may stand in brackets, in a call that wraps it or before a cast
    (``test("t", wrap(() => { ... }))``, ``(async () => { ... }) as any``): what is written behind where
    it begins is the callback's. Where the call is given none and one of its own arguments is the name of
    a function the file defines (``named``: {name: the span of its body}; ``beforeAll(setup)``), that body.
    None for a call that is given neither (a name alone, the condition of a mark)."""
    depth, given = 0, None
    for index, token in enumerate(tokens):
        if token[2] < call["start"]:
            continue
        if token[2] >= call["end"]:
            break
        if token[0] == "punct" and token[1] in ("(", "[", "{"):
            depth += 1
        elif token[0] == "punct" and token[1] in (")", "]", "}"):
            depth -= 1
        elif depth >= 1 and (token[0] == "punct" and token[1] == "=>" or token[0] == "name" and token[1] == "function"):
            return token[2], call["end"]
        elif (depth == 1 and given is None and named and token[0] == "name" and token[1] in named
              and design_static_es._is(tokens, index - 1, "punct", "(", ",")
              and design_static_es._is(tokens, index + 1, "punct", ")", ",")):
            given = named[token[1]]
    return given


def _knockout_notes(code, pair, loaded=(), carried=(), kind=ecosystems.PYTHON, late=(), language=None):
    """The sentences a rejection says after ``code`` for what the knockout ``pair`` showed; none for
    most codes. ``loaded``: the calls of the project the file makes while it is loaded (a vitest or Jest
    file: outside the callbacks of its tests). ``late``: of a vitest or Jest file, the calls that stand where
    a knocked-out function throws before a test ran, under its command's runner (COSTS_CASES). ``carried``:
    the files of the leaf that the job keeps as the original's, which no knockout touches
    (leaf_test_validity.kept_sources). For a pair
    no knockout gave a verdict on (NOT_RUN), that nothing is known of the file's strength, and why
    (the pair's reason): never the notes of a test that passed the knockout. For a test that
    passed the knockout of a leaf with functions in a file it shares, also which functions the
    knockout replaced there (the pair's ``replaced``, leaf_test_validity._tree_runs): nothing
    else of such a file is the leaf's for a knockout, and a designer that reaches the leaf
    through something else there cannot tell that from a weak assertion. And for a test that
    also passed without what a preparation built from the leaf's own files (the pair's
    ``withheld``), that it did (WITHHELD_NOTE): the code of such a leaf is what was built. And for a
    test that passed the knockout of a leaf with kept files, which files those are (KEPT_NOTE), and
    after the knockout of ES modules, the code of the leaf that it left as it is (the pair's
    ``unreplaced``; UNREPLACED_NOTE): a test that exercises only kept code, or only code the
    knockout left as it is, passes whatever it asserts, and its designer was told nothing of either.

    ``kind``: the ecosystem of the file (_trial). A vitest or Jest file is told the same in its own
    terms (ES_KNOCKOUT_NOTES): its ``loaded`` calls where it passed the knockout (ES_LOADED_NOTE), its
    ``late`` ones where it lost its cases (ES_LATE_NOTE); each note says why. Which places are late
    differs by runner and is not said in a runner's name (COSTS_CASES).

    ``language``: the compiled language of the file, where it is of one (design_tests' ``compiled``):
    its knockout is its language's (every function compiled from the leaf's own source files ends
    the running case), and what is said of it is said in those words (COMPILED_KNOCKOUT_NOTES,
    COMPILED_NOT_RUN_NOTE), never in the words of importing a Python module or of a vitest or Jest
    file, whatever ``kind`` is; nothing else of what is above is said of such a file."""
    if language:
        if code == NOT_RUN:
            return (TOLD.COMPILED_NOT_RUN_NOTE.format(cause=pair.get("reason") or "no knockout of it was planned"),)
        return TOLD.COMPILED_KNOCKOUT_NOTES.get(code, ())
    if code == NOT_RUN:
        return (TOLD.NOT_RUN_NOTE.format(cause=pair.get("reason") or "no knockout of it was planned"),)
    if code != "no_behavioral_knockout_failure":
        if kind != ecosystems.PYTHON and code in TOLD.ES_KNOCKOUT_NOTES:
            return (*((TOLD.ES_LATE_NOTE % ", ".join(late),) if late and code == "import_only_knockout_failure" else ()),
                    *TOLD.ES_KNOCKOUT_NOTES[code])
        return TOLD.KNOCKOUT_NOTES.get(code, ())
    shared = (TOLD.SHARED_NOTE % (", ".join(pair["replaced"])
                             + (" and %d more" % pair["replaced_more"] if pair.get("replaced_more") else "")),) \
        if pair.get("replaced") else ()
    if pair.get("withheld"):
        shared += (TOLD.WITHHELD_NOTE % (", ".join(pair["withheld"])
                                    + (" and %d more" % pair["withheld_more"] if pair.get("withheld_more") else "")),)
    if pair.get(extension_knockout.PAIR) and pair.get("outcome") == "survived":
        shared += (TOLD.EXTENSION_NOTE % ", ".join(pair[extension_knockout.PAIR]),)
    if carried:
        shared += (TOLD.KEPT_NOTE % (", ".join(name[:MAX_NAME] for name in carried[:MAX_NAMED])
                                + (" and %d more" % (len(carried) - MAX_NAMED) if len(carried) > MAX_NAMED else "")),)
    # A signature without a body (an overload, a declaration) holds no code a test could exercise.
    left = [item[:MAX_NAME] for item in pair.get("unreplaced") or () if not item.endswith(("(overload)", "(declaration)"))]
    if left:
        shared += (TOLD.UNREPLACED_NOTE % (", ".join(left) + (" and more" if pair.get("unreplaced_more") else "")),)
    if kind != ecosystems.PYTHON:
        return (*((TOLD.ES_LOADED_NOTE % ", ".join(loaded),) if loaded else ()), *shared)
    if loaded:
        return (prompts.render("test_designer.feedback.knockout.loaded", calls=", ".join(loaded)), *shared)
    if pair.get("kept"):
        return (prompts.render("test_designer.feedback.knockout.working", functions=", ".join(pair["kept"]) + (
            " and %d more" % pair["kept_more"] if pair.get("kept_more") else "")), *shared)
    return shared or TOLD.KNOCKOUT_NOTES.get(code, ())


def _unchanged(before, after, path=""):
    """The functions of the file text ``after`` that are what the text ``before`` holds under the
    same name (a method as ``Class.method``), by their syntax trees: every one of them, in the
    file's order. The second reviewer is told that a function the list does not name was written
    or changed after the first review (test_reviewer.earlier), so the list leaves none out. Cut
    at MAX_NAMED, it made the sixth and later untouched functions of a corrected file changed
    ones, and a reviewer that read such an entry refused the file for one of them that the first
    review had called sound; no round follows that review. A file is at most MAX_CONTENT_BYTES,
    which the reviewer reads anyway; its names can be several times that (a class's or a suite's
    name stands before each of its tests), far below what a prompt may hold. []
    where either text does not parse, and where anything of the two files that is no function of
    its own differs (an import, a constant, a class's own statements): a function reads those,
    so one whose own text is the same may then do something else. A name longer than MAX_NAME is
    left out, as a changed one is: cut, it was the name of every test that begins so, a changed
    one among them. Of a vitest file (``path``:
    design_static_es.is_es), whose tests are calls and no functions, its cases (_unchanged_cases)."""
    if design_static_es.is_es(path):
        return _unchanged_cases(before, after, path)

    def parts(text):
        try:
            module = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
        functions, rest = {}, []
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[node.name] = ast.dump(node)
            elif isinstance(node, ast.ClassDef):
                held = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
                functions.update({node.name + "." + item.name: ast.dump(item) for item in held})
                node.body = [item for item in node.body if item not in held]
                rest.append(ast.dump(node))
            else:
                rest.append(ast.dump(node))
        return functions, rest
    old, new = parts(before), parts(after)
    if old is None or new is None or old[1] != new[1]:
        return []
    return [name for name, text in new[0].items() if old[0].get(name) == text and len(name) <= MAX_NAME]


def _unchanged_cases(before, after, path):
    """_unchanged for a vitest file: the cases of the text ``after``, each as vitest's report names
    it (``suite > test``, design_static_es.test_names), whose text is what ``before`` holds under
    the same name, token by token with the line breaks between tokens (a line break can end a
    statement; a comment and other white space are not compared): every one of them, as
    _unchanged names every function.

    Python's parser could not read such a file, so the list was always empty, and the second
    reviewer was told that every case had been written or changed after the first review. A case
    is named only where it can be laid to its text in both files: its name is one plain string
    that no other test of the file has, it is no table of cases and lies in no suite that is
    one (``test.each``, ``describe.each``: one text for many cases), it is a test that runs
    (design_static_es reads it as one, not marked skip or todo) and it lies in no other test.
    Every other test is part of what is outside the
    cases, with the imports, the helpers, the hooks and the suites' own lines; [] where that
    differs between the two files, since a case reads it, and where either text does not close
    what it opens. And a case is named only where it stands at the same place of what is outside
    the cases in both files: one that was moved into another suite of the same name, into a
    suite whose name is computed or under a condition has the name and the text it had, and
    runs with other hooks and constants, or not at all. So a case that is not named counts as
    changed, as every case did."""
    def parts(text):
        if not es_modules.read(text, path)["complete"]:
            return None
        tokens = es_modules._Module(text, path).tokens
        lines = [0] + [found.end() for found in re.finditer("\n", text)]
        calls = es_modules.calls(text, path)
        tests = design_static_es._tests(calls)
        names = [" > ".join([*around, call["first"]]) for call, around in tests if call["first"] is not None]
        # The calls that take a table's rows: ``test.each(rows)(name, ...)`` is the call of a call's result.
        tables = [(call["start"], call["end"]) for call in calls if call["name"].endswith("()")]
        cases, spans = {}, []
        for call, around in tests:  # by where their parentheses open: a test before one that lies in it
            start = lines[call["line"] - 1] + call["column"]  # where the callee starts (es_modules._calls)
            name = " > ".join([*around, call["first"]]) if call["first"] is not None else None
            if name is None or names.count(name) != 1 or any(first <= call["start"] < end for first, end in tables) \
                    or any(first <= start < end for first, end, _ in spans):
                continue
            spans.append((start, call["end"], name))
            cases[name] = [(text[token[2]:token[3]], token[4]) for token in tokens if start <= token[2] < call["end"]]
        rest, places, closed = [], {}, False  # ``closed``: the token before this one ended a case
        for token in tokens:
            inside = next((name for first, end, name in spans if first <= token[2] < end), None)
            # The semicolon that ends a case's statement goes with the case: a case that was taken out
            # leaves nothing behind, as a function that was taken out of a pytest file leaves nothing.
            if inside is None and not (closed and token[:2] == ("punct", ";")):
                rest.append((text[token[2]:token[3]], token[4]))
            elif inside is not None:
                # Where the case stands: how much of what is outside the cases comes before it.
                places.setdefault(inside, len(rest))
            closed = inside is not None and any(token[3] == end for _, end, _ in spans)
        # A case is its text and its place: the same text at another place is another case.
        return {name: (found, places.get(name)) for name, found in cases.items()}, rest
    old, new = parts(before), parts(after)
    if old is None or new is None or old[1] != new[1]:
        return []
    return [name for name, text in new[0].items() if old[0].get(name) == text and len(name) <= MAX_NAME]


def _left_out(plan, removed=None):
    """What a designer's payload, and the payload of the review of its files, says of the capabilities
    the job of ``plan`` leaves out (``left_out_capabilities``): {"labels": the labels of at most
    MAX_LEFT_OUT of them, in the plan's order, "ids": their ids in the same order (a refusal for
    the scope names a capability by its id: execution._scope_trial), "more": how many more there
    are}; None where the selection leaves nothing out of that tree.

    Named are the removed capabilities under which the tree a designed file is also run in
    (design_tests' ``scope``) leaves a file out: one that owns a source file no candidate keeps, one
    that alone has a resource file beside its source or another file under its paths (a document, a
    launcher's file: scope_baseline.lists' ``resources``), and one that holds a carried file which left
    the edition with it (selection.carry_left_out), also where it has no source of its own. The last were not named
    while the tree kept such a file; since it leaves the file out, a designed file that reads it is
    refused for the scope with that capability's id, and its designer has to have been told of the
    capability. A removed capability whose files all stay, with a kept capability or as carried
    files, takes nothing away that a test could reach.

    ``removed``: the lists the job recorded when it built that tree ({"source", "resources"}: path ->
    its owners; made with the verifier's own files spared), where the job has them: the owners in
    them are exactly the ids a refusal for the scope can name, and reading them costs nothing.
    Without them (a design by hand, a job whose tree is not built yet) the plan is read: the source
    only removed capabilities own (scope_baseline.removed_source) and the carried files that left
    (carried_left). Not asked there: which other files lie beside removed source or under removed
    capabilities' paths alone (scope_baseline.lists asks where every file lies and reads the plan's
    tree for what the verifier keeps; asked for each removed capability, as it once was, it took 18
    seconds of every design call on a plan of 200 capabilities); a capability that has such a file
    has as a rule source of its own and is named for that. The files the tree leaves out beside
    capabilities kept whole (lists' ``kept``) name no capability here: a kept capability is not left out."""
    from .scope_baseline import carried_left, removed_source
    found = removed if isinstance(removed, dict) else {"source": removed_source(plan), "resources": carried_left(plan)}
    # Whatever the lists hold, only a capability this plan removes is one it leaves out.
    gone = {owner for part in (found.get("source"), found.get("resources")) if isinstance(part, dict)
            for owners in part.values() if isinstance(owners, list) for owner in owners} & set(
        (plan.get("selection") or {}).get("removed") or ())
    left = [node for node in plan["capabilities"] if node["id"] in gone]
    return {"labels": [str(node.get("label") or node["id"])[:MAX_LISTED_NAME] for node in left[:MAX_LEFT_OUT]],
            "ids": [node["id"] for node in left[:MAX_LEFT_OUT]], "more": max(0, len(left) - MAX_LEFT_OUT)} if left else None


def _kept_told(files):
    """A designer's payload fields for the files of its leaf that the job keeps as the original's
    (``files``: leaf_test_validity.kept_sources): ``kept_files``, at most MAX_KEPT_FILES of them, and
    ``kept_files_more``, how many more there are, where there are more."""
    more = len(files) - MAX_KEPT_FILES
    return {"kept_files": list(files[:MAX_KEPT_FILES]), **({"kept_files_more": more} if more > 0 else {})}


def _nothing_to_knock_out(tree, plan, leaves, compiled=None):
    """The ``leaves`` in which a knockout has nothing to replace, read as the knockout reads them
    (leaf_test_validity._knockouts_here): a leaf that alone owns no Python file among the selected
    capabilities (no_exclusive_python_source), or whose own Python files in ``tree`` define no
    function, a method or a nested one included (no_function_bodies). A check counts for such a
    leaf without that evidence (discriminates), so its designer is told that the step is skipped.
    A file that cannot be read or parsed, or that is a symbolic link, says nothing: the knockout
    ends with an error there, and its leaf is not among these. Nor is a leaf of a graph-contract
    manifest to which the contract assigns a function in a Python file it shares with another
    selected capability: the knockout replaces that function
    (leaf_test_validity.contract_functions).

    A leaf's JavaScript and TypeScript files are read as their knockout reads them, where the table of
    ecosystems says it has one (knockout_sources with ``node``): a file has nothing to replace when the
    knockout would replace no body in it (es_knockout.knock, with the structure index's places where a step
    gave them). A leaf of such files with a function is therefore not among these, and its designer is told
    that its tests must fail when its functions are knocked out.

    Where the design has leaves of a compiled language that the job builds designed files for
    (``compiled``: design_tests'), such a leaf is read as its language's knockout reads it
    (leaf_test_validity.knockout_sources with ``compiled``, the lists the matrix knocks out by): it is
    none of these where its toolkit finds a file of the leaf's own that a knockout changes. One whose
    code is all in headers has no such file, and is among these where it is by what is said above."""
    from . import es_knockout
    from .leaf_test_validity import knockout_sources

    def bare(name, placed):
        target = Path(tree) / name
        if es_knockout.is_source(name):
            try:
                text = None if target.is_symlink() else target.read_bytes().decode("utf-8")
            except (OSError, ValueError):
                text = None
            return (text is not None and es_modules.read(text, name)["complete"]
                    and not es_knockout.knock(text, name, (placed or {}).get(name))["bodies"])
        try:
            module = None if target.is_symlink() else ast.parse(target.read_bytes())
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            module = None
        return module is not None and not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                                              for node in ast.walk(module))

    # With leaves of a compiled language among the design's (``compiled``), the lists are the ones the matrix
    # knocks out by: a file of such a leaf that its toolkit can knock out is in its list, and is no Python file
    # without a function (bare says "not bare" of what does not parse as Python).
    sources = knockout_sources(plan, tree, node=True, compiled=bool(compiled))
    # What is knocked out whole is the leaf's own; a file it shares is in the list for its functions there.
    return {leaf for leaf in leaves if leaf in sources and not sources[leaf].only
            and all(bare(name, sources[leaf].placed) for name in sources[leaf])}


def _rejection(label, test, reasons):
    """The record of one refused proposal; ``scenario`` says that it was a scenario file, not a test,
    and ``performance`` that it was a performance file, with its kind."""
    return {"round": label, "capability": test["capability"], "path": test["path"], "reasons": reasons,
            **({"scenario": True} if test.get("scenario") else {}),
            **({"performance": test["performance"]} if test.get("performance") else {})}


def _timed(tree, plan, benchmarks, settings, policy, deadline, timing, prepared=None):
    """The benchmark files of one round after their trial (performance.trial, one batch for all of
    them): [(the file with what the trial says of it, ``trial``: its cases and the reason nothing
    of it was measured, the lines that say why a function of it is no criterion)]. ``timing``
    collects where the trials ran (the last one's place) and how long they took together.

    The trial raises what a batch of checks raises when the place the job's checks run in cannot
    be used (a compute node that did not start in its queue time, an allocation that ended).
    That is no fault of a file and no reason to stop the design: the round keeps the tests and
    count files that passed their own trial, and its benchmark files are refused as not timed,
    with a line that says so, so their leaves are asked again while a round may start. Where the
    trial itself says that the batch of the GPU files failed (its ``unavailable``), those files
    alone are refused so, and what the processor's batch timed stands. A worker's stop is none
    of this: it passes. (Before,
    the error ended the whole design, the tests that had just passed included, and the job had no
    performance contract.) The line says to send the file again as it is only for an error of the
    place (CheckExecutorUnavailable, an OSError): any other one may come again with the same file.

    Not in a job that is bound to its compute node (the main job of a pair, check_executor.bound):
    there a node that cannot be used goes up as it is raised, as it does from a trial of tests, and
    the job waits for its owner with the steps it has. A round that went on without its benchmark
    files would let what the node did decide which of them the job has."""
    def untimed(kind, place):
        return prompts.render("test_designer.feedback.performance.trial_unavailable", kind=kind) + (
            " " + prompts.text("test_designer.feedback.performance.trial_unavailable.resend") if place else "")
    try:
        # (``language``: of a file whose generator its check's words do not show, a benchmark file of ES modules.)
        result = kernel.trial(tree, plan, [{key: test[key] for key in ("path", "capability", "check", "functions", "device",
                                                                       "language")
                                            if key in test} for test in benchmarks], settings, policy, deadline,
                              **({"prepared": prepared} if prepared else {}))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        from .check_executor import CheckExecutorUnavailable, bound
        from .execution import WORKER_STOPS
        if isinstance(error, WORKER_STOPS) or isinstance(error, CheckExecutorUnavailable) and bound():
            raise  # a worker's stop is no trial that could not run: it always passes
        # What was said, for the job's own record (measured["unavailable"], scope "declared"): the line a
        # designer reads names the kind alone, and the words may name the batch's log.
        timing.setdefault("unavailable", []).append({"type": type(error).__name__, "message": str(error)[:2000]})
        said = untimed(type(error).__name__, isinstance(error, (CheckExecutorUnavailable, OSError)))
        return [({**test, "trial": _claimed(test, {"reason": "trial_unavailable", "cases": [
            {"function": function["name"], "measures": function["measures"], "criterion": False,
             "reason": "trial_unavailable"} for function in test["functions"]]})}, [said]) for test in benchmarks]
    # The batch of the GPU files failed and theirs alone could not be timed (performance._batches): what the
    # processor's batch measured stands, and those files are asked for again like any that could not be timed.
    failed = result.get("unavailable")
    if failed:
        timing.setdefault("unavailable", []).append({key: failed[key] for key in ("type", "message")})
    timing["place"], timing["seconds"] = result.get("place"), timing["seconds"] + float(result.get("seconds") or 0)
    if result.get("gpu_place"):  # where the files of device "gpu" were tried: a batch of their own
        timing["gpu_place"] = result["gpu_place"]
    if result.get("gpu_not_had"):  # no GPU could be had for that batch: what the executor said, for the job's record
        timing.setdefault("gpu_not_had", []).append(result["gpu_not_had"])
    found = {item["path"]: item for item in result["files"]}
    timed = []
    for test in benchmarks:
        item = _claimed(test, found.get(test["path"]) or {"reason": "not_reported", "cases": [
            {"function": function["name"], "measures": function["measures"], "criterion": False, "reason": "not_reported"}
            for function in test["functions"]]})
        timed.append(({**test, "trial": item},
                      [untimed(failed["type"], failed.get("place"))] if failed and item.get("reason") == "trial_unavailable" else
                      # A benchmark of a claim (scope "declared") has sentences of its own where they differ.
                      [kernel.explained(case, settings, **({"claimed": True} if "claimed" in test else {}))
                       for case in item["cases"] if not case.get("criterion")]))
    return timed


def _timed_here(timing=None):
    """Whether a trial of benchmark files runs on this machine: no node takes the batches of the job whose tool
    runs now (its check executor is local, or the design runs outside a job), which is the first thing
    performance.trial asks for each batch. And where a node takes them but an earlier timing of this design
    (``timing``: what _timed keeps of them) ran in this process all the same, because the node answered that it
    cannot measure (performance._batch: the place of such a timing is ``worker``). A design with waves reads it
    for each settling that has benchmark files to time. False where the place cannot be asked (a saved state
    that cannot be read, a scheduler that does not answer): the timing itself turns such an error into
    refusals, and asked before it the same error would end the design. A worker's stop that comes while the
    place is asked passes."""
    from . import check_executor
    if ((timing or {}).get("place") or {}).get("kind") == "worker":
        return True
    try:
        return check_executor.remote() is None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        from .execution import WORKER_STOPS
        if isinstance(error, WORKER_STOPS):
            raise  # a worker's stop is no place that cannot be asked: it always passes (as in _timed)
        return False


def _claimed(test, trial):
    """``trial`` (what a trial says of the benchmark file ``test``) with the claim each of its cases
    measures, in a job of scope "declared" (the file's functions name one each); as it is otherwise."""
    named = {function["name"]: function["claim"] for function in test["functions"] if "claim" in function}
    if not named:
        return trial
    return {**trial, "cases": [{**case, **({"claim": named[case["function"]]} if case.get("function") in named else {})}
                               for case in trial["cases"]]}


def _beyond(most, fits, holds):
    """The reasons of a benchmark file that is refused for the job's cap of timed functions."""
    return ["beyond_max_benchmarks", prompts.render(
        "test_designer.feedback.performance.beyond_max_benchmarks", most="%d" % most, fits="%d" % max(0, fits),
        holds="%d" % holds) + (
            ": " + prompts.text("test_designer.feedback.performance.beyond_max_benchmarks.fewer") if fits > 0 else "")]


def _claim_told(claim):
    """A claim of the owner's setting as a designer and a reviewer are told it: its id, where the
    project says it (the file, the line and the quoted words), what is measured, how the project
    itself runs it where it says so, and the device. Not the capability (the payload's leaf) and
    not how many GPUs the project names: a benchmark here runs with one."""
    return {"id": claim["id"], "source": dict(claim["source"]), "kind": claim["kind"], "measures": claim["measures"],
            **({"run": claim["run"]} if claim.get("run") else {}), "device": claim["device"]}


def _reviewed_measures(test):
    """What a reviewer is told of the functions of a performance file: each one's name and sentence,
    and for a benchmark file whether its trial found it a criterion (a file is kept for the ones
    that are; the others are measured and never decide)."""
    if test["performance"] != "time":
        return test["functions"]
    return [{"name": case["function"], "measures": case["measures"], "criterion": case.get("criterion") is True,
             **({"claim": case["claim"]} if "claim" in case else {})}  # scope "declared": the claim it measures
            for case in test["trial"]["cases"]]


def _project_test_patterns(tree, key="python_files"):
    """The ``python_files`` of the project's own pytest configuration, as written: the names of the
    files it collects as test files beside pytest's own (a pattern that takes every Python file
    included, which repository.pytest_collection leaves out). With ``key`` ``python_functions``:
    the names of the functions it collects as tests, as written ([] where it says nothing)."""
    from .repository import pytest_settings
    value = (pytest_settings(tree) or {}).get(key)
    return value.split() if isinstance(value, str) else [
        item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _with_tests(manifest, tests, tree):
    """``manifest`` plus the tests' checks, its source binding moved to the tree's commit."""
    updated = copy.deepcopy(manifest)
    updated["checks"] = [*updated.get("checks", []), *(test["check"] for test in tests)]
    if "understanding" in updated:
        from .understanding import held_source
        # As every plan of a bound manifest holds its tree to the block: a tree of a job or of a design by
        # the files Git holds and by the production source, not by what the checks that ran there left.
        snapshot = collect_snapshot(tree)
        binding = held_source(Path(snapshot["root"]), snapshot)
        if {key: binding[key] for key in ("files", "content_sha256")} != {
                key: updated["understanding"]["source"][key] for key in ("files", "content_sha256")}:
            raise ValueError("Test design changed reviewed non-test source")
        updated["understanding"]["source"] = binding
        if updated.get("knowledge", {}).get("source_binding"):
            updated["knowledge"]["source_binding"]["git_head"] = binding["git_head"]
    return updated


def _workers(policy, targets):
    """How many sessions of the leaf runner run at once: the owner's runner_workers. Without it, one
    for each of the ``targets`` a design has (how many leaves), at most MAX_WORKERS: a designer
    that waits for a worker starts late, or not at all once the time rounds start in is over,
    and a session waits for its model most of the time. (Before, WORKERS: eight at once, however
    many leaves were asked for.) In a job of a local pair, whose two jobs share one machine, the
    cores cap it too (pair.designers_at_once): the designers' own commands would otherwise take
    the processor from the gates of the freeze and from the draft job."""
    given = (policy or {}).get("runner_workers")
    if given is not None:
        return given
    from . import check_executor, pair
    config = check_executor._current()
    cap = pair.designers_at_once() if config is not None and pair.here(config) else MAX_WORKERS
    return max(1, min(MAX_WORKERS, targets, cap))


def _written(workspace, path, leaf, performance=False, place=None, language=None, timed=None):
    """The text of the test file a designer's session left at ``path`` in its ``workspace``, or None.

    Only a file directly in the leaf's own directory (_directory, under ``place`` where the leaf's
    files stand elsewhere than under DESIGNED_TESTS) with a test file's name, or a scenario file's,
    is read, as itself: a regular file, reached through no symbolic link, of at most
    MAX_CONTENT_BYTES and UTF-8. The session has ended when this is read. With ``performance``
    (the session was asked for performance files) a benchmark file's name and a count file's too.
    ``language``: the compiled language the leaf is asked for files of (design_tests' ``compiled``):
    then only a test file's or a scenario file's name in that language is one. ``timed``: the language
    of the leaf's benchmark files where their generator is not the native one (benchmark_generators): with
    ``performance`` a benchmark file's name of that generator is one too, in the same directory: under
    ``place`` where the leaf has one. (Before, a benchmark file of another generator was looked for under
    DESIGNED_TESTS whatever the leaf's place: a session that left its file where it was told to, and listed
    it without its content, was answered that the workspace holds no file there.)"""
    names = "test|scenario" + ("|bench|count" if performance else "")
    bench = performance and timed is not None and benchmark_generators.of(timed).is_file(path, leaf, timed, place=place)
    if language is not None:
        if not (any(_compiled_path(path, leaf, language, kind) for kind in ("test", "scenario")) or bench) \
                or _traverses_symlink(workspace, path):
            return None
    elif not (bench or re.fullmatch(re.escape(_directory(leaf, place)) + "(?:" + names + r")_[a-z0-9_]+\.py", path)
              or any(re.fullmatch(re.escape(_directory(leaf, place)) + form["pattern"], path)  # a test of another ecosystem
                     for kind in ecosystems.names() if kind != ecosystems.PYTHON for form in ecosystems.forms(kind))) \
            or _traverses_symlink(workspace, path):
        return None
    target = Path(workspace) / path
    try:
        if not target.is_file() or target.stat().st_size > MAX_CONTENT_BYTES:
            return None
        return target.read_bytes().decode("utf-8")
    except (OSError, ValueError):
        return None


def _drafts(workspace, leaf, tree, performance=False, named=None, place=None, language=None, timed=None):
    """The test files a designer's session wrote for ``leaf`` and left in its ``workspace``:
    {path: text} of at most MAX_DRAFTS files (_written), first by name, that ``tree`` does not hold.

    Only files of the design's own form: pytest's (``.py``), or with ``named`` (the pattern of a test
    file's own name in a design of another ecosystem's files, as _earlier_files takes it) the files so
    named. Before, every form's names were taken in every design, and a session that was to finish a
    Jest design's files was handed a ``.py`` and a vitest file to finish, each of which is refused for
    its path whatever it holds. The files are those of the leaf's own directory (_directory, under
    ``place`` where the leaf's files stand elsewhere than under DESIGNED_TESTS).
    ``language``: the compiled language the leaf is asked for files of, where it is of one: its files
    are named by that language, not by the design's form. ``timed``: the language of the leaf's
    benchmark files where their generator is not the native one: with ``performance`` a benchmark file
    of that generator is one of these too, whatever the design's form (_written says which names
    these are)."""
    try:
        names = sorted(item.name for item in (Path(workspace) / _directory(leaf, place)).iterdir())
    except OSError:
        return {}
    found = {}
    for name in names:
        path = _directory(leaf, place) + name
        # The design's own form holds for the files of the one command. A compiled leaf's files are named by its
        # language, and a benchmark file of a generator that is not the native one by that generator: _written
        # reads them.
        if language is None and not (name.endswith(".py") if named is None else re.fullmatch(named, name)) and not (
                performance and timed is not None and benchmark_generators.of(timed).is_file(path, leaf, timed,
                                                                                             place=place)):
            continue
        text = None if (Path(tree) / path).exists() else _written(workspace, path, leaf, performance, place, language,
                                                                  timed)
        if text is not None and len(found) < MAX_DRAFTS:
            found[path] = text
    return found


def _listed_files(answer, workspace, leaf, performance=False, place=None, language=None, timed=None):
    """The files a designer's ``answer`` for ``leaf`` lists, each as the harness reads it: {path: text},
    the content the answer gives for the path, else the file its session left there in its
    ``workspace`` (_written). The tests, the scenario files and, with ``performance`` (the session
    was asked for them), the performance files; the first listing of a path stands, as it does
    where the files are gated. A path with nothing to read is left out."""
    found = {}
    for key in ("tests", "scenarios", *(("performance",) if performance else ())):
        for test in answer.get(key) or ():
            text = test["content"] if "content" in test else _written(workspace, test["path"], leaf, key == "performance",
                                                                      place, language, timed)
            if text is not None:
                found.setdefault(test["path"], text)
    return found


def _kept_as_file(text):
    """Whether ``text`` can be put into a workspace as a file a session may list again without its
    content: text that can be written (an answer may hold a character no file can) and that is
    no larger than a file that is read back (_written)."""
    try:
        return text is not None and len(text.encode("utf-8")) <= MAX_CONTENT_BYTES
    except UnicodeError:
        return False


def _earlier_files(tree, leaf, refused, spoken, kinds, taken=(), named=None, place=None, language=None, timed=None):
    """The refused files of ``leaf``'s earlier answers that one session starts from: {path: text}.

    ``refused`` ({path: (when it was refused, its text)}) are the leaf's files as they were when
    they were last refused, ``spoken`` the paths the session's feedback speaks of, ``kinds`` the
    kinds of file it is asked for ("test", "scenario", "bench", "count": the beginning of a file's
    name). A file is one of them when its path is a file's of that kind directly in the leaf's own
    directory (_directory, under ``place`` where the leaf's files stand elsewhere than under
    DESIGNED_TESTS: the path its designer may return it at; never one outside the directory, whatever
    an answer wrote), nothing lies there in ``tree`` and no link is passed on the way (the
    workspace is a copy of the tree: nothing of the project is written over), and the path is
    not ``taken`` (an accepted file's, or a file another session has). At most MAX_TESTS, what one
    answer may list: the ones refused last first, and of those the first by path.

    ``named``: in a design of another ecosystem's files, the pattern of a test file's own name in the
    design's form (_test_file: ``<name>.test.ts``, in a design of Jest files ``<name>.test.js``). The
    files are then the test files so named, the one kind such a design asks for. Before, a file's
    kind was read by pytest's names in every design: a refused vitest or Jest file was never a file
    to start from, so its designer wrote it again from nothing, and a ``.py`` file an answer of
    such a design had listed was one, though its path is refused whatever it holds.

    ``language``: the compiled language the leaf is asked for files of, where it is of one (design_tests'
    ``compiled``): a file's path is then one of that language's files of the kinds "test" and "scenario",
    whatever ``named`` is. ``place``: where the leaf's designed files stand, where that is not
    DESIGNED_TESTS: a benchmark file of a generator that is not the native one (``timed``: its language)
    is one of the leaf's there (the generator's is_file), with "bench" among the ``kinds``."""
    if not kinds:
        return {}
    form = re.compile(re.escape(_directory(leaf, place)) + (
        "(?:" + "|".join(kinds) + r")_[a-z0-9_]+\.py" if named is None else "(?:" + named + ")"))
    def fits(path):
        # A benchmark file of a generator that is not the native one (``timed``: its language) by that
        # generator's names; a test or scenario file of a compiled language by that language's.
        if timed is not None and "bench" in kinds and benchmark_generators.of(timed).is_file(path, leaf, timed,
                                                                                             place=place):
            return True
        if language is not None:
            return any(_compiled_path(path, leaf, language, kind) for kind in kinds if kind in ("test", "scenario"))
        # (With ``named`` the form is a test file's: the one kind a design of another ecosystem's files asks for.)
        return (named is None or "test" in kinds) and form.fullmatch(path)
    usable = sorted((-when, path, text) for path, (when, text) in refused.items()
                    if path in spoken and path not in taken and fits(path)
                    and not os.path.lexists(Path(tree) / path) and not _traverses_symlink(tree, path))
    return {path: text for _, path, text in usable[:MAX_TESTS]}


def _bounded(config, deadline):
    """``config`` with its runs ending by ``deadline`` (epoch seconds); unchanged without one."""
    if deadline is None:
        return config
    return {**config, "run_timeout": max(1.0, min(config["run_timeout"], deadline - time.time()))}


def _own_modules(files):
    """The dotted names of the modules the source ``files`` are (graph_contract.module_name), for the
    files that lie where a module of that name is imported from: at the repository's top, or under
    a source root (graph_contract.SOURCE_ROOTS). A vendored copy, an example or a stub in some other
    directory is named like a module, but ``import`` would not find it there."""
    found = set()
    for path in files:
        name = graph_contract.module_name(path, files) if path.endswith(".py") else None
        spelled = {(name or "").replace(".", "/") + end for end in (".py", "/__init__.py")}
        if name and (path in spelled or path.split("/", 1)[0] in graph_contract.SOURCE_ROOTS
                     and path.split("/", 1)[-1] in spelled):
            found.add(name)
    return frozenset(found)


def _design_runner(kind, runner=None):
    """The test runner whose files a design writes, as every builder of a designer's or a reviewer's
    instructions takes it: ``runner`` (the form's, form_of) where the design gave one, else the default of
    the design's ecosystem ``kind`` (pytest for Python; for a builder that is called without one, as before
    an ecosystem had a second form)."""
    return runner or ecosystems.get(kind).designed_test["runner"]


# What stands, in the instructions of a compiled leaf's designer, where the instructions for a pytest file
# name the modules a file may not import and the calls it may not make: the language's own paragraph of
# what is refused says it (_language_refuses), in the words of the toolkit that refuses it. Each is an entry of
# the catalog, read as the texts a designer is told after its answer are (TOLD).
@_told
def _COMPILED_FORBIDDEN_IMPORTS():
    return prompts.text("test_designer.compiled.forbidden_imports")


@_told
def _COMPILED_FORBIDDEN_CALLS():
    return prompts.text("test_designer.compiled.forbidden_calls")


def _language_differs(language):
    """How a designed file of the compiled ``language`` is written: the first paragraph of what differs for
    the designer of such a leaf, one entry of the catalog a language."""
    if language == languages.CPP:
        return prompts.text("test_designer.cpp")
    if language == languages.RUST:
        return prompts.text("test_designer.rust")
    if language == languages.GO:
        return prompts.text("test_designer.go")
    raise ValueError("No instructions are written for a designer of " + str(language) + " files")


def _language_refuses(language):
    """What the harness refuses of a designed file of the compiled ``language`` before it runs it, in the
    words of the gate that refuses it (the toolkit's check_file, the table of languages for a file's name,
    and for a C++ file what its build refuses for the words of the verifier's header): one entry of the
    catalog a language. The designer of such files reads it as a paragraph of its own after
    how a file of its language is written (_language_differs), and the reviewer of those files after what it
    is told of compiled files (test_reviewer.compiled), in the same words: a rule of a gate that only the
    designer was told is one its reviewer could not hold a file to, nor know to be judged already."""
    if language == languages.CPP:
        return prompts.text("shared.test_refusals.cpp")
    if language == languages.RUST:
        return prompts.text("shared.test_refusals.rust")
    if language == languages.GO:
        return prompts.text("shared.test_refusals.go")
    raise ValueError("No list of what is refused is written for " + str(language) + " files")


def _designer_prompt(light_seconds, graph=False, owned=frozenset(), scenarios=False, migration=False, performance=None,
                     revision=False, earlier=False, declared=False, kind=ecosystems.PYTHON, runner=None, benchmarks=None):
    """``graph``: for a graph-contract manifest, that tests enter through the external contract.
    ``owned``: the project's own modules (the gate's, _refused_import); when one of them is named
    like a forbidden import, the list says that the project's own are not meant. ``scenarios``:
    where scenario files are offered, what one is and what the harness asks of it, after the
    instructions for tests. ``migration``: the leaf is given original tests to migrate, and how.
    ``performance``: the settings of a job with performance acceptance on, for a session that is
    asked for performance files: what they are, after the scenario files. No other prompt has it.
    ``revision``: the session only corrects the files of its leaf that a review vetoed (the
    payload's ``wanted`` is revision), and is told so last. No other prompt has it.
    ``earlier``: the session starts from refused files of its leaf's earlier answers (the
    payload's ``earlier_files``), and is told what to do with them. No other prompt has it.
    ``declared``: the job measures what the project itself declares (scope "declared"), so the
    session that is asked for performance files reads the instructions for benchmark files of
    claims, not those for the performance files of a leaf.
    ``kind``: the ecosystem of the design's files (designed_for). For another than Python the session reads
    the same instructions with the imports and calls a file of that ecosystem may not make
    (design_static_es), then what differs for such a file: how a file of the design's runner is named and
    what it takes (test_designer.vitest, or test_designer.jest), then what the harness refuses before a run
    and what holds while a file is loaded, which is the same for both runners (test_designer.node; for a
    graph-contract manifest also how its tests enter, test_designer.vitest.external_contract), and of what
    follows only what holds for any file: a design of such files offers no scenario, performance or
    migrated file.
    ``runner``: the test runner of the design's form (form_of; _design_runner), which _reviewer_prompt
    takes the same way: the one switch by which the two builders say what holds for the files of a runner.
    A design of Jest files was told what a vitest file is by every entry both sides read, and its
    reviewer was told nothing of Jest at all.
    ``benchmarks``: the language of the leaf's benchmark files where its generator is not the native one
    (design_tests' timed_in). A session of a design of vitest or Jest files that is asked for performance
    files (``performance``) of a leaf of ES modules reads what a benchmark file of one is, for the claims
    of the project (``declared``) or for the leaf, and how one is written under its test runner
    (es_benchmarks), after what differs for its test files. No other session of such a design reads
    anything of performance files, as before.
    ``kind`` may also be a compiled language (a name of languages.py with a compiled generator of test
    files: the session of a leaf of design_tests' ``compiled``). That session reads the same instructions
    with, in the place of the imports and calls a pytest file may not make, that its own language's
    paragraph of what is refused says them; then how a file of its language is written (_language_differs)
    and that paragraph, what the harness refuses of one before it runs it (_language_refuses, which the
    reviewer of the files reads too), what
    differs for every compiled language (test_designer.compiled: how a draft is built and run in the session, what
    the harness refuses, that a test is valid only when the knockout of its leaf's own source files ends
    one of its cases) and, where scenario files are offered, what a scenario file of such a language is
    (test_designer.compiled.scenarios, in the place of test_designer.scenarios); then only what holds for
    any file. It reads nothing of an external contract's names or of migration. A session that is asked
    for performance files (``performance``) reads what a benchmark file of a compiled language is, for
    the claims of the project (``declared``) or for the leaf, and how one of its language is written
    (_compiled_performance), after the scenario files.

    After the instructions for tests, for the files of either ecosystem: what _grounds joins, and for a
    graph-contract manifest what _contract_form does. The same two functions join them into the reviewer's
    instructions (_reviewer_prompt), so that a designer is told a ground before it writes: it used to meet a
    reviewer's grounds only after a veto, in test_designer.revision, and the reviewer of vitest files read
    nothing of what their designer was told. A session of a compiled language reads there the grounds of
    every design and those that hold for a file of a compiled language (shared.test_grounds,
    shared.test_grounds.compiled: _grounds), as the reviewer of its files does (_reviewer_prompt's
    ``language``)."""
    if languages.generator(kind, "test") == "compiled":
        return prompts.render("test_designer.prompt", light_seconds=light_seconds,
                              forbidden_imports=TOLD.COMPILED_FORBIDDEN_IMPORTS, forbidden_calls=TOLD.COMPILED_FORBIDDEN_CALLS,
                              external_contract="", max_gpus=str(MAX_DESIGNED_GPUS)) + (
            _grounds(kind)) + (
            "\n\n" + _language_differs(kind)) + (
            "\n\n" + _language_refuses(kind)) + (
            "\n\n" + prompts.text("test_designer.compiled")) + (
            "\n\n" + prompts.text("test_designer.compiled.scenarios") if scenarios else "") + (
            "\n\n" + benchmark_generators.of(kind).designer(kind, light_seconds, performance, declared)
            + _benchmark_rules(kind)
            if performance is not None else "") + (
            "\n\n" + prompts.text("test_designer.earlier") if earlier else "") + (
            "\n\n" + prompts.text("test_designer.revision") if revision else "")
    if kind != ecosystems.PYTHON:
        # The first paragraph of what differs, by the runner. What the harness refuses of Jest's own calls and
        # marks is said with the rest of what it refuses, to both runners' designers (test_designer.node and
        # the list of refused calls): the rules hold it in either file.
        named = {"vitest": lambda: prompts.text("test_designer.vitest"),
                 "jest": lambda: prompts.text("test_designer.jest")}
        return prompts.render("test_designer.prompt", light_seconds=light_seconds,
                              forbidden_imports=", ".join(design_static_es.FORBIDDEN_IMPORTS),
                              forbidden_calls=prompts.text("test_designer.vitest.forbidden_calls"), external_contract="",
                              max_gpus=str(MAX_DESIGNED_GPUS)) + (
            _grounds(kind, runner)) + (
            "\n\n" + named[_design_runner(kind, runner)]()) + (
            "\n\n" + prompts.text("test_designer.node")) + (
            "\n\n" + prompts.text("test_designer.vitest.external_contract") + _contract_form(kind, runner)
            if graph else "") + (
            "\n\n" + benchmark_generators.of(benchmarks).designer(benchmarks, light_seconds, performance, declared, runner)
            + _benchmark_rules(benchmarks)
            if performance is not None and benchmarks == languages.NODE else "") + (
            "\n\n" + prompts.text("test_designer.earlier") if earlier else "") + (
            "\n\n" + prompts.text("test_designer.revision") if revision else "")
    excepted = sorted((name for name in owned if _refused_import(name)), key=lambda name: (len(name), name))
    return prompts.render("test_designer.prompt",
                         light_seconds=light_seconds, forbidden_imports=", ".join(FORBIDDEN_IMPORTS) + (
                             " (the modules of this project itself, such as " + excepted[0] + ", are not meant)"
                             if excepted else ""),
                         forbidden_calls=prompts.text("test_designer.forbidden_calls"), max_gpus=str(MAX_DESIGNED_GPUS),
                         external_contract=" " + prompts.text("test_designer.external_contract") if graph else "") + (
        _grounds(kind)) + (
        "\n\n" + prompts.render("test_designer.scenarios", max_tests=str(MAX_TESTS),
                                max_scenario_functions=str(design_static.MAX_SCENARIO_FUNCTIONS)) if scenarios else "") + (
        "\n\n" + (prompts.render("test_designer.performance.declared",
                                 tolerance_percent="%g" % performance["tolerance_percent"],
                                 min_seconds="%g" % kernel.MIN_CALL_SECONDS, max_seconds="%g" % kernel.MAX_CALL_SECONDS,
                                 max_cases=str(kernel.MAX_CASES), max_files=str(kernel.MAX_FILES),
                                 light_seconds="%g" % light_seconds, max_tests=str(MAX_TESTS),
                                 max_benchmarks=str(performance.get("max_benchmarks", kernel.MAX_BENCHMARKS)))
                  if declared else
                  prompts.render("test_designer.performance", tolerance_percent="%g" % performance["tolerance_percent"],
                                 min_seconds="%g" % kernel.MIN_CALL_SECONDS, max_seconds="%g" % kernel.MAX_CALL_SECONDS,
                                 max_cases=str(kernel.MAX_CASES), max_files=str(kernel.MAX_FILES),
                                 light_seconds="%g" % light_seconds, max_tests=str(MAX_TESTS)))
        + _benchmark_rules()
        if performance is not None else "") + (
        "\n\n" + prompts.text("test_designer.migration") if migration else "") + (
        "\n\n" + prompts.text("test_designer.earlier") if earlier else "") + (
        "\n\n" + prompts.text("test_designer.revision") if revision else "")


def _through_extension(tree, plan, policy, prepared, functionless, commands):
    """leaf -> the names of the built extension modules that a trial knocks ``leaf`` out through, for the
    leaves of ``functionless`` (the ones with no Python function to replace) whose own files are built
    into an extension module of a Python package in ``tree`` (extension_knockout.candidates: by the
    module's name beside the leaf's source, else by the baseline's record of what a preparation built).
    ``commands``: leaf -> the command for one designed test file of it, for the leaves whose sessions
    write pytest files. {} where the policy does not turn that knockout on; and a leaf whose command
    is no Python interpreter that loads a startup file is none of these: its files are never run with
    that knockout (extension_knockout.loads_startup), and its designer is told what it was told
    without it. The candidates are read as a trial's matrix reads them: in the same tree, with the
    files its knockouts rewrite, and with the import roots of the commands its files run with. Where
    a module then does not load in a check's interpreter the file is judged as it is without this
    knockout, which the designer is told too."""
    asked = {leaf: command for leaf, command in commands.items()
             if command is not None and extension_knockout.loads_startup(command)}
    if not policy.get(extension_knockout.POLICY, extension_knockout.DEFAULT) or not asked:
        return {}
    from .leaf_test_validity import _without_compiled, knockout_sources
    rewritten = {leaf: _without_compiled(files)
                 for leaf, files in knockout_sources(plan, tree, node=True, compiled=True).items()}
    found = extension_knockout.candidates(tree, plan, asked, withheld(plan, prepared), own_sources(plan), rewritten)
    return {leaf: [item["module"] for item in entry["items"]]
            for leaf, entry in found.items() if entry["items"] and leaf in functionless and leaf in asked}


def _edition_told(payload):
    """What a designer reads after its instructions where its ``payload`` names what the job's edition
    leaves out or keeps of the original, in a design of either ecosystem: for ``left_out_capabilities``
    what that field means for a test (test_designer.edition), for ``kept_files`` what that one means
    (test_designer.edition.kept), each only with its field: a sentence on a run without the left-out
    capabilities is true of no job that leaves none out. "" for a payload with neither.

    One more field is said here, after those: a payload whose ``knockout`` is extension (its leaf is
    knocked out through a built extension module) is followed by what that knockout replaces
    (_extension_told), which no other session's instructions hold."""
    return ("\n\n" + prompts.text("test_designer.edition") if "left_out_capabilities" in payload else "") + (
        "\n\n" + prompts.text("test_designer.edition.kept") if "kept_files" in payload else "") + (
        _extension_told(payload.get("knockout") == "extension"))


def _extension_told(told):
    """What a session reads after its instructions where a leaf is knocked out through a built extension
    module (shared.knockout.extension: what that knockout replaces and what it shows): the designer of
    such a leaf, whose payload says ``knockout`` extension (_edition_told), and the review of a file
    that failed there, whose entry says it (_review). Both from the one entry; "" for every other
    session."""
    return "\n\n" + prompts.text("shared.knockout.extension") if told else ""


def _benchmark_files_told(timed, leaf, asks, accepted, named=False):
    """What a designer that is not asked for performance files reads after its instructions where its
    ``leaf`` has a benchmark file or may get one in this round (test_designer.benchmark_files; for a leaf
    whose benchmark files are ES modules test_designer.benchmark_files.node): that no
    file of its answer may import from one. ``timed``: the session is asked for performance files, and
    reads the rule in those instructions; ``asks``: the leaves whose first session of this round is asked
    for them; ``accepted``: the files accepted so far; ``named``: the leaf's benchmark files are ES modules
    (design_tests' es_timed). "" for every other session, so that a job without such files reads no word
    of them.

    The gate holds the test and scenario files of EVERY session of a leaf against the leaf's benchmark
    files, the accepted ones and those its answer of the round offers (_borrowed). The rule was told
    only where performance files are asked for: a further batch of the leaf's original tests, and a
    session of a later round once the leaf is asked for none, wrote beside a benchmark file without
    it, and a file that took a helper from that file was refused for a rule its designer never read.

    A leaf whose benchmark files are ES modules (``named``) is held otherwise, and told as it is held: the
    gate knows such a file by its name alone (es_benchmarks.borrowed: bench_<name>.timed.ts or .js, with
    or without the suffix an import may leave out) and holds every test file of every session of the leaf
    to the rule, in every round, whether a benchmark file is there or not. So every session of such a leaf
    that is not asked for performance files reads the rule. Told as a pytest leaf is, such a session read
    nothing of it in a round after its leaf's designer had declined to measure the leaf, and in a round
    that asks the leaf for no performance file before one of it is accepted, while its files were held to it.
    It reads the rule in a paragraph of its own (test_designer.benchmark_files.node), which says what that
    gate takes for a benchmark file: any file of the name, wherever it stands and whether or not it is
    there. The paragraph of a pytest leaf says the reverse of that (a file of the payload's directory whose
    name begins with bench_), gives as its reason a file that may lie in the workspace or be written in the
    round, which a session of a leaf that declined cannot meet, and names scenario files, which such a
    leaf is never offered.

    Not for a leaf of a compiled language, which design_tests does not ask this of: no gate holds a test
    or scenario file of such a leaf against its benchmark files (_compiled_reasons gives no such code), so
    the entry's "is refused before it runs" would be said of a refusal that nothing makes."""
    holds = named or leaf in asks or any(
        test.get("performance") == "time" and test["capability"] == leaf for test in accepted)
    if timed or not holds:
        return ""
    return "\n\n" + (prompts.text("test_designer.benchmark_files.node") if named
                     else prompts.text("test_designer.benchmark_files"))


def _benchmark_rules(language=None):
    """What the designer of a benchmark file of ``language`` (None: a Python file) and the reviewer of such a
    file both read of the rules its judges hold, each paragraph after an empty line and after the side's own
    paragraphs on such a file (the entries shared.test_performance.*). For a C or C++ file: the margin from
    which a workload is a criterion (cpp_margin); for a Rust file: which functions a slowdown leaves
    (rust_macros). For a file of every language: the limits that end a run of the file and a program of its
    build (run_limits). And for a file of another language than Python: the comment above a workload that
    holds its sentence, where each language's reader takes it from, and what a ``claim: <id>`` line in it
    does (sentence).

    One function for both builders, as _grounds is. Each of these rules reached the two sides from two
    entries in two wordings, or the designer alone: the reviewer of a compiled file was told another place
    for the comment than its designer and nothing of the claim line, so it could veto a file written as
    told; a reviewer read nothing of the limits that make a designer keep a workload's threads few. Each
    builder joins it under its own condition for the paragraphs before it: a session that is asked for
    such files, a review that holds one."""
    limits = "\n\n" + prompts.render("shared.test_performance.run_limits",
                                     max_step_tasks=str(int(core.WATCH_SHARE * core.LIMITS["processes"])))
    if language is None:
        return limits
    own = ("\n\n" + prompts.render("shared.test_performance.cpp_margin", slowed_build_percent="%g" % kernel.SLOWED_BUILD_PERCENT)
           if language == languages.CPP else
           "\n\n" + prompts.text("shared.test_performance.rust_macros") if language == languages.RUST else "")
    return own + limits + "\n\n" + prompts.render("shared.test_performance.sentence",
                                                  max_description=str(MAX_MEASURED_DESCRIPTION))


def _grounds(kind, runner=None):
    """What both the designer and the reviewer of a design's files read after their own instructions,
    each paragraph after an empty line: the grounds on which a designed test is refused
    (shared.test_grounds: for every design, and nothing of one language in it), then what those grounds
    name in the files of the design's ecosystem ``kind``. For a Node project's files that is two
    paragraphs: what holds for the test files of either runner, for the one who writes them and the one
    who reviews them (shared.test_grounds.node), then what the files of the design's ``runner`` are and
    what only they have (the runner's own entry: _design_runner). One function for both builders: a
    paragraph that one of the two sides reads and the other does not is how the two came to judge by
    different rules. A runner whose files are designed and that has no entry here ends the builder: its
    two sides would read another runner's words.
    ``kind`` may also be a compiled language (a name of languages.py whose designed test files the compiled
    toolkit builds: _designer_prompt's ``kind``, _reviewer_prompt's ``language``). The second paragraph is
    then the grounds that hold for a file of every such language and that no gate checks
    (shared.test_grounds.compiled: what a file reaches of the project, which files a case reads, the
    verifier's own places and every way to them, with the one thing a gate does read of them, their names
    in a file's text; what a case may follow). The designer of such files was
    told them in words of its own and their reviewer in others, and two of the ways to the verifier's
    places the reviewer alone had read."""
    if languages.generator(kind, "test") == "compiled":
        return "\n\n" + prompts.text("shared.test_grounds") + "\n\n" + prompts.text("shared.test_grounds.compiled")
    if kind == ecosystems.PYTHON:
        return "\n\n" + prompts.text("shared.test_grounds") + "\n\n" + prompts.text("shared.test_grounds.pytest")
    files = {"vitest": lambda: prompts.text("shared.test_grounds.vitest"),
             "jest": lambda: prompts.text("shared.test_grounds.jest")}
    return "\n\n" + prompts.text("shared.test_grounds") + "\n\n" + prompts.text("shared.test_grounds.node") + (
        "\n\n" + files[_design_runner(kind, runner)]())


def _ground_words(kind, scenarios=False, migration=False, performance=False, earlier=False):
    """The words of GROUNDS that a reviewer of these files is given to name the ground of a veto with, in
    their order: the ones whose ground its instructions state for its files. A docstring is a ground for
    pytest files; what follows the clock or a random number is one for a scenario file, for the test
    files of a vitest design and for the files of a compiled language (``kind`` is then that language,
    whatever the one command's ecosystem is: shared.test_grounds.compiled states the ground for a test
    file too), and for no other test file of a pytest design; the comparison with an
    original test, what a performance file is held to and a reason of an earlier review are grounds
    where the review has such a file (_reviewer_prompt's switches). A word in the list of a review whose
    instructions state no such ground would be a ground the reviewer alone was told."""
    stated = {"docstring": kind == ecosystems.PYTHON, "not_deterministic": scenarios or kind != ecosystems.PYTHON,
              "original_test": migration, "performance": performance, "earlier_reason": earlier}
    return [word for word in GROUNDS if stated.get(word, True)]


def _contract_form(kind, runner=None):
    """For a graph-contract manifest, after what a role is told of the external contract: how the
    contract's list and its entries read for the files of the design's ecosystem ``kind``, where that
    differs from what the role's own paragraph says (a Node project's test files:
    shared.test_contract.node), and for the files of the design's ``runner`` what only they have (Jest
    files: how a file that loads with require takes a listed export, shared.test_contract.jest).
    Read by the designer, by the reviewer of its files and by the reviewer of the tests it left out."""
    if kind == ecosystems.PYTHON:
        return ""
    return "\n\n" + prompts.text("shared.test_contract.node") + (
        "\n\n" + prompts.text("shared.test_contract.jest") if _design_runner(kind, runner) == "jest" else "")


def _compiled_performance(language, light_seconds, performance, declared=False):
    """What a designer of the compiled ``language`` reads of benchmark files, in a session that is asked
    for them: what they are for (the claims of the project where the job measures what it declares, else
    the leaf), what every such file is held to, then how one of that language is written."""
    if language == languages.CPP:
        written = prompts.text("test_designer.performance.cpp")
    elif language == languages.RUST:
        written = prompts.text("test_designer.performance.rust")
    elif language == languages.GO:
        written = prompts.text("test_designer.performance.go")
    else:
        raise ValueError("No instructions are written for a designer of " + str(language) + " benchmark files")
    wanted = (prompts.render("test_designer.performance.declared.compiled",
                             max_benchmarks=str(performance.get("max_benchmarks", kernel.MAX_BENCHMARKS)))
              if declared else prompts.text("test_designer.performance.compiled"))
    from . import benchmark_generators
    rules = prompts.render("test_designer.performance.compiled.rules",
                           # The allowed difference that holds for a file of this language: the owner's, and never
                           # under the floor of a file whose arms are builds.
                           tolerance_percent="%g" % benchmark_generators.of(language).tolerance(performance),
                           min_seconds="%g" % kernel.MIN_CALL_SECONDS, max_seconds="%g" % kernel.MAX_CALL_SECONDS,
                           max_cases=str(kernel.MAX_CASES), max_files=str(kernel.MAX_FILES),
                           light_seconds="%g" % light_seconds)
    return wanted + "\n\n" + rules + "\n\n" + written


def _contract_reasons(content, project, external, modules=None, programs=()):
    """Why a test of a job on a graph-contract manifest does not enter through the external contract:
    the project names it uses that the contract does not cover (graph_contract.outside). A program
    of the contract may be run by its module name."""
    used = graph_contract.uses(content, project, strict=True, modules=modules)
    beyond = [name for name in graph_contract.outside(used or (), external) if name not in set(programs)]
    return ["outside_external_contract", "not in the external contract: " + ", ".join(beyond[:10])] if beyond else []


def _es_contract_reasons(test, files, external, root=None):
    """_contract_reasons for a vitest file: the exports it takes from the project's files (``files``: the plan's
    source) that the external contract does not fix (design_static_es.uses, outside), under the same code.
    ``root``: the tree the file is designed for, whose own files say what the project's name and its aliases
    lead to."""
    fixed, known = set(external), set(files)
    # A whole module, or its default, is what the contract fixes where it fixes the module itself (``path:=``:
    # a CommonJS file whose module.exports is one value). An export of a file no entry can name
    # (graph_contract.es_entry: white space or a colon in its path) is fixed in words alone, so no list could
    # hold it: the gate has nothing to hold such an import to, and the reviewer reads it against the words.
    # An import of a JavaScript file with a declaration file beside it is read as the declaration's
    # (es_modules.resolve): the export is the JavaScript file's, as the contract names it (es_modules.declared_by).
    # What names no file of the plan's source (a pattern of files, an absolute path, a name that leads nowhere:
    # design_static_es.uses says each in words) is no ``path:export`` and stays as it is said: it is never
    # among what the contract fixes, so it is refused with its reason.
    # What a require takes by name of a file the contract fixes whole is a member of that one value, so the
    # require is read as the whole module there, as it was before a require was read for its names: taken
    # apart (const { add } = require(path)), such a file was refused, and kept whole it passed.
    used = []
    for name in design_static_es.uses(test["content"], test["path"], files, root,
                                      {name[:-2] for name in fixed if name.endswith(":=")}) or ():
        path, _, export = name.rpartition(":")
        used.append((es_modules.declared_by(path, files) or path) + ":" + export if path in known else name)

    def held(name):
        path, _, export = name.rpartition(":")
        if path not in known:
            return True
        return not (export in ("*", "default") and path + ":=" in fixed) and graph_contract.es_entry(path, "x") is not None
    beyond = [name for name in design_static_es.outside(used, external) if held(name)]
    return ["outside_external_contract", "not in the external contract: " + ", ".join(beyond[:10])] if beyond else []


def _reviewer_prompt(scenarios=False, migration=False, graph=False, performance=False, declared=False, earlier=False,
                     kind=ecosystems.PYTHON, runner=None, language=None, benchmarks=None):
    """``scenarios``: a scenario file is among the files, so the reviewer is told what one is.
    ``migration``: a file stands for original tests, so the reviewer is told to compare them.
    ``graph``: for a graph-contract manifest, that the names of the external contract, listed in
    a file of its workspace, are public interface whatever the original says of them.
    ``performance``: a performance file is among the files, so the reviewer is told what it is held to.
    ``declared``: that file measures claims of the project (scope "declared"), so the reviewer is
    told to judge it against its claims, not as a leaf's performance file.
    ``earlier``: a file answers a veto of the review before this one (its entry's
    ``earlier_vetoes``), so the reviewer is told what those reasons are for, last; for a design of
    a Node project's test files also what ``unchanged`` names in such a file (cases: _unchanged_cases).
    ``kind``, ``runner``: the ecosystem of the design's files (designed_for) and the test runner of
    its form (form_of), each as _designer_prompt takes it. After the
    reviewer's own instructions comes the list of words it may name the ground of a veto with
    (_ground_words), then what _grounds joins, which the designer of the files read before it wrote
    them, and after the paragraph on the external contract what _contract_form does.
    ``language``: the files are of a compiled language (_review gives such files a review of their
    own), so the reviewer is told how such a file is read and what its knockout showed, and after that
    what the harness refused of a file of that language before it ran it, in the words its designer read
    (_language_refuses). In the place of
    what _grounds joins for the files of ``kind`` it reads what _grounds joins for that language (the
    grounds of every design and those of a file of a compiled language, which the designer of such files
    read before it wrote them: _designer_prompt), its list of words is that language's, whatever the one
    command's ecosystem is (_ground_words), and it reads nothing of what ``unchanged`` names in a Node
    project's file: after a veto it reads, behind the paragraph of every such review (a function the list
    does not name counts as changed), that the list names nothing in a file of such a language, test,
    scenario or benchmark file (test_reviewer.compiled.earlier; _unchanged reads no case of one).
    ``benchmarks``: a benchmark file of ES modules is among the files of the one command's design (its
    language: _review), so the reviewer is told how such a file is read (its generator's paragraph)."""
    contract = "\n\n" + prompts.text("test_reviewer.external_contract") + _contract_form(kind, runner) if graph else ""
    words = ", ".join(_ground_words(language or kind, scenarios, migration, performance, earlier))
    grounds = _grounds(language or kind, runner)
    return prompts.text("test_reviewer.prompt") + "\n\n" + prompts.render("test_reviewer.ground", words=words) + (
        grounds) + contract + (
        "\n\n" + prompts.text("test_reviewer.scenarios") if scenarios else "") + (
        "\n\n" + prompts.text("test_reviewer.performance.declared") if performance and declared
        else "\n\n" + prompts.text("test_reviewer.performance") if performance else "") + (
        # (A performance file that names no other language is a Python file.)
        _benchmark_rules() if performance and not language and not benchmarks else "") + (
        "\n\n" + benchmark_generators.of(language).reviewer(language) + _benchmark_rules(language)
        if performance and language and benchmark_generators.of(language).reviewer(language) else "") + (
        "\n\n" + benchmark_generators.of(benchmarks).reviewer(benchmarks) + _benchmark_rules(benchmarks)
        if performance and benchmarks and not language and benchmark_generators.of(benchmarks).reviewer(benchmarks) else "") + (
        "\n\n" + prompts.text("test_reviewer.migration") if migration else "") + (
        "\n\n" + prompts.text("test_reviewer.compiled") + "\n\n" + _language_refuses(language) if language else "") + (
        "\n\n" + prompts.text("test_reviewer.earlier") if earlier else "") + (
        "\n\n" + prompts.text("test_reviewer.compiled.earlier") if earlier and language
        else "\n\n" + prompts.text("test_reviewer.node.earlier") if earlier and kind != ecosystems.PYTHON else "")


def _exclusion_reviewer_prompt(graph=False, kind=ecosystems.PYTHON, runner=None):
    """What the reviewer of the original tests a designer left out whole is told (_review_exclusions).
    ``graph``: for a graph-contract manifest, that what the names of the external contract show is the
    behavior a user can observe, whatever the original says of them; the last paragraph, on the
    verdicts, stays last. ``kind``, ``runner``: the ecosystem of the design's files and the test runner
    of its form, as _reviewer_prompt takes them: with a contract, how its list reads for those files
    (_contract_form)."""
    paragraphs = prompts.text("test_reviewer.exclusions").split("\n\n")
    contract = [prompts.text("test_reviewer.exclusions.external_contract") + _contract_form(kind, runner)] if graph else []
    return "\n\n".join([*paragraphs[:-1], *contract, paragraphs[-1]])


def _reason(text):
    """A reason an answer gave for an original test, on one line and at most MAX_REASON characters."""
    return " ".join(text.split())[:MAX_REASON]


def _standing_for(test, offered):
    """``test`` with the original tests it says it stands for (``migrates``), each once and only those
    its leaf's designer was given (``offered``); without the key when it names none of them."""
    named = [key for key in dict.fromkeys(test.get("migrates") or ()) if key in offered]
    return {**{key: value for key, value in test.items() if key != "migrates"}, **({"migrates": named} if named else {})}


def _with_payload(prompt, payload):
    """The JSON payload is the prompt's last line."""
    return prompt + "\n" + json.dumps(payload, ensure_ascii=False)


class _Turns:
    """Who has the design's tree: sessions copy it, any number at once (``copying``, which gives None, or the
    copy of the tree that is kept for them: that one is copied without a turn), and what settles a round's
    files changes it, alone (``changing``: it checks commits out and tries files there). A round's sessions all
    start before anything of the round is settled where each has a worker; a session that starts later (to
    finish the files of one that ended without its answer, or when a worker is free where the round has more
    sessions than workers) copies the copy of the tree that is kept for the round (keep: made when the round's
    first settling is due, unless that is its last or the time rounds start in is over), so no session of a
    round waits for a settling. Only where that copy cannot be made (no room) does such a session wait for the
    tree to stand still, and then for one settling at most: the next one begins when the sessions that waited
    have their copies (a settling takes the time of a trial, a copy that of a copy; before, a wave that was due
    when a settling ended was settled before a session that waited could copy the tree, and the session waited
    for that one too)."""

    def __init__(self):
        self._held, self._copies, self._changes, self._waiting = threading.Condition(), 0, False, 0
        self.left = False  # the design is being left: no session copies the tree any more (leave)
        self.source = None  # a copy of the tree as the round found it, where one is kept (keep): sessions copy that

    def leave(self):
        with self._held:
            self.left = True

    def keep(self, tree, place):
        """Keep a copy of ``tree`` at ``place`` (as a session's copy of it is made: _run) for the sessions that
        ask for theirs from here on. Called while the tree is what the round found, before the round's first
        settling: such a session then waits for no settling. Where the copy cannot be made (no room), none is
        kept, and the sessions wait for the tree as they do without one. What an earlier copy left at the
        place is removed first, and so is what this one wrote when it is left unfinished, whatever ended it."""
        from . import compiled as toolkits
        _emptied(place)
        try:
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(tree, place, symlinks=True,
                            ignore=shutil.ignore_patterns(".git", ".nanolize", toolkits.RUNTIME))
        except BaseException as error:
            _emptied(place)
            if isinstance(error, OSError):
                return
            raise  # a stop of the worker, an interrupt
        with self._held:
            self.source = place
            self._held.notify_all()

    def drop(self):
        """The round is over: no session copies the kept tree any more, and it is removed."""
        with self._held:
            place, self.source = self.source, None
        if place is not None:
            _emptied(place)

    @contextlib.contextmanager
    def copying(self):
        with self._held:
            self._waiting += 1
            try:
                while self._changes and self.source is None:
                    self._held.wait()
            finally:
                self._waiting -= 1
                self._held.notify_all()
            source = self.source  # the kept copy, which no settling changes: nothing to wait for, nothing to hold
            if source is None:
                self._copies += 1
        try:
            yield source
        finally:
            if source is None:
                with self._held:
                    self._copies -= 1
                    self._held.notify_all()

    @contextlib.contextmanager
    def changing(self):
        with self._held:
            while self._copies or self._waiting:
                self._held.wait()
            self._changes = True
        try:
            yield
        finally:
            with self._held:
                self._changes = False
                self._held.notify_all()


def _emptied(place):
    """Remove the directory ``place`` with all it holds, also where a directory in it is closed to the account
    (a copy of a tree keeps the modes, and the directories of a Go module cache are read-only): what cannot be
    removed as it is is opened up first. A link or a file at the place is removed as what it is. Nothing is said
    where something stays all the same."""
    if not os.path.lexists(place):
        return
    if os.path.islink(place) or not os.path.isdir(place):
        # A link or a file lies there: it goes, and nothing behind a link is opened up or removed.
        try:
            os.unlink(place)
        except OSError:
            pass
        return
    try:
        shutil.rmtree(place)
    except OSError:
        try:
            core._open_up(place)
        except OSError:
            pass
        shutil.rmtree(place, ignore_errors=True)


def _run(role, tree, prompt, payload, schema, directory, config, files=None, turns=None, again=None, began=None):
    """One fresh runner in its own copy of the tree, with ``files`` ({path in the copy: text}) added to it.
    ``turns`` (_Turns): the copy is made of the copy of the tree that is kept for the session's round, or, where
    none is kept, while nothing changes the tree. A session may wait long for that (a settling tries files in
    the tree; only where the round's copy could not be made), and what it is told of its time, and the time it
    gets, were made before: ``again`` then gives the payload and the configuration as they are once the tree
    stands still (asked of every session, when it starts), or None when
    no session is to start any more, and the receipt says ``design_deadline`` as that of a session which waited
    for a worker until the time rounds start in was over. So it says where the design is being left (the
    settling the session waited for did not end: ``turns.left``). ``began`` (what names the content of the tree
    as the session's round found it, design_sessions._tree, and a callable that gives the designed files
    accepted since): the tree holds the files that waves of the round accepted before this session started,
    and the session is one of that round. Its copy is the tree as the round found it: the copy that is kept
    of it where there is one (_Turns.keep), else the tree without those files. Its key names that content: a
    session reads what it reads without waves, whichever waves were settled before it started, and a call
    that is taken again finds its key whichever way the waves fall there.

    In a design call of a job (design_sessions.of: none for a design outside a job, whose sessions
    run as they always did) the session first gets its key, one digest of everything it reads,
    written beside it. Where an earlier call of the job's design step that did not end completed
    a session of that key, no runner is started: that session's answer, and for a designer the
    files it left in its leaf's directory, are taken over (design_sessions.Call.take). The
    receipt then says ``taken_over``, and the workspace holds those files and nothing else."""
    call = design_sessions.of(directory)
    with turns.copying() if turns is not None else contextlib.nullcontext() as kept:
        if turns is not None and turns.left:
            return {"status": "design_deadline"}
        if again is not None:
            request = again()
            if request is None:
                return {"status": "design_deadline"}
            payload, config = request
        if call is not None:
            taken = call.take(call.key(role, tree, prompt, payload, schema, files, config,
                                       **({"content": began[0]} if began is not None else {})),
                              directory, role, payload, config)
            if taken is not None:
                return taken
        workspace = directory / "workspace"
        # Nor what the compiled toolkit built in the tree (a probe's and a trial's builds: a build directory
        # that was copied holds the paths of the tree it was made in, and a session builds its own).
        from . import compiled as toolkits
        if kept is not None:
            shutil.copytree(kept, workspace, symlinks=True)
        else:
            shutil.copytree(tree, workspace, symlinks=True,
                            ignore=shutil.ignore_patterns(".git", ".nanolize", toolkits.RUNTIME))
        # The tree as the session's round found it: without the files accepted since, each with the directories
        # it leaves empty (the kept copy was made before any was).
        for path in (began[1]() if began is not None and kept is None else ()):
            place = workspace / path
            place.unlink(missing_ok=True)
            for folder in place.parents:
                if folder == workspace or any(folder.iterdir()):
                    break
                folder.rmdir()
        for name, text in (files or {}).items():
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (workspace / name).write_text(text, encoding="utf-8")
    return effort_runner.run_agent(role, workspace, _with_payload(prompt, payload),
                                   schema, directory / "runner", config=config)


def _save(directory, report, manifest):
    report.update(manifest_path=str(directory / "manifest.json"), report_path=str(directory / "report.json"))
    for name, value in (("manifest.json", manifest), ("report.json", report)):
        effort_runner._private_text(directory / name, json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    return {**report, "manifest": manifest}


def _template(value):
    """The owner's check for one designed test file, validated as a check is: argv with {test_file}
    and the JUnit path, and optionally env, timeout, inputs and runtime (the audit of where the
    project's modules are imported from, verification's ``runtime``: a designed check is run with
    it and reports it like the retained check it was taken from)."""
    if not isinstance(value, dict) or "argv" not in value or set(value) - {"argv", "env", "timeout", "inputs", "runtime"}:
        raise ValueError("test_template needs argv and may set env, timeout, inputs and runtime")
    argv = value["argv"]
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv) or not any(
            "{test_file}" in item for item in argv) or not any(core.JUNIT_PATH in item for item in argv):
        raise ValueError("test_template argv must contain {test_file} and " + core.JUNIT_PATH)
    core._checks([{**value, "name": "template", "argv": [item.replace("{test_file}", "t.py") for item in argv]}])
    return copy.deepcopy(value)


def _gpu_reasons(test, available, most=MAX_DESIGNED_GPUS):
    """Why a test or scenario file whose entry of the answer asks for GPUs (``gpus``) is refused before
    it runs: the number is none a designed file may ask for (0 to MAX_DESIGNED_GPUS), or no GPU can
    be had where the design's files run (``available``; GPU_NOT_OFFERED), or fewer than the file
    asks for (``most``: how many can be had; the same code, with that number). [] for a file that
    asks for none."""
    wanted = test.get("gpus") or 0
    if not 0 <= wanted <= MAX_DESIGNED_GPUS:
        return ["invalid_gpus", prompts.render("test_designer.feedback.answer.invalid_gpus",
                                               most="%d" % MAX_DESIGNED_GPUS)]
    if wanted and available and wanted > most:
        return [TOLD.GPU_NOT_OFFERED[0], TOLD.GPU_FEWER % (wanted, most)]
    return list(TOLD.GPU_NOT_OFFERED) if wanted and not available else []


def _check(template, leaf, test, suffix):
    return {**copy.deepcopy(template), "name": "contract-" + _slug(leaf) + "-" + suffix,
            "argv": [item.replace("{test_file}", test["path"]) for item in template["argv"]],
            "inputs": sorted({*template.get("inputs", []), test["path"]}), "test_nodes": [test["path"]],
            "role": "contract", "compare": "exit", "capabilities": [leaf],
            # The GPUs its designer says the file needs: every run of the check asks for them.
            **({"gpus": test["gpus"]} if test.get("gpus") else {}),
            **({"features": list(dict.fromkeys(test["features"]))} if test["features"] else {}),
            **({"knowledge_ids": list(dict.fromkeys(test["knowledge_ids"]))} if test["knowledge_ids"] else {})}


def _contracts(manifest, leaf):
    return [item for item in manifest.get("knowledge", {}).get("contracts", [])
            if item["kind"] != "unknown" and (not item["capabilities"] or leaf in item["capabilities"])]


def _slug(identity):
    slug = re.sub(r"[^a-z0-9_]", "_", identity.lower())
    return slug if slug == identity else slug + "_" + hashlib.sha256(identity.encode()).hexdigest()[:8]


def _directory(leaf, place=None):
    """Where the designed files of ``leaf`` are written: its own directory under DESIGNED_TESTS, or under
    the ``place`` its design found for it (places) where the project's test runner collects no file there."""
    return (place or DESIGNED_TESTS) + _slug(leaf) + "/"


# The test runners that take the patterns of their test files from a configuration alone: no word of a command
# tells one of them where a test file may lie, so a designed file runs only where the project's own
# configuration collects it. (Jest takes the directory and the pattern from the command: JEST_MATCH.)
PLACED_BY_CONFIGURATION = ("vitest",)
MAX_PLACES = 3  # the places beside DESIGNED_TESTS that are tried for one leaf, each with one run of the runner


def places(plan, leaf, tree, kind):
    """Where the designed files of ``leaf`` may stand other than under DESIGNED_TESTS, in the order they
    are tried, MAX_PLACES at most: a directory named DESIGNED_DIRECTORY (``nanolize_contracts/``)

    1. beside each test file that a retained check of the leaf names (a word of its command, an input, a
       test node), and in each directory of tests its command names, in the plan's order of the checks and
       each check's own order: where the project's own tests of this leaf lie, its configuration collects;
    2. beside the leaf's own source files of the ecosystem ``kind``, in the plan's order of its files: a
       project that keeps its tests beside the source collects there, also for a leaf without a check;
    3. beside the test files and in the directories of tests that the plan's other retained checks name.

    A directory of tests that a command names is read of a command that starts a test runner of the
    ecosystem's designed files alone, behind the runner's own file, and is a directory of the tree in
    which a test file of the ecosystem lies (_holds_test): the runner's own word (``run``) and the
    value of an option are words of such a command too, and a directory that happens to be named
    like one of them is no place.

    A place is a directory of ``tree`` that lies in it (no path outside, none under a dependency
    directory, none through a link) with the name appended; DESIGNED_TESTS itself is none of them. And
    the directory of that name is the design's own: where the tree holds one already, it is a place
    only while it holds nothing but designed files of ``plan`` (leaf_assignment.designed_files: what an
    earlier design of the job put there). A repository's own directory of the name is never written
    into. Which of the places the runner collects is not read here: a run decides (_uncollected)."""
    from .leaf_assignment import designed_files
    retained = [check for check in plan["checks"]["retained"] if isinstance(check, dict)]
    node = next((node for node in plan["capabilities"] if node["id"] == leaf), {})
    own = [check for check in retained if leaf in (check.get("capabilities") or ())]
    lent = set(ecosystems.get(kind).dependency_directories)
    sealed = designed_files(plan)
    forms = [form for form in ecosystems.forms(kind)]

    def beside(directory):
        parts = PurePosixPath(directory).parts
        if any(part in ("..", DESIGNED_DIRECTORY) or part in lent for part in parts) or os.path.isabs(directory):
            return None
        here = "/".join(parts)
        if not os.path.isdir(os.path.join(tree, *parts)) or _traverses_symlink(tree, here or "."):
            return None
        place = (here + "/" if here else "") + DESIGNED_DIRECTORY + "/"
        return place if _own_place(tree, place, sealed) else None

    def told(argv):
        """The words of a command behind the file of the test runner it starts (the runner of a form of
        designed files of this ecosystem), without the words the form's own command has there; none for
        a command that starts no such runner."""
        for form in forms:
            at = _runner(argv, kind, form)
            if at is not None:
                entry = form["argv"].index(next(word for word in form["argv"][1:] if not word.startswith("-")))
                return [word for word in argv[at[0] + 1:] if word not in form["argv"][entry + 1:]]
        return []

    def named(check):
        # A word of a command may be anything (a program's text behind -e, a pattern): what is no file and no
        # directory of the tree gives no place, whatever it holds (os.path answers False where a path cannot be asked).
        argv = [word for word in (check.get("argv") or ()) if isinstance(word, str)]
        directories = told(argv)
        for word in [*argv[1:], *(check.get("inputs") or ()), *(check.get("test_nodes") or ())]:
            # A test node names its file before the case: ``file::case``, or ``file > case`` as vitest writes one.
            path = os.path.normpath(word.split("::", 1)[0].split(" > ", 1)[0]) if isinstance(word, str) and word else ""
            if not path or path == "." or os.path.isabs(path) or path.startswith(".."):
                continue
            if ecosystems.is_test_name(path, kind) and os.path.isfile(os.path.join(tree, path)):
                yield os.path.dirname(path)
            elif word in directories and _holds_test(tree, path, kind, lent):
                yield path

    found = [*(directory for check in own for directory in named(check)),
             *(os.path.dirname(path) for path in node.get("files") or () if ecosystems.is_source(path, kind)),
             *(directory for check in retained if check not in own for directory in named(check))]
    listed = dict.fromkeys(place for place in map(beside, found) if place is not None and place != DESIGNED_TESTS)
    return list(listed)[:MAX_PLACES]


MAX_PLACE_ENTRIES = 5000  # entries of the tree that are looked at below one directory, for either question below


def _holds_test(tree, directory, kind, lent=()):
    """Whether ``directory`` is a directory of ``tree`` in which a test file of the ecosystem ``kind``
    lies, in it or below it (not under a dependency directory; MAX_PLACE_ENTRIES entries are looked at)."""
    top, seen = os.path.join(tree, directory), 0
    if not os.path.isdir(top):
        return False
    for _, folders, names in os.walk(top):
        folders[:] = sorted(name for name in folders if name not in lent)
        for name in sorted(names):
            seen += 1
            if ecosystems.is_test_name(name, kind):
                return True
        if seen + len(folders) > MAX_PLACE_ENTRIES:
            return False
    return False


def _own_place(tree, place, sealed):
    """Whether the directory ``place`` of ``tree`` is free for designed files: nothing lies there, or
    a directory that holds designed files of the plan alone (``sealed``: leaf_assignment.designed_files),
    as an earlier design of the job left it. Anything else there is the repository's own (a
    directory that only has the name, a file, a link), or more than is looked at: no place."""
    top = os.path.join(tree, place)
    if not os.path.lexists(top.rstrip("/")):
        return True
    if os.path.islink(top.rstrip("/")) or not os.path.isdir(top):
        return False
    seen = 0
    for folder, folders, names in os.walk(top):
        seen += len(folders) + len(names)
        if seen > MAX_PLACE_ENTRIES or any(os.path.islink(os.path.join(folder, name)) for name in folders):
            return False
        if any(os.path.relpath(os.path.join(folder, name), tree).replace(os.sep, "/") not in sealed for name in names):
            return False
    return True


# After a launcher, its own words for "run an installed program": ``pnpm exec vitest``, ``bun x vitest``.
_LAUNCHES = ("exec", "x")


# The options of an interpreter that take their value as the next word: that word is no file it starts.
_VALUED = ("-r", "--require", "--import", "--loader", "--experimental-loader", "-C", "--conditions", "--env-file")


def _started(argv):
    """Where the command ``argv`` names the file its interpreter starts: the first word after the program
    that is no option and no value of an option that takes one (_VALUED); None where there is none."""
    index = 1
    while index < len(argv):
        word = argv[index]
        if not word.startswith("-"):
            return index
        index += 2 if word in _VALUED else 1
    return None


def _runner(argv, kind, designed=None):
    """Where the command ``argv`` starts the test runner of the ecosystem ``kind`` (its entry's
    ``designed_test``, or another form of a designed test of it, ``designed``), as ``(position, form)``,
    or None where it starts none. What it starts, not what one of its arguments names.

    ``file``: after the ecosystem's interpreter, the word that is the runner's entry file, known by its
    package's directory under an installed dependency directory (``.../vitest/...``) or by the entry file's
    own name (``vitest.mjs``). ``name``: after one of its launchers, the runner's bare name as the first
    word that is neither an option nor the launcher's word for running an installed program (``npx vitest``,
    ``pnpm exec vitest``, ``yarn vitest``). A script of the project (``npm run test``), another runner
    (``npx jest``) and the interpreter's own (``node --test``) are none."""
    designed = ecosystems.get(kind).designed_test if designed is None else designed
    entry = next(word for word in designed["argv"][1:] if not word.startswith("-"))
    package, own = "/" + designed["runner"] + "/", Path(entry).name
    if argv and ecosystems.interpreter_of(argv[0]) == kind:
        # The file the interpreter starts, and no word after it: an argument of another program that names a
        # directory of the runner's name (mocha --require test/jest/setup.js) starts no such runner.
        index = _started(argv)
        return (index, "file") if index is not None and (
            package in "/" + argv[index] or Path(argv[index]).name == own) else None
    if argv and ecosystems.launcher_of(argv[0]) == kind:
        first = next(((index, word) for index, word in enumerate(argv[1:], 1)
                      if not word.startswith("-") and word not in _LAUNCHES), None)
        return (first[0], "name") if first is not None and first[1] == designed["runner"] else None
    return None


def designed_for(template):
    """The ecosystem whose test files a design with this command for one test file writes: the one whose
    test runner the command starts (``node ... vitest.mjs run {test_file}``, ``npx vitest run {test_file}``:
    _runner), as the table of ecosystems knows it; Python's for every other command, as before there was a
    table. That is also a command that starts such an ecosystem's program without its runner (``npx jest``,
    ``node --test``, a script): the files of another runner are not designed, so with it no leaf of that
    ecosystem is asked (asked). And the command of an ecosystem a job designs no tests for (``go test``: its
    entry has no form of a test)."""
    program = template["argv"][0]
    kind = ecosystems.interpreter_of(program) or ecosystems.launcher_of(program)
    if kind is None or kind == ecosystems.PYTHON or not ecosystems.get(kind).designs:
        return ecosystems.PYTHON
    if _runner(template["argv"], kind) is not None:
        return kind
    # Another form of the ecosystem's (Jest's), where its files can be designed (DESIGNED_RUNNERS).
    other = other_form(template)
    return kind if other is not None and other["runner"] in DESIGNED_RUNNERS else ecosystems.PYTHON


# Why a design step ran no designer (its ``reason``): the command for one designed test file starts a test
# runner of the table for which no test file is designed yet.
FORM_NOT_DESIGNED = "designed_form_not_available"
# The test runners whose files a design writes: the ones that have their instructions for a designer
# (_designer_prompt) and whose file names the gate knows. A form of the table for another runner ends a
# design with FORM_NOT_DESIGNED.
DESIGNED_RUNNERS = ("pytest", "vitest", "jest")


def designed_runners(kind):
    """The test runners whose files a design writes for the ecosystem ``kind``, the default's first."""
    return [form["runner"] for form in ecosystems.forms(kind) if form["runner"] in DESIGNED_RUNNERS]


def form_of(template):
    """The form of a designed test that a design with this command writes, of the forms its ecosystem has
    (ecosystems.forms): the default's where the command starts its runner, another's where it starts that
    one (other_form); None for a design of pytest files (designed_for)."""
    kind = designed_for(template)
    if kind == ecosystems.PYTHON:
        return None
    return other_form(template) or ecosystems.get(kind).designed_test


def other_form(template):
    """The form of a designed test, other than its ecosystem's default, whose test runner the command for
    one designed test file starts (ecosystems.forms: a Node project's Jest), or None. The runner is found
    as the default's is (_runner). The command of a Node project that starts its runner through a script
    of its own names no file of the runner's: it is such a command where it asks for the runner's own
    report in the words the form's command does (Jest's ``--json`` with ``--outputFile={junit_path}``).
    A command that starts the default's runner is none, whatever else it holds."""
    argv = template["argv"]
    kind = (ecosystems.interpreter_of(argv[0]) or ecosystems.launcher_of(argv[0])) if argv else None
    if kind is None or kind == ecosystems.PYTHON or not ecosystems.get(kind).designs or _runner(argv, kind) is not None:
        return None
    for form in ecosystems.get(kind).designed_alternatives:
        # How the form's command asks the runner for its report: the word that names the report's path, and
        # the options that stand directly before it (Jest's --json before --outputFile={junit_path}).
        words = list(form["argv"])
        at = next((index for index, word in enumerate(words) if core.JUNIT_PATH in word), None)
        report = words[at].partition("=")[0] if at is not None else None
        plain = []
        while at and words[at - 1].startswith("-") and "{" not in words[at - 1]:
            at -= 1
            plain.insert(0, words[at])
        if _runner(argv, kind, form) is not None or (
                plain and report and ecosystems.interpreter_of(argv[0]) == kind and all(word in argv for word in plain)
                and any(word.startswith(report + "=") and core.JUNIT_PATH in word for word in argv)):
            return form
    return None


def form_not_designed_said(form):
    """What a design step says where the command starts the runner of a form no test is designed for yet
    (other_form): one sentence for the job's event."""
    return ("No tests are designed: the command for one designed test file starts " + form["runner"] + ", and no "
            "test file is designed for " + form["runner"] + " yet.")


def kind_of(files):
    """The ecosystem a capability that owns ``files`` is asked for tests of: Python's where it holds Python
    source, whatever else it holds; else the one of the table that a job designs tests for and that it holds
    source of; None where it holds neither (data, a language without designed tests)."""
    if ecosystems.has_python(files):
        return ecosystems.PYTHON
    return next((entry.name for entry in ecosystems.ECOSYSTEMS.values()
                 if entry.designs and ecosystems.has_source(files, entry.name)), None)


# Why a leaf was given no designer (a runner failure's ``status``): the command for one designed file runs
# the test files of another ecosystem than the leaf's source is of.
OTHER_ECOSYSTEM = "other_ecosystem"


# How a leaf of a design of vitest files ends for which no designer is asked because no designed file could call
# its functions (design_tests' docstring gives the rule): its status among the runner failures, and what the
# record says of it.
NO_EXPORT = "no_export_in_contract"
NO_EXPORT_DETAIL = ("The contract fixes no export for this capability and states it in words that no import of a "
                    "designed file takes up (a command of the package, a file that stays at its path for what it does "
                    "when it loads, or everything its files export where an import could not be followed), and no "
                    "file that holds an export the contract lists loads a file of it, directly or through other "
                    "files, while its own files have functions a knockout replaces: a designed file has no way to "
                    "call them, so none could be shown to be a valid test of it, and no test is designed for it.")
# The form in which a conversion states a command of the package (es_contract: "Program path: the command name of
# the package"); a sentence that only begins with the word is no such entry.
_COMMAND_ENTRY = re.compile(r"Program \S[^:]*: the command .+ of the package")


def _beyond_imports(interface):
    """Whether ``interface`` (a capability's entries of a contract of ES modules) states something in one
    of the three forms that no import a designed vitest file may write takes up (es_contract): a command
    of the package (``Program path: the command ...``; such a file may start no process), a file that stays
    at its path for what it does when it loads, and everything its source files export where an import was
    not followed (the contract gate refuses the import either sentence speaks of). An export that no
    entry can name is none of them: the gate lets its import pass."""
    from . import es_contract
    stays, loads = es_contract.EFFECT_ENTRY.split("%s")
    everything = es_contract.UNFOLLOWED_STANDS.split("%s")[0]
    return any(_COMMAND_ENTRY.fullmatch(entry) or entry.startswith(everything)
               or entry.startswith(stays) and entry.endswith(loads) for entry in interface or ())


def _loaded_by_exports(tree, plan, exports):
    """The files of the plan's source that a designed vitest file can make run: the files that hold an
    export the contract lists (``exports``: ``path:export``), and every file such a file loads, directly
    or through other files (es_imports.needs, hop by hop: an import of types loads nothing). None where
    that cannot be said: a file on the way belongs to no Node package and is not asked, or may import
    more than was read. A leaf none of whose files is among them has no function a designed file could
    call, whatever export the file takes."""
    from . import es_imports
    inventory = set(plan["inventory"])
    files = es_imports._OnDisk(tree, inventory)
    reached = {name.rpartition(":")[0] for name in exports} & inventory
    frontier = set(reached)
    while frontier:
        asked = sorted(name for name in frontier if es_imports.reads(name))
        if set(es_imports.package_sources(asked, files)) != set(asked):
            return None
        needed, unread = es_imports.needs(tree, files, asked, inventory)
        if unread:
            return None
        frontier = needed - reached
        reached |= frontier
    return reached


def asked(files, written):
    """Whether a design that writes the test files of the ecosystem ``written`` (designed_for) asks for
    tests of a capability that owns ``files``: a leaf is asked for tests of its own ecosystem alone. A
    pytest file cannot import an ES module and a vitest file cannot import Python, so a designer of the
    other kind would be spent for nothing. A capability with no source a job designs tests for is asked
    by a design of pytest files, as it always was, and by no other."""
    own = kind_of(files)
    return own == written or own is None and written == ecosystems.PYTHON


def _test_file(kind, form=None):
    """The pattern of a designed test file's own name in the ecosystem ``kind``: ``test_<name>.py``, or what
    the ecosystem's entry says (``<name>.test.ts``), or what another form of it says (``form``: Jest's
    ``<name>.test.js``)."""
    if kind == ecosystems.PYTHON:
        return r"test_[a-z0-9_]+\.py"
    return (ecosystems.get(kind).designed_test if form is None else form)["pattern"]


def designed_template(check, lent=()):
    """The command that runs one designed test file of an ES-module project, from a check of the project's
    own that runs the same test runner: what the check's command says up to the runner's entry file (the
    environment's node, the installed runner), then what the ecosystem's entry says after it, with the
    check's environment and time limit. None for a check that starts no such runner.

    The runner is found as the ecosystem's entry names it (_runner): by its package's directory under an
    installed dependency directory, or by its entry file's own name. A check that starts it through a
    launcher (``npx vitest run``, ``pnpm vitest``) names no file: its command is written with the runner
    that a dependency directory the manifest lends (``lent``: its ``dependency_directories``) holds at the
    place the ecosystem's entry names, and the interpreter beside the launcher. None where none holds it
    (unresolved says so): what the launcher would start is then not known.

    The runner's cache option is not passed: vitest 0.34 refuses ``--cache=false`` as an unknown option and
    runs nothing, and vitest 5 writes its cache directory beside the installed packages with it too."""
    argv = check["argv"]
    kind = (ecosystems.interpreter_of(argv[0]) or ecosystems.launcher_of(argv[0])) if argv else None
    if kind is None or kind == ecosystems.PYTHON or not ecosystems.get(kind).designs:
        return None  # no runner of such a project, or an ecosystem a job designs no tests for (its form is empty)
    # The first form of the ecosystem whose runner the check starts: its default's (vitest), else another's
    # whose files can be designed (Jest's).
    designed, found = next(((form, at) for form in ecosystems.forms(kind) if form["runner"] in DESIGNED_RUNNERS
                            for at in [_runner(argv, kind, form)] if at is not None), (None, None))
    if found is None:
        return None
    entry = designed["argv"].index(next(word for word in designed["argv"][1:] if not word.startswith("-")))
    start = argv[:found[0] + 1] if found[1] == "file" else _installed_runner(argv[0], designed, entry, lent)
    if start is None:
        return None
    return {"argv": [*start, *designed["argv"][entry + 1:]],
            **{key: copy.deepcopy(check[key]) for key in ("env", "timeout") if key in check}}


def _installed_runner(launcher, designed, entry, lent):
    """What a launcher's form of the runner stands for, as the first words of a command: the interpreter
    and the runner's entry file as the ecosystem's entry writes them (``node``,
    ``node_modules/vitest/vitest.mjs``), where a dependency directory of ``lent`` stands at the place the
    entry file lies under and holds it. The interpreter is the one beside the launcher where the launcher
    is named with its directory and one is there (an environment's ``bin``); else it is found as the
    launcher was, on the check's PATH. None where no lent directory holds the runner."""
    place, *below = PurePosixPath(designed["argv"][entry]).parts
    if not any(path == place and Path(directory, *below).is_file() for path, directory in dependencies.entries(list(lent))):
        return None
    beside = Path(launcher).with_name(designed["argv"][0])
    return [str(beside) if os.sep in launcher and beside.is_file() else designed["argv"][0], designed["argv"][entry]]


def unresolved(check, lent=()):
    """Whether ``check`` starts the runner of designed test files through a launcher and no command for one
    designed file could be written from it (designed_template): no dependency directory the manifest lends
    holds the runner. What a receipt says then is not that no check starts the runner. Where it is so, the
    answer is the runner's name (``vitest``, ``jest``), for whoever says it."""
    argv = check["argv"]
    kind = ecosystems.launcher_of(argv[0]) if argv else None
    if kind is None or kind == ecosystems.PYTHON or not ecosystems.get(kind).designs or designed_template(check, lent) is not None:
        return False
    return next((form["runner"] for form in ecosystems.forms(kind)
                 if form["runner"] in DESIGNED_RUNNERS and _runner(argv, kind, form) is not None), False)


# Why a design step ran no designer (its ``reason``): the command for one designed test file names a runner
# that is not installed where the file would run.
RUNNER_ABSENT = "test_runner_not_installed"


def runner_absent(template, tree, lent=()):
    """What the command for one designed test file (``template``) starts that is not there, or None:
    ``{"runner", "file", "looked"}``, the test runner of the ecosystem whose files the design would
    write (designed_for), its entry file as the command names it, and the places that were looked
    at. Asked before a designer's session or a run is spent: a design for a runner the project
    does not have gave every leaf a session and every file a run that could only fail (a project
    of Jest was asked for vitest files, and its design ran until its time was over).

    Judged only where the answer is certain. The entry file is named with its whole path: then it
    is a file or not. Or it is named below a dependency directory of the ecosystem
    (``node_modules/vitest/vitest.mjs``): then it is there where the tree holds it at that path, or
    a dependency directory the manifest lends (``lent``: its ``dependency_directories``) stands at
    or above its directory and holds it. Any other command is not judged, and the design goes on as
    it did: one of pytest files, one that starts the runner through a launcher (``npx vitest``:
    a bare name, which designed_template resolves or leaves unresolved), and one that names the
    entry file by another relative path."""
    kind = designed_for(template)
    if kind == ecosystems.PYTHON:
        return None
    form = form_of(template)
    found = _runner(template["argv"], kind, form)
    if found is None:
        return None  # a script of the project's own that starts the runner: what it starts is not known here
    word = template["argv"][found[0]]  # the entry file, or after a launcher the runner's bare name
    runner = form["runner"]
    if os.path.isabs(word):
        return None if Path(word).is_file() else {"runner": runner, "file": word, "looked": [word]}
    parts = PurePosixPath(word).parts
    if ".." in parts or not set(parts) & set(ecosystems.get(kind).dependency_directories):
        return None
    if Path(tree, *parts).is_file():
        return None
    looked = ["the tree"]
    for path, directory in dependencies.entries(list(lent)):
        above = PurePosixPath(path).parts
        if parts[:len(above)] == above:
            if Path(directory, *parts[len(above):]).is_file():
                return None
            looked.append("the lent " + path)
    return {"runner": runner, "file": word, "looked": looked}


def absent_said(absent):
    """What a design step says where runner_absent found the runner missing: one sentence for the
    job's event, with the runner, the file the command names and where it was looked for."""
    return ("No tests are designed: the command for one designed test file starts " + absent["runner"] + " at "
            + absent["file"] + ", and no such file is there (looked in: " + ", ".join(absent["looked"]) + "). A "
            "project that runs its tests with another runner needs the command of that runner (check_validation "
            "test_template), and one whose install lies elsewhere needs it lent (dependency_directories).")


# A file with one test that passes whatever the project holds: what the preflight of a design of vitest
# files runs where a designed file stands.
PROBE = ('import { expect, test } from "vitest";\n\n'
         'test("a designed file is collected", () => { expect(1 + 1).toBe(2); });\n')
PROBE_NAME = "nanolize_probe/collected.test.ts"  # below the place of the designed tests
# The same for a design of Jest files: Jest gives a file its test and expect, so it imports nothing.
PROBE_JEST = 'test("a designed file is collected", () => { expect(1 + 1).toBe(2); });\n'
PROBE_JEST_PATH = DESIGNED_TESTS + "nanolize_probe/collected.test.js"
# Jest takes the pattern of its test files in one of two words, and refuses a command that gives the one where
# the project's configuration gives the other ("testMatch and testRegex cannot be used together"). The form's
# command gives testMatch; this is the same pattern in the other word.
JEST_MATCH = ("--testMatch", "**/" + DESIGNED_TESTS + "**/*.test.js")
JEST_REGEX = ("--testRegex", DESIGNED_TESTS + r".*\.test\.js$")


def _file_misplaced(argv):
    """The option of the Jest command ``argv`` behind which its test file stands where Jest may read the
    file as that option's value, or None where the file stands in a place that is its own.

    Many of Jest's options take every word up to the next option (roots, patterns, module paths,
    reporters), and one written ``--name=value`` goes on taking the words behind it too, so a test file
    behind such an option is one more value and no file to run: every designed file then runs in the run
    of each one, and a file passes or fails by its neighbours. Which options do so is Jest's own list,
    by version. So the rule is where the file may stand, and nowhere else: before every option of the
    command (right behind the runner's own file, or its name behind a launcher), or directly behind
    ``--runTestsByPath``, or behind a bare ``--``."""
    at = next((index for index, word in enumerate(argv) if "{test_file}" in word), None)
    if at is None:
        return None
    kind = (ecosystems.interpreter_of(argv[0]) or ecosystems.launcher_of(argv[0])) if argv else None
    # Where Jest's own words begin: behind the file the interpreter starts, or the runner's name a launcher is given.
    started = _started(argv) if kind is not None and ecosystems.interpreter_of(argv[0]) == kind else next(
        (index for index, word in enumerate(argv[1:], 1) if not word.startswith("-") and word not in _LAUNCHES), None)
    before = argv[(started if started is not None and started < at else 0) + 1:at]
    options = [word for word in before if word.startswith("-")]
    if not options or before[-1] == "--runTestsByPath" or "--" in before:
        return None
    return options[-1]


def _other_pattern(template):
    """The command ``template`` with Jest's other word for the pattern of the designed files (JEST_REGEX in
    the place of JEST_MATCH), or None where the command does not give that pattern as the form does."""
    argv = list(template["argv"])
    for at in range(len(argv) - 1):
        if (argv[at], argv[at + 1]) == JEST_MATCH:
            return {**template, "argv": [*argv[:at], *JEST_REGEX, *argv[at + 2:]]}
    return None
# A runner failure's ``status``: the runs before a design showed that no designed file of the leaf would run, in
# the usual directory or in any other place its files could stand in (_uncollected).
NOT_COLLECTED = "not_collected"


def _uncollected(tree, template, lent=(), plan=None, leaves=(), until=None):
    """({leaf: why no file of it could pass where it is run}, the command the design goes on with,
    {leaf: the place its files stand in where that is not DESIGNED_TESTS}), for the ``leaves`` a design
    of ``plan`` is about to ask. A leaf in the first gets no designer; one in neither has its files
    under DESIGNED_TESTS, as every leaf of a design had.

    ``until`` (epoch seconds): the time the design's rounds may start in. No run is made after it and
    none runs past it (_ran), so these runs, of which a design of many leaves makes several one after
    another, take nothing of the time that is kept for trying and reviewing what designers wrote.
    Where it is over before a leaf is settled, nothing is said of that leaf: no round starts for it
    either, and the design records that (design_deadline), as for any leaf that came too late.

    The command is ``template``, but for a design of Jest files whose
    project's configuration names its test files with testRegex: Jest refuses the form's testMatch there,
    so where the first run does not pass and the command gives the pattern as the form does, the same
    file is run once more with the pattern in the other word (_other_pattern), and where that run passes,
    that command is the design's. Not by what Jest printed, whose words are its version's: by the run.
    Decided once, here, for every file. Where neither run passes, the reason told is the one of the run
    that got further: the second's where Jest found the file with the other word and its test did not
    pass (the first then never looked for a file), else the first's.

    A runner that takes the patterns of its test files from a configuration alone (PLACED_BY_CONFIGURATION:
    vitest) runs a file only where the project's own configuration collects it, and a project may collect
    nothing under DESIGNED_TESTS (one whose configuration lists its test directories by name). Where the
    first run reported no test of the file, each leaf's other places are tried in their order (places),
    with the same file and the same command, each place once for all the leaves that name it: the first
    in which the file is collected and passes is where that leaf's designed files stand. A leaf with no
    such place is told every place that was tried and what a host can do (_unplaced). (Before, the step
    ended for every leaf, with a remedy no host could follow in a repository that holds no configuration
    whose patterns take DESIGNED_TESTS.)"""
    every = lambda reason: {leaf: reason for leaf in leaves}
    runner = (form_of(template) or {}).get("runner")
    behind = _file_misplaced(template["argv"]) if runner == "jest" else None
    if behind is not None:
        return every("No test is designed: the command for one designed test file names the file behind " + behind + ", "
                     "where Jest may read it as one more value of that option and run every designed file in each run. "
                     "Give check_validation test_template a command in which {test_file} stands before every option "
                     "(right behind Jest's own file), or directly behind --runTestsByPath, or behind a bare --."), template, {}
    reason, found, shown, cut = _probed(tree, template, lent, until)
    other = _other_pattern(template) if reason is not None and not cut else None
    if other is not None:
        again, found_again, _, cut = _probed(tree, other, lent, until)
        if again is None:
            return {}, other, {}
        if found_again and not found and not cut:
            return every(again), other, {}
    if reason is None or cut:  # a run that the time cut short says nothing of where a file is collected
        return {}, template, {}
    if runner not in PLACED_BY_CONFIGURATION or found or plan is None:
        return every(reason), template, {}
    # place -> what its run showed, None where the file was collected and passed there: each place is run once.
    kind, tried, placed, unplaced = designed_for(template), {DESIGNED_TESTS: shown}, {}, {}
    for leaf in leaves:
        offered = places(plan, leaf, tree, kind)
        for place in offered:
            if place not in tried:
                if until is not None and time.time() >= until:
                    return unplaced, template, placed  # no run starts once the rounds may not: this leaf is not settled
                _, said, _, _, cut = _ran(tree, template, lent, place, until=until)
                if cut:
                    return unplaced, template, placed
                tried[place] = said
            if tried[place] is None:
                placed[leaf] = place
                break
        else:
            unplaced[leaf] = _unplaced([(place, tried[place]) for place in (DESIGNED_TESTS, *offered)], runner)
    return unplaced, template, placed


def _ran(tree, template, lent=(), place=DESIGNED_TESTS, jest=False, until=None):
    """(Whether a file with one passing test, written under ``place`` where a designed file stands, is
    collected and passes when it is run in ``tree`` with the command for one designed file; what the
    run showed where it is not, as a clause; whether the run reported a case of the file at all; the
    file's path; whether the run was cut short). The file is PROBE, or PROBE_JEST for a design of Jest
    files (``jest``); it is run as a check with the dependency directories the manifest lends (``lent``)
    and removed again, with the directories made for it. ``until`` (epoch seconds): the run's time
    limit is what is left until then, where that is less than the command's own, and a run that ended
    at such a limit was cut short: it says nothing of the place."""
    probe, probe_path = (PROBE_JEST, PROBE_JEST_PATH) if jest else (PROBE, place + PROBE_NAME)
    at = Path(tree, *PurePosixPath(probe_path).parts)
    made = [directory for directory in reversed(at.parents) if not directory.exists()]
    at.parent.mkdir(parents=True, exist_ok=True)
    try:
        at.write_text(probe, encoding="utf-8")
        check, = core._checks([{**copy.deepcopy(template), "name": "designed-file-probe", "compare": "exit",
                                "argv": [word.replace("{test_file}", probe_path) for word in template["argv"]],
                                "inputs": sorted({*template.get("inputs", []), probe_path}),
                                **({dependencies.ON_CHECK: list(lent)} if lent else {})}])
        own = check["timeout"]
        if until is not None and math.isfinite(until):
            check = {**check, "timeout": max(1, min(own, int(until - time.time())))}
        result, = core._run_checks(Path(tree), [check], {})
    finally:
        at.unlink(missing_ok=True)
        for directory in reversed(made):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
    return (*collected(result), probe_path, check["timeout"] < own and result.get("status") == "timed_out")


def collected(result):
    """(Whether the run ``result`` of a file with one passing test shows that a designed file is
    collected and passes where it stood; what it showed where not, as a clause; whether it reported a
    case of the file at all). A run that passes and reports no case ran no file (a configuration that
    lets a run without a test pass)."""
    cases = result.get("case_status") if isinstance(result.get("case_status"), dict) else result.get("cases")
    if isinstance(cases, dict) and "executed" in cases:  # a trial's item keeps the counts alone (check_trial.brief)
        cases = cases["executed"]
    if result.get("status") == "passed" and cases:
        return True, None, True
    status = "exit status " + str(result.get("exit_code"))
    return False, ("its test did not pass (" + status + ")" if cases else "the run reported no test of it (" + status + ")"), bool(cases)


def _unplaced(tried, runner):
    """What a leaf's failure says where no place its designed files could stand in is collected:
    ``tried`` are the places in the order they were tried, each with what its run showed. And what a
    host can do in a repository that holds no configuration of the runner for such a place."""
    return ("No test is designed: a file with one passing test, run with the command for one designed test file, "
            "passed at none of the places a designed file of this capability could stand in: "
            + "; ".join(place + PROBE_NAME + ", " + said for place, said in tried) + ". The project's configuration "
            "of the runner collects test files by patterns that hold none of these places, or the runner did not "
            "start. " + runner + " takes its patterns from a configuration alone, so no command can name a place "
            "by itself; the places tried after " + DESIGNED_TESTS + " are a directory " + DESIGNED_DIRECTORY + "/ beside "
            "the test files this capability's retained checks name, beside its own source files and beside the test "
            "files of the plan's other retained checks, the first " + str(MAX_PLACES) + " of them. What a host can do: "
            "map to this capability a retained check that names a test file, or a directory of test files, which the "
            "project's own configuration collects (the design then puts its files beside it); or, where the "
            "repository itself holds a configuration of the runner whose include holds one of these places, give "
            "check_validation test_template a command that names it with --config. Where neither can be done, no "
            "test can be designed for this capability in this project: it stays without a valid test, the manifest's "
            "untested_capabilities decides what becomes of it (keep, the default: it stays the original's code; "
            "drop: it is left out of the edition; rewrite: it is rewritten with no test that would notice a mistake), "
            "and check_validation design false says beforehand that nothing is designed.")


def _probed(tree, template, lent=(), until=None):
    """(Why no file of a design could pass where it is run, as one sentence, or None; whether the run
    reported a case of the file at all; what the run showed, as a clause, or None; whether the run was
    cut short by ``until``: _ran). A file with one
    passing test (PROBE, or PROBE_JEST for a design of Jest files), written where a designed file stands, is run in ``tree`` with the command for one
    designed file, as a check with the dependency directories the manifest lends (``lent``), and the run
    reports no case or does not pass (_ran). The first is a project whose configuration of the runner collects
    test files by its own patterns (``include``, each of its ``projects``) that leave the directory of
    designed tests out: the runner is given the file's path and runs nothing. Without this, every designer
    of the design was asked, every file was refused for a run that reported no test, and nothing said that
    no file could have passed. The file is removed again, with the directories made for it."""
    jest = (form_of(template) or {}).get("runner") == "jest"
    passed, shown, cases, probe_path, cut = _ran(tree, template, lent, jest=jest, until=until)
    if passed:
        return None, True, None, False
    if not cases:
        said = (shown + ": the project's "
                "configuration of the runner collects test files by patterns that leave " + DESIGNED_TESTS + " out, "
                "or the runner did not start")
    elif jest:
        # Found and not passed: under Jest that is a file that did not load, which is the project's setup.
        said = ("the runner found the file and " + shown
                + ": what the project's configuration loads before a test did not load with the command's roots")
    else:
        said = shown
    how = ("Jest takes the directory and the pattern of its test files from the command, after the file: --roots " + DESIGNED_TESTS.rstrip("/")
           + " with --testMatch or --testRegex for the files below it, and beside it a --roots for each root of the "
           "project's own configuration where its setup finds the project's modules by their names" if jest else
           "the runner takes its patterns from a configuration alone, so the "
           "command has to name one whose include holds the directory, with --config")
    return ("No test is designed: a file with one passing test at " + probe_path + ", run with the command for one "
            "designed test file, did not pass; " + said + ". Give check_validation test_template a command that "
            "runs a file of that directory (" + how + "), or turn the design off "
            "with check_validation design false."), bool(cases), shown, cut


# ---- designed files of a compiled language (nanolize.compiled) ------------------------------------------
#
# A leaf of C/C++, Rust or Go source is asked for files of its own language, which are built with the
# project's build shell and the verifier's runner into a program (nanolize.compiled). Which leaves these are
# is said in one place (leaf_test_validity.compiled_leaves). A design is given them as ``compiled``
# (compiled_designs), one record a leaf, and asks every other leaf with the one command for a designed test
# file, as it did before there were such leaves.

# Why a compiled leaf was given no designer (a runner failure's ``status``): what the run that is made before
# any designer of its language is asked showed (_compiled_probe). The programs that build the language are
# not there where the job's checks run; or the project does not build there with its build shell.
TOOLCHAIN_MISSING = "toolchain_not_available"
# The second of them, and the code of a refusal: the designed file itself did not build on the original (_trial).
BUILD_FAILED = "build_failed_on_original"
# Why a compiled leaf was given no designer although the project builds: the file of that run built against
# the original and not in a tree that holds what a candidate of the selection holds (_edition_probe). The
# original has a file that the build needs and that no candidate will have: no selected capability owns it
# and the manifest does not carry it. Every candidate would fail every designed check for it, the original's
# own code too, and no author could repair that: said here, before a designer or an author is asked.
EDITION_BUILD_FAILED = "shell_fails_in_edition"
# The code of a refusal before any build: what the language's toolkit reads in the file's text (check_file),
# in the toolkit's own sentences.
REFUSED_BEFORE_BUILD = "refused_before_build"
MAX_BUILD_PLACES = 5  # the places of a failed build that a refusal or a failure's detail names
# In the workspace of a compiled leaf's designer: the command that builds a draft against that copy of the
# project and runs it, as the job's check does (_draft_script).
COMPILED_SCRIPT = ".nanolize/run_designed.sh"
# A file with one case that passes whatever the project holds, in each compiled language: what the run before
# any designer of that language builds and runs where a designed file stands (_compiled_probe). Each is a
# designed test file as its toolkit reads one (cases, check_file).
COMPILED_PROBES = {
    languages.CPP: '#include "nanolize.h"\n\nNANOLIZE_TEST(a_designed_file_is_built) { NANOLIZE_CHECK(1 + 1 == 2); }\n',
    languages.RUST: ("pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"a_designed_file_is_built\", built)]\n}\n\n"
                     "fn built() {\n    assert_eq!(1 + 1, 2);\n}\n"),
    languages.GO: ("//go:build nanolize\n\npackage probe\n\nimport \"testing\"\n\n"
                   "func TestADesignedFileIsBuilt(t *testing.T) {\n\tif 1+1 != 2 {\n\t\tt.Fatal(\"1+1\")\n\t}\n}\n")}


# What the designer of a compiled leaf is told after the code of a knockout that measured nothing (the words
# of KNOCKOUT_NOTES are Python's: importing, collecting).
@_told
def _COMPILED_KNOCKOUT_NOTES():
    return {
        "no_behavioral_knockout_failure": (
            prompts.text("test_designer.feedback.knockout.compiled.no_behavioral_knockout_failure"),),
        "import_only_knockout_failure": (
            prompts.text("test_designer.feedback.knockout.compiled.import_only_knockout_failure"),),
        "knockout_runner_error": (prompts.text("test_designer.feedback.knockout.compiled.knockout_runner_error"),),
        "knockout_breaks_import": (prompts.text("test_designer.feedback.knockout.compiled.knockout_breaks_import"),)}


# The same after NOT_RUN, where no knockout gave a verdict on the file ({cause}: the knockout pair's reason).
@_told
def _COMPILED_NOT_RUN_NOTE():
    return prompts.render("test_designer.feedback.knockout.compiled.not_run", cause="{cause}")


# What such a file that left the project other than it found it is told after the files it left (_left_note):
# where a case of each language writes, in the place of LEFT_NOTE's fixture of pytest.
@_told
def _COMPILED_LEFT_NOTE():
    return prompts.text("test_designer.feedback.trial.compiled.leaves_files")


# What such a file whose repeated run did not end as the first is told (_unstable_note), in the place of
# VARIED_NOTE: a hash seed of Python's changes nothing in it.
@_told
def _COMPILED_VARIED_NOTE():
    return prompts.text("test_designer.feedback.trial.compiled.varied")


# Why a scenario file of a compiled language is refused whose run recorded a case the harness does not read in
# its text, and what its designer is told (%d: how many), in the place of STRAY_CASES.
@_told
def _COMPILED_STRAY_CASES():
    return ("scenario_case_without_function",
            prompts.render("test_designer.feedback.trial.compiled.scenario_case_without_function", more="%d"))


def compiled_served(plan, tree=None):
    """leaf -> (language, build shell) for the selected leaves of ``plan`` that are asked for files of
    their own compiled language (leaf_test_validity.compiled_leaves: with ``tree`` the shell the toolkit
    builds with, without one what the plan alone says, for the languages whose toolkit this
    installation has). {} for what names no selection or no capability: a plan as a caller holds it
    before it is whole has no such leaf, and is read as it always was."""
    from . import compiled
    from .leaf_test_validity import compiled_leaves
    if not isinstance(plan, dict) or not isinstance(plan.get("selection"), dict) or not plan.get("capabilities"):
        return {}
    found = compiled_leaves(plan, tree)
    if tree is not None or not found:
        return found
    # Read from the plan alone, a language is named by its package file: its toolkit has to be part of this
    # installation as well, or the tree would give its leaves no shell and they would be asked by nobody.
    there = {}
    for language in {language for language, _ in found.values()}:
        try:
            compiled.toolkit(language)
            there[language] = True
        except ValueError:
            there[language] = False
    return {leaf: record for leaf, record in found.items() if there[record[0]]}


# What compiled_unreached says of a leaf, by its reason (leaf_test_validity.MISSING_UNITS, NO_UNITS; %s: the
# language, then the leaf's source files of it, or the toolkit's word).
UNREACHED_SAID = {
    "knockout_units_missing": (
        "No file of its own language is designed for this capability: it owns source of %s (%s), and the job's "
        "build shell builds none of those files by itself, so no knockout can be applied to its code and no "
        "designed file could be shown to enter it. Where the shell leaves the files out, name them there: one of the "
        "kind sources compiles what its patterns name, and one of the kind cmake what the targets it names are built "
        "from under the options it sets."),
    "knockout_units_unavailable": (
        "No file of its own language is designed for this capability: the toolkit of %s could not say which of "
        "its source files a knockout changes in this tree (%s), so no designed file could be shown to enter it."),
}
UNREACHED_LEFT = (" The capability is what it was before a job designed for that language: it counts by the checks "
                  "the manifest maps to it, and is asked with the command for one designed test file where that "
                  "command asks it.")


def compiled_unreached(plan, tree):
    """leaf -> {"language", "reason", "files" | "error", "detail"} for the selected leaves of a compiled
    language that the job has a build shell for in ``tree`` and whose own source no knockout reaches
    (leaf_test_validity.compiled_sources): the language's toolkit names none of the leaf's source files
    as a file a build compiles changed (``reason`` knockout_units_missing, with those ``files``: a shell
    of the kind sources whose patterns leave them out, a CMake shell whose configured build compiles none
    of them into the designed programs), or it cannot say which (knockout_units_unavailable,
    with the toolkit's ``error``). Under a CMake shell the answer is the build's own: in a tree that was
    not built yet no leaf is named for it, and who builds the tree first asks again after that build
    (design_tests' ``unreached``, trial_settled). A file designed for such a leaf could never be shown to enter it:
    its designer would be told that the knockout is skipped, and the capture after the design gives
    the file's check an error pair, never a valid test. So no file of its language is designed for
    it (compiled_asked), and ``detail`` says why in one sentence. A leaf whose code is all in
    headers is none of these: it has nothing a knockout could change, and its checks count without
    one. {} for a plan without such a leaf."""
    from .leaf_test_validity import MISSING_UNITS, NO_UNITS, compiled_sources
    if not isinstance(plan, dict) or not isinstance(plan.get("selection"), dict) or not plan.get("capabilities"):
        return {}
    found = {}
    for leaf, entry in sorted(compiled_sources(plan, tree).items()):
        if entry.get("error"):
            found[leaf] = unreached_entry(entry["language"], NO_UNITS, error=entry["error"])
        elif entry.get("missing"):
            found[leaf] = unreached_entry(entry["language"], MISSING_UNITS, files=entry["missing"])
    return found


def unreached_entry(language, reason, files=None, error=None):
    """What compiled_unreached says of one leaf of ``language``: {"language", "reason", "files" (the leaf's
    source files that no knockout reaches: knockout_units_missing) or "error" (the toolkit's word:
    knockout_units_unavailable), "detail"}. Also made from what a job's record kept of such a leaf (its
    language, reason and files or error), for a call that reads it there."""
    from .leaf_test_validity import NO_UNITS
    if reason == NO_UNITS:
        word = str(error)[:MAX_NAME * 2]
        return {"language": language, "reason": reason, "error": word,
                "detail": UNREACHED_SAID[reason] % (language, word) + UNREACHED_LEFT}
    files = [str(name) for name in files or ()]
    return {"language": language, "reason": reason, "files": files,
            "detail": UNREACHED_SAID[reason] % (language, ", ".join(files[:MAX_NAMED]) + (
                " and %d more" % (len(files) - MAX_NAMED) if len(files) > MAX_NAMED else "")) + UNREACHED_LEFT}


def _toolchain_missing(language, command):
    """The programs of the toolchain of the compiled ``language`` that are not there for a designed file of
    it, as the job's build of one looks for them (nanolize.compiled.built: the toolkit's ``available`` on
    the PATH of the environment the file's check runs with, here ``command``'s, the language's template);
    [] where they all are. Nothing is built or started for it."""
    from . import compiled, runtime_guard
    try:
        found = compiled.toolkit(language).available(env=runtime_guard.check_environment(command))
    except (ValueError, OSError, TypeError):
        return ["the toolkit of " + str(language)]
    if found.get("ok"):
        return []
    return [str(name) for name in found.get("missing") or ()] or ["the programs of " + str(language)]


def compiled_untooled(plan, tree):
    """leaf -> {"language", "reason", "missing", "detail"} for the selected leaves of a compiled language
    that the job has a build shell for in ``tree`` and whose toolchain is not there for this job
    (_toolchain_missing, asked once a language with the command a designed file of it would have): no
    designer of that language could build a file, and the run before the sessions would end with
    TOOLCHAIN_MISSING for each. So no designer of their language is started for such leaves
    (compiled_started), they are no targets for want of knockout evidence, and a Submit is not refused
    for what only their designers would need. {} for a plan without such a leaf.

    Asked where the caller runs: the process that takes a Submit, a job's worker. Where the job's checks
    run elsewhere and the toolchain is missing only there, the run before the sessions says so."""
    found = compiled_served(plan, tree)
    if not found:
        return {}
    commands, untooled = _compiled_commands(plan, found), {}
    for language in sorted({language for language, _ in found.values()}):
        missing = _toolchain_missing(language, commands[language][0])
        if missing:
            said = ("No file of its own language is designed for this capability: the programs that build a designed "
                    "file of " + language + " are not there for this job (missing: " + ", ".join(missing[:MAX_NAMED])
                    + "). Put them on the PATH of the project's own checks of that language (their env), which a "
                    "designed file is built with." + UNREACHED_LEFT)
            untooled.update({leaf: {"language": language, "reason": TOOLCHAIN_MISSING, "missing": missing, "detail": said}
                             for leaf, (spoken, _) in found.items() if spoken == language})
    return untooled


def compiled_started(plan, tree=None):
    """leaf -> (language, build shell) for the selected leaves of ``plan`` that a designer of their own
    compiled language would really be started for: compiled_asked, and with ``tree`` not the leaves
    whose toolchain is not there for this job (compiled_untooled). The one answer of a job to "is this
    leaf designed for in its language": what a Submit is refused for, which leaves are targets for want
    of knockout evidence, and what the readiness notes say are all read from it. Read from the plan
    alone, where nobody has the tree, it is what the plan's names say."""
    found = compiled_asked(plan, tree)
    if tree is None or not found:
        return found
    untooled = compiled_untooled(plan, tree)
    return {leaf: record for leaf, record in found.items() if leaf not in untooled}


def compiled_asked(plan, tree=None):
    """leaf -> (language, build shell) for the selected leaves of ``plan`` that a design asks for files of
    their own compiled language: compiled_served, and with ``tree`` not the leaves whose own source no
    knockout reaches there (compiled_unreached). Read from the plan alone, where nobody has the tree,
    it is what the plan's names say."""
    found = compiled_served(plan, tree)
    if tree is None or not found:
        return found
    unreached = compiled_unreached(plan, tree)
    return {leaf: record for leaf, record in found.items() if leaf not in unreached}


def compiled_designs(plan, tree):
    """leaf -> what a design needs to ask it for files of its own compiled language, for the selected
    leaves of ``plan`` whose designed files the compiled toolkit builds in ``tree``
    (leaf_test_validity.compiled_leaves: the leaf's language has a compiled generator of test files, and
    the job has a build shell for it; compiled_asked: and a knockout reaches the leaf's own source, or
    the leaf has none but headers): ``language``, ``shell``, ``test`` (the command for one designed
    test file of the leaf, a template as the owner's is: compiled_template) and ``scenario`` (how a
    scenario file of it is started, compiled_launch; None where the language has no such generator).
    {} for a plan without such a leaf: its design is then what it always was.

    The environment and the time limit of a language's command are those of the first retained check
    that the manifest maps to a leaf of that language, and where it maps none to one, of the first that
    it maps to a capability above one: the project's own check of that code names the toolchain it is
    built with (its PATH, CARGO_HOME, GOCACHE), and a designed file is built with the same one. Without
    such a check the command has neither, and runs with what every check of the job runs with."""
    found = compiled_asked(plan, tree)
    if not found:
        return {}
    commands = _compiled_commands(plan, found)
    return {leaf: {"language": language, "shell": shell, "test": commands[language][0], "scenario": commands[language][1]}
            for leaf, (language, shell) in found.items()}


def _compiled_commands(plan, found):
    """language -> (the command for one designed test file of a leaf of it, how a scenario file of it is
    started), for the languages of ``found`` (leaf -> (language, build shell)): compiled_designs says
    whose environment and time limit each command takes."""
    retained = {check["name"] for check in plan["checks"]["retained"]}
    parents = {node["id"]: node.get("parent") for node in plan["capabilities"]}

    def above(leaf):
        """``leaf`` and every capability above it."""
        seen = set()
        while leaf is not None and leaf not in seen:
            seen.add(leaf)
            leaf = parents.get(leaf)
        return seen

    commands = {}
    for leaf, (language, shell) in found.items():
        if language not in commands:
            mine = {other for other, (spoken, _) in found.items() if spoken == language}
            reach = set().union(*(above(other) for other in mine))
            # A check of a leaf of the language first: one that is mapped above them (the whole project's suite)
            # may be another language's, with another toolchain in its environment.
            like = next((check for near in (mine, reach) for check in plan["manifest"]["checks"]
                         if check["name"] in retained and set(check.get("capabilities") or ()) & near), None)
            commands[language] = (compiled_template(language, shell, like), compiled_launch(language, shell))
    return commands


def compiled_template(language, shell, like=None):
    """The command for one designed test file of a leaf of the compiled ``language``, as a template (argv
    with {test_file} and {junit_path}): the words a manifest stores for such a check (compiled.command),
    which no machine's interpreter or path is part of. The job builds the file with the build shell
    ``shell`` and runs the built program (verification's compiled checks). ``like``: the check whose
    environment and time limit the command takes (compiled_designs)."""
    from . import compiled
    return {"argv": compiled.command(language, "test", shell, ["{test_file}"], core.JUNIT_PATH),
            **{key: copy.deepcopy(like[key]) for key in ("env", "timeout") if like and key in like}}


# The report word of a stored scenario check of a compiled language: a word that is no path of any run. The
# verifier puts each run's own report in its place (scenarios.command).
SCENARIO_REPORT = scenarios.REPORT


def compiled_launch(language, shell):
    """How a scenario file of a leaf of the compiled ``language`` is started: the words of its check
    without the file, which _scenario_check puts last. Their report word is SCENARIO_REPORT: a scenario's
    report is the verifier's own for each run (scenarios). None for a language without a compiled
    generator of scenario files."""
    if languages.generator(language, "scenario") != "compiled":
        return None
    from . import compiled
    return compiled.command(language, "scenario", shell, ["{test_file}"], SCENARIO_REPORT)[:-1]


def _compiled_path(path, leaf, language, kind):
    """Whether ``path`` is a path a designed file of ``kind`` ("test", "scenario") of the compiled leaf
    ``leaf`` may have: directly in the leaf's directory, under a name that the table of languages reads as
    a file of that kind in the leaf's ``language`` (languages.designed: ``test_<name>.cpp``,
    ``<name>_test.go``, ``scenario_<name>.rs``)."""
    directory = _directory(leaf)
    name = path[len(directory):] if isinstance(path, str) and path.startswith(directory) else ""
    if not name or "/" in name or languages.designed(name) != (language, kind):
        return False
    # A name that is also a test file's in the language (``scenario_x_test.go``: the table reads it as a
    # scenario file, and Go's build as a test file, which it leaves out of a program) is no other kind's.
    form = languages.get(language).files.get("test")
    return kind == "test" or not (form and re.fullmatch(re.escape(form).replace(r"\{stem\}", "[a-z0-9_]+"), name))


def _misnamed(leaf, language, kind):
    """The reasons of a file an answer lists for the compiled leaf ``leaf`` without its content, at a path
    that is none a file of ``kind`` of the leaf's ``language`` may have (_compiled_path): the code a path
    has in the gate, and the name such a file has, so that a session which named it as a pytest file
    reads what to name it."""
    return ["invalid_or_taken_path", prompts.render(
        "test_designer.feedback.answer.compiled.invalid_or_taken_path", kind=kind,
        name=languages.get(language).designed_name(kind, "<name>"), directory=_directory(leaf))]


def _compiled_cases(language, kind, content):
    """The cases a designed file of ``kind`` in the compiled ``language`` registers, by their names in a
    report and in the order of the file, as the language's toolkit reads them in the text without
    compiling it (cases); None where it cannot say (a language without a toolkit in this installation)."""
    from . import compiled
    try:
        return [case["name"] for case in compiled.toolkit(language).cases(kind, content)]
    except (ValueError, AttributeError):
        return None


# ---- a test case of a compiled language that nothing can fail, and a file that names the verifier's own ----
#
# A case of a compiled test file runs in a process of its own, and a knocked-out function ends that process.
# So a case that only calls its leaf is "killed" by the leaf's knockout, and its file would count as a valid
# test of the leaf though it notices no wrong result. A pytest file and a vitest file without an assertion
# are refused before they run (design_static: no_assertion); this is the same code for a compiled test
# file, by case. It is read as a gate reads: in the file's text, without a build. The toolkit says where a
# case is registered (cases: its line); what follows there is read below, in the text without its comments
# and the contents of its literals.

NO_ASSERTION = "no_assertion"
# What can fail a case, as it stands in the code of a file of each language. C and C++: the header's check
# and what it calls, an exception, and what ends the process; not assert(), which an optimised build (a
# cmake shell's Release) compiles out. Go: a panic and what ends the process; what fails a case through its
# *testing.T is read with the names the file gives such a value (_case_fails). Rust: a panic, by a macro or
# by an unwrap or an expect of what must be there; not debug_assert!, since the verifier's build is optimised.
_CASE_FAILS = {
    languages.CPP: r"\bNANOLIZE_CHECK\b|\bnanolize\s*::\s*failed\b|\bthrow\b|\b(?:abort|terminate|exit|_Exit|quick_exit)\s*\(",
    languages.GO: r"\bpanic\s*\(|\blog\s*\.\s*(?:Fatal|Panic)(?:f|ln)?\b|\bos\s*\.\s*Exit\b",
    languages.RUST: r"\b(?:assert|assert_eq|assert_ne|panic|unreachable|unimplemented|todo)\s*!"
                    r"|\.\s*(?:unwrap|expect|unwrap_err|expect_err)\s*\(|\bprocess\s*::\s*(?:exit|abort)\b",
}


# What the refusal says after the names of the cases, by language: how a case of that language fails.
@_told
def _NO_ASSERTION_SAID():
    return {
        languages.CPP: prompts.render("test_designer.feedback.answer.compiled.no_assertion", fails=prompts.text(
            "test_designer.feedback.answer.compiled.no_assertion.cpp")),
        languages.GO: prompts.render("test_designer.feedback.answer.compiled.no_assertion", fails=prompts.text(
            "test_designer.feedback.answer.compiled.no_assertion.go")),
        languages.RUST: prompts.render("test_designer.feedback.answer.compiled.no_assertion", fails=prompts.text(
            "test_designer.feedback.answer.compiled.no_assertion.rust")),
    }


_CONTROL_WORDS = frozenset({"if", "for", "while", "switch", "catch", "return", "sizeof", "alignof", "alignas", "decltype",
                            "noexcept", "requires", "static_assert", "else", "do", "try", "defined", "typeid", "throw"})
_DIRECTIVE = re.compile(r"(?m)^[ \t]*#(?:[^\n\\]|\\[\s\S])*")  # a preprocessor line with the lines it goes on in
# What a designed file may not name in its text, comments and strings included: the verifier's directory of
# a tree, where it builds (compiled.RUNTIME), and the directory beside a tree in which it keeps what of the
# tree is built changed (compiled.MARKS). A case runs with the tree as its working directory. The marks lie
# beside the tree so that a confined case cannot open them, and the build directory names no mark; but the
# objects there are the ones the run was built from, and a file that reads either place could tell a build
# with its leaf knocked out from a plain one and fail without entering the leaf.
VERIFIER_NAMES = (".nanolize-compiled", ".nanolize-marks")


def _code_view(language, text):
    """``text`` as its code alone, character for character: every comment and the inside of every string
    and character literal is blank, so that an offset and a line are the file's, a brace is a brace of
    the program and a word a word of it. For the three compiled languages: ``//`` and ``/* */`` (nested
    in Rust), plain strings, a raw string of C++ (``R"d(...)d"``), of Go (back quotes) and of Rust
    (``r#"..."#``), a character, a rune, and a Rust lifetime, which opens nothing."""
    out, at, size = list(text), 0, len(text)
    rust, go = language == languages.RUST, language == languages.GO

    def blank(start, end):
        for place in range(start, min(end, size)):
            if out[place] != "\n":
                out[place] = " "

    while at < size:
        char = text[at]
        if text.startswith("//", at):
            end = text.find("\n", at)
            end = size if end < 0 else end
            blank(at, end)
        elif text.startswith("/*", at):
            depth, end = 1, at + 2
            while end < size and depth:
                if rust and text.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif text.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            blank(at, end)
        elif go and char == "`":
            end = text.find("`", at + 1)
            end = size if end < 0 else end + 1
            blank(at + 1, end - 1)
        elif char == '"':
            before = text[max(0, at - 20):at]
            raw = re.search(r"(?:^|[^A-Za-z0-9_])(?:b|c)?r(#*)\Z", before) if rust else (
                None if go else re.search(r"(?:^|[^A-Za-z0-9_])(?:u8|u|U|L)?R\Z", before))
            opened = text.find("(", at) if raw and not rust else -1
            if raw and (rust or 0 < opened - at <= 17):
                closing = '"' + raw.group(1) if rust else ")" + text[at + 1:opened] + '"'
                end = text.find(closing, at + 1)
                end = size if end < 0 else end + len(closing)
                blank(at + 1, end - 1)
            else:
                end = at + 1
                while end < size and text[end] != '"' and (rust or text[end] != "\n"):
                    end += 2 if text[end] == "\\" else 1
                blank(at + 1, end)
                end = min(end + 1, size)
        elif char == "'" and rust:
            if text.startswith("\\", at + 1):  # an escaped character
                end = text.find("'", at + 3)
                end = size if end < 0 else end + 1
            elif at + 2 < size and text[at + 2] == "'" and text[at + 1] != "'":  # one character
                end = at + 3
            else:  # a lifetime or a label
                end = at + 1
            blank(at + 1, end - 1)
        elif char == "'" and not go and at > 0 and text[at - 1].isalnum() and text[at + 1:at + 2].isalnum() \
                and not re.search(r"(?:^|[^A-Za-z0-9_])(?:u8|u|U|L)\Z", text[max(0, at - 3):at]):
            end = at + 1  # between the digits of a number (1'000)
        elif char == "'":
            end = at + 1
            while end < size and text[end] != "'" and text[end] != "\n":
                end += 2 if text[end] == "\\" else 1
            blank(at + 1, end)
            end = min(end + 1, size)
        else:
            end = at + 1
        at = end
    return "".join(out)


def _block_name(language, head):
    """The name under which the rest of a file uses the block that ``head`` stands in front of (the code
    between the statement or block before it and its brace), or None for a block that has none: a
    function, a method, a function value or a closure that is given a name, a Rust macro. A Go
    function's name is what follows the word func. No ``;`` ends a Go statement, so the head of a Go
    function holds what stands between the block before it and itself: a call of funcLimit there, or of
    funcs in the head of an if, names nothing. A Rust function's name is what follows the word fn after
    white space: a parameter named fname, or the type fn(u8) -> u8, names nothing. A Rust function or
    macro that is named by a raw identifier (r#try) has the whole of it as its name, the mark with the
    word: the rest of the file uses it where it stands whole."""
    if language == languages.GO:
        found = re.search(r"\bfunc\b\s*(?:\([^()]*\)\s*)?([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?\(", head) \
            or re.search(r"([A-Za-z_]\w*)\s*:?=\s*func\s*\(", head)
        return found.group(1) if found else None
    if language == languages.RUST:
        named = re.findall(r"\b(?:fn\s+|macro_rules\s*!\s*)((?:r#)?[A-Za-z_]\w*)", head)
        found = None if named else re.search(r"\blet\s+(?:mut\s+)?([A-Za-z_]\w*)\s*(?::[^=]*)?=\s*(?:move\s*)?\|", head)
        return named[-1] if named else found.group(1) if found else None
    found = re.search(r"([A-Za-z_]\w*)\s*=\s*\[", head) or re.search(r"([A-Za-z_]\w*)\s*\(", head)
    name = found.group(1) if found else None
    return None if name is None or name in _CONTROL_WORDS or name.startswith("NANOLIZE_") else name


def _head_start(language, plain, opened):
    """Where the head of the block whose brace stands at ``opened`` begins in ``plain`` (a text without
    comments and literals): after the last ``;``, ``{`` or ``}`` before the brace. In Rust a ``;`` also
    stands in an array type or value (``fn check(bytes: [u8; 4]) {``, ``-> [[u8; 2]; 2] {``), where it
    ends no statement: one between round or square brackets that close before the brace is passed over,
    so that such a function keeps its name. The head is read once, from the brace backward, each
    character at most once: a head of a file's size with a ``;`` in brackets at every other place (the
    rows of a macro's call) is read in the time its length takes, not that of its square."""
    if language != languages.RUST:
        return max(plain.rfind(";", 0, opened), plain.rfind("{", 0, opened), plain.rfind("}", 0, opened)) + 1
    closed = 0  # the round and square brackets between here and the brace that close and were not opened there
    for at in range(opened - 1, -1, -1):
        character = plain[at]
        if character in "{}" or character == ";" and not closed:
            return at + 1
        if character in ")]":
            closed += 1
        elif character in "([" and closed:
            closed -= 1
    return 0


def _unchecked_cases(language, content):
    """The cases of the test file ``content`` of the compiled ``language`` that nothing can fail, by the
    names reports give them, in the order of the file; [] where every case can fail.

    A case can fail where its own code (C and C++: the block after its NANOLIZE_TEST; Go: the body of
    its Test function; Rust: its entry in the list of tests(), and with it the function the entry
    names) holds what fails a case of the language (_CASE_FAILS; in Go also a failure through a
    *testing.T, or that value handed to another function), or uses something of the file that does: a
    function, a method, a lambda, a closure or a macro whose own code holds one, through any number of
    them. A case uses such a name where the word stands anywhere in its code, whatever it means there:
    a case that only gives a variable of its own the name of a closure of another function that checks
    counts as one that can fail, which the text alone does not tell apart. Whether what it checks is
    worth anything is the knockout's and the reviewer's to say.

    Read in the text alone, as the rest of this gate. Where the text cannot be followed (braces that do
    not pair, a case whose block is not found where the toolkit says it is registered, a Rust entry that
    names no function of the file) nothing is said of the case: a refusal names only what was read."""
    from . import compiled
    try:
        cases = compiled.toolkit(language).cases("test", content)
    except (ValueError, AttributeError):
        return []
    view = _code_view(language, content)
    # C and C++: the preprocessor's lines are no blocks of the program; a macro is used by its name.
    macros = [(match.start(), match.end()) for match in _DIRECTIVE.finditer(view)] if language == languages.CPP else []
    plain = list(view)
    for start, end in macros:
        plain[start:end] = [" " if character != "\n" else "\n" for character in plain[start:end]]
    plain = "".join(plain)
    closes, stack = {}, []  # the brace that opens a block -> the one that closes it
    for at, character in enumerate(plain):
        if character == "{":
            stack.append(at)
        elif character == "}":
            if not stack:
                return []
            closes[stack.pop()] = at
    if stack:
        return []
    fails = _CASE_FAILS[language]
    if language == languages.GO:
        held = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s+\*?\s*testing\s*\.\s*(?:T|TB|B|F)\b", plain)) - {"_"})
        if held:
            names = "(?:" + "|".join(re.escape(name) for name in held) + ")"
            fails += r"|\b" + names + r"\s*\.\s*(?:Error|Errorf|Fatal|Fatalf|Fail|FailNow)\b|[(,]\s*" + names + r"\s*[,)]"
    fails = re.compile(fails)
    named = {}  # a name of the file -> where the code it stands for begins and ends
    for opened, closed in closes.items():
        name = _block_name(language, plain[_head_start(language, plain, opened):opened])
        if name:
            named.setdefault(name, []).append((opened, closed + 1))
    for start, end in macros:
        defined = re.match(r"[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", view[start:end])
        if defined:
            named.setdefault(defined.group(1), []).append((start, end))
    checking = set()  # the names whose code can fail a case, itself or through another of them
    while True:
        uses = re.compile(r"\b(?:" + "|".join(re.escape(name) for name in sorted(checking)) + r")\b") if checking else None
        more = {name for name, extents in named.items() if name not in checking and any(
            fails.search(view, start, end) or uses and uses.search(view, start, end) for start, end in extents)}
        if not more:
            break
        checking |= more
    starts = [0]
    for line in content.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    unchecked = []
    for case in cases:
        if not isinstance(case.get("line"), int) or not 1 <= case["line"] < len(starts):
            continue
        first, last = starts[case["line"] - 1], starts[case["line"]]
        if language == languages.RUST:
            # The entry of the list: ("name", what runs). Its name stands in a string, which the view has blank.
            entry = re.compile(r'\(\s*"' + re.escape(case["name"][len("test_"):]) + r'"\s*,').search(content, first)
            if entry is None or entry.start() >= last or plain[entry.start()] != "(":
                continue
            start, end = entry.start(), _closing(plain, entry.start(), "(", ")")
            if end is None:
                continue
            # What runs is a closure written in the entry, or a function of the file that the entry names: by a
            # word, or by a raw identifier (r#try), which is one name.
            run = plain[entry.end():end].lstrip()
            if not run.startswith(("|", "move")) and not set(
                    re.findall(r"[A-Za-z_]\w*", run) + re.findall(r"\br#[A-Za-z_]\w*", run)) & set(named):
                continue
        elif language == languages.GO:
            header = re.compile(r"\bfunc\s+" + re.escape(case["name"]) + r"\s*\(").search(plain, first, last)
            closed = _closing(plain, header.end() - 1, "(", ")") if header else None
            start = closed if closed is None else closed + len(plain[closed:]) - len(plain[closed:].lstrip())
            if start is None or start not in closes:
                continue
            end = closes[start] + 1
        else:
            header = re.compile(r"\bNANOLIZE_TEST\s*\(\s*" + re.escape(case["name"][len("test_"):]) + r"\s*\)").search(
                plain, first, last)
            start = header and header.end() + len(plain[header.end():]) - len(plain[header.end():].lstrip())
            if start is None or start not in closes:
                continue
            end = closes[start] + 1
        if not fails.search(view, start, end) and not (uses and uses.search(view, start, end)):
            unchecked.append(case["name"])
    return unchecked


def _closing(code, opened, left, right):
    """The offset after the bracket that closes the one at ``opened`` in ``code`` (a text without comments
    and literals); None where nothing closes it."""
    depth = 0
    for at in range(opened, len(code)):
        if code[at] == left:
            depth += 1
        elif code[at] == right:
            depth -= 1
            if depth == 0:
                return at + 1
    return None


def _compiled_reasons(test, leaf, tree, taken, language, kind="test", originals=()):
    """Why a test or scenario file (``kind``) that an answer lists for the compiled leaf ``leaf`` is refused
    before anything is built: its path is none a file of that kind of the leaf's ``language`` may have, or is
    taken; and what the language's toolkit reads in its text (check_file: no case of the kind, a main, a
    process it starts, a connection it opens, the knockout's own switch), under REFUSED_BEFORE_BUILD
    with the toolkit's sentences, and with them that the text names what is the verifier's own in a tree or
    beside it (VERIFIER_NAMES): a case that can tell that its leaf is knocked out can fail without entering
    it. A test file with a case that nothing can fail is refused with NO_ASSERTION and the cases
    (_unchecked_cases): a knocked-out function ends a case's process, so such a case would make its file
    a valid test that notices no wrong result. No parser reads such a file: both are read in its text.
    A scenario file asserts nothing and is held to neither. A scenario file's cases
    are held to what a case of any scenario file is: at most design_static.MAX_SCENARIO_FUNCTIONS of them, each
    a name a case may have (scenarios.case_name) and none named after one of the original's tests
    (``originals``), and the file registers no test beside them (test_in_scenario_file, where the toolkit
    did not refuse that itself). A function the harness cannot use is not taken out of such a file: the
    file is refused with the names."""
    from . import compiled
    reasons = []
    if (not _compiled_path(test["path"], leaf, language, kind) or test["path"] in taken
            or (Path(tree) / test["path"]).exists()):
        reasons.append("invalid_or_taken_path")
    elif _traverses_symlink(tree, test["path"]):
        reasons.append("symlinked_path")  # the repository links the directory elsewhere
    kit = compiled.toolkit(language)
    refused = [str(reason)[:MAX_NAME * 2] for reason in kit.check_file(kind, test["content"])]
    own = [name for name in VERIFIER_NAMES if name in test["content"]]
    if own:
        refused.append(prompts.render("test_designer.feedback.answer.compiled.refused_before_build.verifier_names",
                                      names=", ".join(own)))
    if refused:
        return reasons + [REFUSED_BEFORE_BUILD, "; ".join(refused[:MAX_NAMED])
                          + (" and %d more" % (len(refused) - MAX_NAMED) if len(refused) > MAX_NAMED else "")]
    if kind != "scenario":
        unchecked = [name[:MAX_NAME] for name in _unchecked_cases(language, test["content"])]
        if unchecked:
            reasons += [NO_ASSERTION, ", ".join(unchecked[:MAX_NAMED]) + (
                " and %d more" % (len(unchecked) - MAX_NAMED) if len(unchecked) > MAX_NAMED else "")
                + ": " + TOLD.NO_ASSERTION_SAID[language]]
        return reasons
    if kit.cases("test", test["content"]):
        reasons.append("test_in_scenario_file")
    names = [case["name"] for case in kit.cases(kind, test["content"])]
    if len(names) > design_static.MAX_SCENARIO_FUNCTIONS:
        reasons += ["too_many_scenario_functions", prompts.render(
            "test_designer.feedback.answer.compiled.too_many_scenario_functions", count="%d" % len(names),
            most="%d" % design_static.MAX_SCENARIO_FUNCTIONS)]
    malformed = [name[:MAX_NAME] for name in names if scenarios.case_name(name) is None]
    if malformed:
        reasons += ["invalid_scenario_function", prompts.render(
            "test_designer.feedback.answer.compiled.invalid_scenario_function", cases=", ".join(malformed[:MAX_NAMED]),
            most="%d" % scenarios.MAX_CASE_NAME)]
    after = [name[:MAX_NAME] for name in names if name not in malformed and design_static.after_test(name, originals)]
    if after:
        reasons += ["scenario_named_after_test", ", ".join(after[:MAX_NAMED]) + ": each " + design_static.AFTER_TEST]
    return reasons


def _compiled_environment(record):
    """What a reviewer of a compiled leaf's files is told of where they ran: the language, the build
    shell the project was built with, and the harness's command for one file with its environment (the
    words stand for a build and a run of the verifier's: nobody starts them). No list of packages: there
    is no interpreter whose packages a file could import."""
    return {"language": record["language"], "build_shell": record["shell"], "argv": record["test"]["argv"],
            "env": record["test"].get("env", {})}


# The variables of a check's environment that name a directory a BUILD WRITES, by language, said here and
# nowhere else: the compiler's temporary files, Go's build cache and work directories, cargo's target directory,
# a compiler cache. A designer's session cannot write where the job's checks write (its sandbox hides the job's
# directories), and each toolkit has a place of its own for them below the build directory of a draft. What the
# toolchain READS (PATH, GOROOT, GOPATH, GOMODCACHE, GOFLAGS, GOPROXY, CARGO_HOME, RUSTUP_HOME, CC, CXX) is no
# such variable, and a session's build needs it.
BUILD_WRITES = {
    languages.CPP: ("TMPDIR", "CCACHE_DIR", "CCACHE_BASEDIR", "SCCACHE_DIR"),
    languages.RUST: ("TMPDIR", "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "SCCACHE_DIR"),
    languages.GO: ("TMPDIR", "GOCACHE", "GOTMPDIR"),
}


def _draft_script(record):
    """The text of COMPILED_SCRIPT for the workspace of a compiled leaf's designer: a shell script that
    builds one designed file of the leaf against that copy of the project and runs it, as the job's
    check of the file does (nanolize.compiled's own command, started as compiled.runnable gives it:
    this installation's interpreter in its isolated mode and the package's command file by its path, so
    that a session with a closed environment and a workspace that holds a directory named like the
    package still starts the verifier's code). Of the environment of the leaf's command it sets what
    the toolchain reads (its PATH and homes) and unsets what names a directory a build writes
    (BUILD_WRITES), whoever set it: the check's directory is the job's, which a session cannot write,
    and the toolkit then builds below the draft's own build directory. Its exit status is the
    command's: 0 passed, 1 a case failed, 2 the build failed (the compiler's places are on standard
    error), 3 the toolchain is not there."""
    import shlex
    from . import compiled
    start = compiled.runnable([compiled.MARKER, "run"])  # the interpreter, -I, the command file, "run"
    words = " ".join(shlex.quote(word) for word in start)
    written = BUILD_WRITES.get(record["language"], ())
    env = " ".join([*("-u " + name for name in written),
                    *(shlex.quote(key + "=" + value) for key, value in sorted(record["test"].get("env", {}).items())
                      if key not in written)])
    return ("#!/bin/sh\n"
            "# Builds one designed file of this leaf against this copy of the project and runs it, as the harness does.\n"
            "#   sh " + COMPILED_SCRIPT + " test <file> [--only <case>,<case>]      (scenario for a scenario file,\n"
            "#                                                                 benchmark for a benchmark file)\n"
            "# Ends with 0 when every case passed, 1 when a case failed, 2 when the file or the project did not build\n"
            "# (the compiler's places are printed, one a line: file:line: word), 3 when the toolchain is not there.\n"
            "# The report is written to .nanolize/report-<kind>.\n"
            'kind="$1"\nfile="$2"\n'
            'if [ -z "$kind" ] || [ -z "$file" ]; then echo "usage: sh ' + COMPILED_SCRIPT
            + ' test|scenario|benchmark <file> [--only <case>,<case>]" >&2; exit 2; fi\n'
            "shift 2\n"
            "exec env " + (env + " " if env else "") + words + " --language " + shlex.quote(record["language"])
            + ' --kind "$kind" --shell ' + shlex.quote(json.dumps(record["shell"], sort_keys=True))
            + ' --report ".nanolize/report-$kind" "$@" -- "$file"\n')


def _build_note(result, path=None):
    """What a refusal or a failure says of a build that did not give a program (``result``: the result
    of a compiled check, verification's ``build``): the places the compiler named, each as
    ``file:line: the compiler's word``, at most MAX_BUILD_PLACES; with ``path`` (a designed file) the
    places in that file first, and how many lie elsewhere. A build that took longer than its time, and
    one whose compiler named no place, are said as that, the second with what the toolkit said of the
    build where it said anything (``build.error``)."""
    build = result.get("build") if isinstance(result, dict) and isinstance(result.get("build"), dict) else {}
    if build.get("status") == "timed_out":
        return "the build took longer than its limit" + (" of %g seconds" % build["limit"] if isinstance(
            build.get("limit"), (int, float)) else "")
    places = [place for place in build.get("places") or () if isinstance(place, dict)]
    own = [place for place in places if path is not None and place.get("file") == path]
    shown = (own or places)[:MAX_BUILD_PLACES]
    if not shown:
        # What the toolkit itself said of the build, where no compiler named a place (a directory of the shell
        # that is not there, a linker's word), cut to a line.
        said = " ".join(str(build.get("error") or "").split())[:MAX_NAME * 2]
        return "the compiler named no place" + (": " + said if said else "")
    said = "; ".join(":".join(str(part) for part in (place.get("file"), place.get("line")) if part is not None)
                     + ": " + str(place.get("word") or "")[:MAX_NAME * 2] for place in shown)
    more = len(places) - len(shown)
    return said + ("; and %d more places" % more + (" in other files" if own and len(own) <= MAX_BUILD_PLACES else "")
                   if more else "")


MAX_PROBE_PACKAGES = 8  # packages of the asked leaves that the Go file of the run before the sessions imports


def _probe_text(record, tree, files=()):
    """The text of the file that the run before the sessions builds and runs for the language of ``record``
    (a leaf's, compiled_designs): COMPILED_PROBES' file. A C/C++ and a Rust build compile the project
    whatever a designed file uses of it; a Go build compiles only the packages a file imports. So the Go
    file imports, for nothing but their being built, the packages of the asked leaves' own source files
    (``files``, paths from ``tree``; at most MAX_PROBE_PACKAGES): a module that does not build where the
    job's checks run is then found before a designer's session is spent on it. A test file, a program
    (package main) and a package another module may not import (below a directory named internal) are
    none of them."""
    text, shell = COMPILED_PROBES[record["language"]], record["shell"]
    if record["language"] != languages.GO or not isinstance(shell, dict) or not shell.get("module"):
        return text
    packages = []
    for name in files:
        path = PurePosixPath(name)
        if path.suffix != ".go" or path.name.endswith("_test.go"):
            continue
        try:
            inside = path.parent.relative_to(PurePosixPath(shell.get("path") or "."))
            declared = re.search(r"(?m)^package[ \t]+(\w+)", Path(tree, *path.parts).read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if declared is None or declared.group(1) == "main" or "internal" in inside.parts:
            continue
        target = shell["module"] + ("/" + inside.as_posix() if inside.parts else "")
        if target not in packages:
            packages.append(target)
    if not packages:
        return text
    return text.replace('import "testing"\n', 'import (\n\t"testing"\n\n' + "".join(
        '\t_ "%s"\n' % target for target in packages[:MAX_PROBE_PACKAGES]) + ")\n")


def _probe_check(record, name="designed-file-probe"):
    """(Where the file of the run before the sessions stands for the language of ``record`` (a leaf's,
    compiled_designs), from the tree's top; the check ``name`` that builds and runs it with the leaf's
    command.) The job's design step and a trial before a job is submitted make the same check."""
    template = record["test"]
    path = DESIGNED_TESTS + "nanolize_probe/" + languages.get(record["language"]).designed_name("test", "nanolize_probe")
    check, = core._checks([{**copy.deepcopy(template), "name": name, "compare": "exit",
                            "argv": [word.replace("{test_file}", path) for word in template["argv"]],
                            "inputs": sorted({*template.get("inputs", []), path})}])
    return path, check


def _probe_run(tree, record, until=None, files=()):
    """The run before the sessions itself: a file with one passing case (COMPILED_PROBES), written where a
    designed file stands, is built and run in ``tree`` with the command of ``record`` (a leaf's,
    compiled_designs), as a check, and removed again with the directories made for it. (The check's
    result; where the file stood, from the tree's top; whether ``until`` was over when the run ended.)
    ``files``: the own source files of the leaves that are about to be asked, for a language whose build
    compiles only what a file uses of the project (_probe_text)."""
    path, check = _probe_check(record)
    at = Path(tree, *PurePosixPath(path).parts)
    made = [directory for directory in reversed(at.parents) if not directory.exists()]
    at.parent.mkdir(parents=True, exist_ok=True)
    try:
        at.write_text(_probe_text(record, tree, files), encoding="utf-8")
        if until is not None and math.isfinite(until):
            # The build ends with the time rounds may start in, as the run does: a first build that takes
            # longer than that leaves no time for a designer either.
            check = {**check, "_until": time.monotonic() + max(1.0, until - time.time())}
        result, = core._run_checks(Path(tree), [check], {})
    finally:
        at.unlink(missing_ok=True)
        for directory in reversed(made):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
    return result, path, until is not None and time.time() >= until


def _probe_once(tree, record, until=None, files=()):
    """(Why no designed file of a compiled language could run where the job's checks run, as a runner
    failure's status, or None; one sentence that says it, or None). Asked before a designer's session is
    spent, of the run in ``tree`` (_probe_run). The first build of a tree is the project's own build, and
    what it compiled every later check of the tree builds on.

    TOOLCHAIN_MISSING where the programs that build the language are not there (verification says
    which), BUILD_FAILED where the build gave no program (the project does not build with its build
    shell, or not in its time: the compiler's places are in the sentence), NOT_COLLECTED where the
    program ran and its case did not pass or was not reported. (None, None) where the case passed, and
    where ``until`` (epoch seconds: the time the design's rounds may start in) cut the run short: that
    says nothing, and no round starts for these leaves either."""
    language = record["language"]
    result, path, late = _probe_run(tree, record, until, files)
    outcome = core.build_outcome(result)
    said = "No test is designed for the capabilities of " + language + " source: "
    if outcome == "unavailable":
        missing = [str(item) for item in (result.get("build") or {}).get("missing") or ()]
        return TOOLCHAIN_MISSING, (said + "the programs that build a designed file of that language are not there where "
                                   "the job's checks run" + (" (missing: " + ", ".join(missing[:MAX_NAMED]) + ")" if missing else "")
                                   + ". Put them on the PATH of the project's own checks of that language (their env), "
                                   "which a designed file is built with. These capabilities stay what they are without "
                                   "designed tests: their own checks count as before.")
    if outcome is not None:
        if late and outcome == "timed_out":
            return None, None
        return BUILD_FAILED, (said + "a file with one passing case at " + path + " did not build against the original "
                              "with the project's build shell (" + _build_note(result) + "). Correct the manifest's "
                              "build_shells entry of that language, or the environment of the project's own checks "
                              "that a designed file is built with. These capabilities stay what they are without "
                              "designed tests: their own checks count as before.")
    passed, shown, _ = collected(result)
    if passed or late and result.get("status") == "timed_out":
        return None, None
    return NOT_COLLECTED, (said + "a file with one passing case at " + path + " was built with the project's build "
                           "shell, and " + shown + ". These capabilities stay what they are without designed tests: "
                           "their own checks count as before.")


def _lacking_named(result, lacking, tree=None):
    """Which of ``lacking`` (the original's files that an edition's tree does not hold) the failed build of
    ``result`` named, by its places' sentences (or what the toolkit said of the tree, or the end of what the
    build said, where no place was named):

    - the files whose path it names, and those of which it names the directory and the file's own name (CMake
      says of a directory that it does not contain a CMakeLists.txt file);
    - where it names none so: the directories it names of which ``tree`` holds nothing at all (CMake says of
      a directory it was to add that it is not there), each as ``<directory>/``; not asked without ``tree``,
      and never of a directory the tree has files of, whose other missing files the build did not ask for;
    - where it names none so either: the files whose path ends with a name it gives (a compiler names a
      header as it was included).

    [] for a build whose words name none."""
    build = result.get("build") if isinstance(result, dict) and isinstance(result.get("build"), dict) else {}
    # What the build said, without the files its places lie in: those it read, and they are there.
    said = " ".join([str(place.get("word") or "") for place in build.get("places") or () if isinstance(place, dict)]
                    + [str(build.get("error") or ""), str(build.get("said") or "")])
    # A path as a compiler writes it (<root>/src/../data/table.txt) is the path from the tree's top.
    words = set(re.findall(r"[^\s\"'`()<>,;:]+", said.replace("<root>/", "")))
    words |= {word.rstrip(".") for word in words}
    words |= {PurePosixPath(os.path.normpath(word)).as_posix().lstrip("/") for word in words if "/" in word}
    lacking = sorted(lacking)
    found = [name for name in lacking if name in words or (
        PurePosixPath(name).name in words and PurePosixPath(name).parent.as_posix() in words - {"."})]
    if not found and tree is not None:
        gone = sorted({parent.as_posix() for name in lacking for parent in PurePosixPath(name).parents} - {"."})
        found = [name + "/" for name in gone if (name in words or name + "/" in words)
                 and not os.path.lexists(os.path.join(str(tree), *PurePosixPath(name).parts))]
        found = [name for name in found if not any(name.startswith(other) for other in found if other != name)]
    if not found:
        found = [name for name in lacking if any("/" in word or "." in word for word in words if name.endswith("/" + word))]
    return found


def _build_shown(result):
    """What a failed build of ``result`` said, for a sentence: the compiler's places (_build_note) and, where
    no compiler named a place, what the toolkit said of the tree, or the end of what the build said."""
    build = result.get("build") if isinstance(result, dict) and isinstance(result.get("build"), dict) else {}
    shown = _build_note(result)
    if not build.get("places"):
        if build.get("error"):
            shown = " ".join(str(build["error"]).split())[:MAX_NAME * 2]
        elif build.get("said"):
            shown += "; it said last: " + str(build["said"])[-MAX_NAME * 3:]
    return shown


def _first_named(names):
    """The first MAX_NAMED of ``names``, and how many more there are."""
    names = list(names)
    return ", ".join(names[:MAX_NAMED]) + (" and %d more" % (len(names) - MAX_NAMED) if len(names) > MAX_NAMED else "")


def _edition_answer(result, path, language, lacking, tree=None):
    """What the run in an edition's tree says (``result``, ``path``: _probe_run's; ``lacking``: the original's
    files that the tree does not hold), as (built, status, sentence): (False, EDITION_BUILD_FAILED, why)
    where the build gave no program there; (True, None, None) where it gave one; (None, None, None) where
    nothing is known of it (the toolchain was not there, the build ran out of its time). The toolchain
    and the case are known from the run on the original: only the build is asked here.

    The sentence says that the edition lacks a file only where the build's own words name one of the files
    the tree lacks (_lacking_named, with ``tree``: the edition's tree, while it stands): it then names it,
    and says that the manifest has to carry it. A build
    that failed there and named none of them is said as that, with what it said last and the files the tree
    lacks: why it failed is then not known, and nothing is asserted of a missing file."""
    outcome = core.build_outcome(result)
    if outcome != "failed":
        return (True if outcome is None else None), None, None
    shown = _build_shown(result)
    said = ("No test is designed for the capabilities of " + language + " source: a file with one passing case at " + path
            + " builds against the original with the project's build shell, and not in a tree that holds what a "
            "candidate of this selection holds (" + shown + "). ")
    named = _lacking_named(result, lacking, tree)
    if named:
        said += ("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                 "build named " + _first_named(named) + ". A file of the original that no selected capability owns is in no "
                 "candidate unless the manifest carries it: put what the build reads there under the manifest's carry (a "
                 "template that the build fills in, a build file of a source directory, a list of sources), or every "
                 "candidate fails every designed check, the original's own code too. ")
    else:
        said += ("Why the build fails there is not known from what it said: it names none of the %d files of the original "
                 "that are not in that tree (%s). Where the build reads a file of the original that no selected capability "
                 "owns, the manifest has to carry it; a file that the original's preparation makes is none to carry: a "
                 "candidate's own preparation makes it. "
                 % (len(lacking), _first_named(sorted(lacking, key=lambda name: (name.count("/"), name)))))
    return False, EDITION_BUILD_FAILED, said + ("These capabilities stay what they are without designed tests: their own "
                                                "checks count as before.")


def _edition_tree(tree, commit, plan, place, timeout=120):
    """Make the new directory ``place`` the tree that a candidate of ``plan`` is when its author has written
    the original's own files: an export of ``commit`` of the repository ``tree`` in which the step that makes
    a job's candidate of an author's files (rewrite.integrate, which a job's save calls) has put the files
    of the selection that an author is asked for in the place of the implementation. What that step keeps
    is what it keeps in a job: the files the seal protects and the manifest carries (read as a trial's
    reduced tree reads them before any baseline exists, execution_readiness._held), the build and lock
    files of an ecosystem the original declares, and the directories nanolize never reads. Every other
    file of the original is gone, as from a candidate: one that no selected capability owns too.

    What an author is asked for is the selection's source files and, with them, the project's dependency
    files (what repository.classify calls so: a crate's Cargo.toml and Cargo.lock, a package's
    pyproject.toml, a Makefile), as the original has them: a candidate starts empty, nothing but an
    ecosystem's own table makes such a file the verifier's (a Go module's go.mod is; a crate's manifest is
    not), and an author who writes a crate writes its manifest. The step takes of them what it takes of
    an author's (a file that it refuses is laid out no second time), so that a build which fails in the
    tree fails for a file that no author is asked for.

    The original's files that the tree does not hold, as a set; None where it cannot be said what a
    candidate holds (the seal would refuse this plan, the selection leaves an author no file, Git gives
    no answer, a file cannot be copied): nothing is asked of such a tree. ``place``'s parent is the
    caller's own directory: the files an author is asked for are laid out beside ``place`` for the step."""
    from . import rewrite
    from .capabilities import carried_paths
    from .execution_readiness import _held, _input_names
    from .leaf_assignment import designed_places
    from .repository import classify as classify_path
    from .repository import submodule_entries, write_commit_tree

    def files(root):
        return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() or path.is_symlink()}

    place, authoring = Path(place), Path(place).parent / (Path(place).name + "-authoring")
    try:
        checks = list({check["name"]: check for check in scoped._all_checks(plan)}.values())
        held = _held(tree, plan, checks, _input_names(tree, checks))
        if held is None:
            return None
        place.mkdir()
        write_commit_tree(Path(tree), commit, place, timeout=timeout)
        before = files(place)
        selection = plan.get("selection") if isinstance(plan.get("selection"), dict) else {}
        asked = {name for name in selection.get("retained_files") or () if isinstance(name, str)} - held
        beside = {name for name in before - held - asked if classify_path(name) == "dependency"}

        def lay(names):
            shutil.rmtree(authoring, ignore_errors=True)
            for name in sorted(names):
                source = place / name
                if source.is_file() and not source.is_symlink():
                    (authoring / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, authoring / name)
            return authoring.is_dir()

        def made(names):
            rewrite.integrate(authoring, place, sorted(held), carried=carried_paths(plan), restore=False,
                              submodules=submodule_entries(tree, commit, timeout=timeout, strict=True),
                              designed=designed_places(plan))
            return before - files(place)

        if not lay(asked) or not lay(asked | beside):
            return None
        try:
            return made(asked | beside)
        except rewrite.NoImplementationFiles:
            return None
        except rewrite.GeneratedOutputRejected as refused:
            # A dependency file that the step takes from no author (a test by its place, a path the verifier
            # owns): laid out without it. Nothing of the tree was changed by the call that refused.
            unwanted = {name for names in refused.reasons.values() for name in names}
            if not unwanted or unwanted - beside or not lay(asked | (beside - unwanted)):
                return None
            return made(asked | (beside - unwanted))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None
    finally:
        shutil.rmtree(authoring, ignore_errors=True)


def lend_edition(source, place, prepared=None):
    """Lend the tree ``place``, which holds what a candidate holds (_edition_tree), what the tree ``source`` of
    the original holds beside its commit: the native binaries a build left there and, with ``prepared`` (a
    baseline's record of them), the entries the original's preparation left beside the source: a generated
    header, a built table. A job's design lends its own tree so and every export a leaf is knocked out in
    (leaf_test_validity._lend_built: the same call). No candidate takes such a file from the original, and
    none is one a manifest carries: a candidate's own preparation makes it. Without it a build shell that
    needs what a preparation makes would fail in the tree for a reason no candidate fails for."""
    from .leaf_test_validity import _lend_built
    _lend_built(source, place, prepared)


def _edition_probe(tree, commit, plan, record, until=None, files=(), prepared=None):
    """Whether the file of the run before the sessions builds in a tree that holds what a candidate of
    ``plan`` holds, as (built, status, sentence): asked once it passed on the original (_probe_once), of the
    same file, built once more in such a tree (_edition_tree, made of ``commit`` of ``tree`` BESIDE ``tree``
    and removed again: the run is a check, and a check executor runs it on another machine, which reads the
    storage ``tree`` lies on and has no part in this machine's temporary directory; made there, the build
    on a compute node found no tree, and every design of the language ended for a file that "does not
    exist"). The build shell is the same for the original and for
    every candidate, and the original holds files that a candidate does not: where the build needs one of
    them the original passes every step before the rewrite and every candidate fails.

    (False, EDITION_BUILD_FAILED, the sentence) where it does not build there; (True, None, None) where it
    does, and for a tree that holds every file of the original; (None, None, None) where nothing is known:
    no such tree can be made, ``until`` leaves no time for it, the build did not end. What a reader asks
    that would refuse a designed file for not building in such a tree: only where this is True is the
    file's own build there the file's.

    ``prepared``: what the job's baseline recorded of the entries the original's preparation left beside the
    source, which ``tree`` was lent: the tree of the second build is lent them from it (lend_edition)."""
    import tempfile
    from . import check_sandbox
    if until is not None and time.time() >= until:
        return None, None, None
    left = 120 if until is None or not math.isfinite(until) else max(1.0, until - time.time())
    with tempfile.TemporaryDirectory(prefix="nanolize-edition-", dir=Path(tree).resolve().parent) as directory:
        lacking = _edition_tree(tree, commit, plan, Path(directory) / "tree", timeout=left)
        if not lacking:
            return (None if lacking is None else True), None, None
        try:
            lend_edition(tree, Path(directory) / "tree", prepared)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return None, None, None
        # The tree is neither the original's nor a candidate's: its checks have a cache directory of their own.
        with check_sandbox.sided("edition", plan.get("manifest")):
            result, path, _ = _probe_run(Path(directory) / "tree", record, until, files)
        return _edition_answer(result, path, record["language"], lacking, Path(directory) / "tree")


# A trial before a job is submitted asks the same of a candidate's tree, and goes on where a job's design
# stops: it adds the files the build named from the original and builds again, so that a host learns every
# file its manifest has to carry in one answer and not one file a job.
EDITION_ROUNDS = 40    # how often a trial adds what a build named and builds again


def edition_rounds(root, checks, original, path, text, lacking, limit, rounds=EDITION_ROUNDS):
    """Find the files a candidate's tree lacks for a designed file to build in it, where the checks run (a
    trial's batch on a node calls this, check_worker.FUNCTIONS; a trial whose checks run on this machine calls
    it here). ``root`` is a tree that holds what a candidate holds (_edition_tree); ``lacking`` the original's
    files it does not hold; ``original`` a tree of the original to take them from; ``path``, ``text`` and
    ``checks[0]`` the file with one passing case and its check (a trial's probe).

    The file is built in ``root``. Where the build gives no program and its own words name files that the
    tree lacks (_lacking_named: a file by its path or by the name it was included by, a directory of which
    the tree holds nothing), those are copied from the original and the file is built again: a build
    system that stops at its configuration stops there each time, and what was compiled stays compiled.
    That ends where the build gives a program, where it fails and names no file the tree lacks (nothing more
    is known then), after ``rounds`` builds or ``limit`` seconds.

    ``{"built": True | False | None, "added": [the files that were added, in the order the builds named
    them], "rounds": the builds that were made, "seconds"}``: ``built`` true where the file built at the
    end (with ``added`` carried, a candidate builds); false where a build failed and named nothing to add,
    with ``shown``, what that build said; None where it is not known, with ``reason``: ``rounds``,
    ``time_ended``, or how the last build ended without a verdict (``timed_out``, ``unavailable``)."""
    begun = time.monotonic()
    deadline = begun + float(limit)
    root, original, check, lacking = Path(root), Path(original), dict(checks[0]), set(lacking)
    at = root.joinpath(*PurePosixPath(path).parts)
    made = [directory for directory in reversed(at.parents) if not directory.exists()]
    at.parent.mkdir(parents=True, exist_ok=True)
    answer, added, built = {}, [], 0
    try:
        at.write_text(text, encoding="utf-8")
        while True:
            if built >= rounds or deadline - time.monotonic() < 1:
                answer = {"built": None, "reason": "rounds" if built >= rounds else "time_ended"}
                break
            result, = core._run_checks(root, [{**check, "_until": deadline}], {})
            built += 1
            outcome = core.build_outcome(result)
            if outcome != "failed":
                answer = {"built": True} if outcome is None else {"built": None, "reason": outcome}
                break
            named = [name for found in _lacking_named(result, lacking, root)
                     for name in (sorted(item for item in lacking if item.startswith(found)) if found.endswith("/") else [found])]
            took = []
            for name in named:
                source, target = original.joinpath(*PurePosixPath(name).parts), root.joinpath(*PurePosixPath(name).parts)
                if source.is_symlink() or not source.is_file() or target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                took.append(name)
            if not took:
                answer = {"built": False, "shown": _build_shown(result)}
                break
            lacking.difference_update(took)
            added.extend(took)
    finally:
        at.unlink(missing_ok=True)
        for directory in reversed(made):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
    return {**answer, "added": added, "rounds": built, "seconds": round(time.monotonic() - begun, 1)}


MAX_GROUPED = 5  # more files of one directory than this are said as the directory and their number


def carry_groups(names):
    """``names`` (paths) as a host reads them: each by itself, and where more than MAX_GROUPED lie in one
    directory, that directory with their number (``cmake/ (12 files)``); in the order of the paths."""
    by_directory = {}
    for name in sorted(names):
        by_directory.setdefault(PurePosixPath(name).parent.as_posix(), []).append(name)
    shown = []
    for directory, files in sorted(by_directory.items()):
        shown.extend(files if len(files) <= MAX_GROUPED or directory == "." else ["%s/ (%d files)" % (directory, len(files))])
    return shown


def edition_answer(entry, found):
    """A trial's entry of a compiled language (_compiled_answer's, ``designed`` true: the file built against
    the original) with what the trial found in a candidate's tree (``found``: edition_rounds' answer, or
    ``{"tried": False, "reason"}`` where it was not asked): the entry's ``edition``.

    Where the file built there at once, nothing changes. Where it built only after files of the original
    were added, or did not build, a job as the manifest stands would design no test for these leaves
    (EDITION_BUILD_FAILED before any designer): ``designed`` is false with that ``reason``, ``carry`` lists
    every file that was added (the paths to put under the manifest's carry), ``carry_shown`` the same as a
    host reads them (carry_groups), and ``remedy`` says what to do; ``unresolved`` says what the last
    build said where it still failed and named no file the tree lacks, or why the rounds ended."""
    if found.get("tried") is False:
        return {**entry, "edition": {"tried": False, "reason": found.get("reason"),
                                     **({"message": found["message"]} if found.get("message") else {})}}
    added = [name for name in found.get("added") or () if isinstance(name, str)]
    edition = {"tried": True, "built": found.get("built"), "rounds": found.get("rounds"), "seconds": found.get("seconds"),
               "carry": added, "carry_shown": carry_groups(added)}
    if found.get("built") is True and not added:
        return {**entry, "edition": edition}
    if found.get("built") is False:
        edition["unresolved"] = ("With these files added the build still fails in a candidate's tree, and what it "
                                 "said names no file of the original that such a tree lacks: " + str(found.get("shown") or ""))
    elif found.get("built") is None:
        edition["unresolved"] = ("Whether a designed file builds with these files added is not known: the trial "
                                 + {"rounds": "stopped after %s builds" % found.get("rounds"), "time_ended": "ran out of its time",
                                    "timed_out": "ran out of its time in a build", "unavailable": "could not build there"}.get(
                                     found.get("reason"), "ended without a verdict") + ".")
    told = ("Put %d file%s of the original under the manifest's carry: %s. "
            % (len(added), "" if len(added) == 1 else "s", ", ".join(edition["carry_shown"])) if added else "")
    return {**entry, "designed": False, "reason": EDITION_BUILD_FAILED, "edition": edition,
            "remedy": ("A file with one passing case builds against the original and not in a tree that holds what a "
                       "candidate of this selection holds: the build reads files of the original that no selected "
                       "capability owns and the manifest does not carry, and no candidate has them. " + told
                       + ("The trial added each of them and built again until the file built: with that carried a job "
                          "designs for these capabilities. " if found.get("built") is True else edition.get("unresolved", "") + " ")
                       + "The record has every path (designed_tests.compiled: edition.carry)." + COMPILED_TRIAL_LEFT)}


def _compiled_probe(tree, record, until=None, files=(), edition=None):
    """The run before the sessions of a compiled language, whole: (why no designed file of that language can
    be designed for, as a runner failure's status, or None; one sentence that says it, or None). First
    against the original, in ``tree`` (_probe_once: the toolchain, the build with the build shell, the one
    case). Where that passes and ``edition`` is given (a job's design gives it: {"commit": the commit of
    ``tree`` that is the original, "plan": the plan, "prepared": what the tree was lent of the original's
    preparation}), once more in a tree that holds what a candidate of
    the plan holds (_edition_probe): EDITION_BUILD_FAILED where the build needs a file of the original that
    no candidate will have. ``edition`` then says under "built" whether the file built in that tree (True,
    False, or None where nothing is known of it: _edition_probe), for a reader that asks it later."""
    status, said = _probe_once(tree, record, until, files)
    if edition is not None:
        edition["built"] = None
        if status is None:
            edition["built"], status, said = _edition_probe(tree, edition["commit"], edition["plan"], record, until, files,
                                                            edition.get("prepared"))
    return status, said


# ---- before a job is submitted: whether its designed files would run (a trial's answer) ------------------

TRIAL_PROBE = "designed-file-probe"  # a trial's item for the usual place; "-2", "-3" ... for what is tried after it
# What a trial's answer is about (its ``note``): a trial is not told the owner's check_validation.
TRIAL_NOTE = ("Tried with the command a job takes from the plan's retained checks where its owner gives none (command). A job "
              "whose check_validation gives a test_template runs its designed files with that command, of which this says nothing.")
# The same where the runs are of the command that a job gives the leaves of TypeScript and JavaScript source beside
# its Python leaves (_runner_probes' ``own``).
TRIAL_NOTE_OWN = ("Tried with the command a job gives the selection's capabilities of TypeScript and JavaScript source "
                  "beside its Python capabilities: that of the first retained check that starts their test runner "
                  "(command). leaves names those capabilities alone. The designed files of the others run with the "
                  "job's command for one pytest file, of which this says nothing.")
MAX_TRIAL_PLACES = 4  # the places beside DESIGNED_TESTS that one trial tries, over all the selected leaves


def _runner_probes(plan, tree):
    """What a trial of ``plan`` runs, in its copy ``tree`` of the original, to say before a job is
    submitted whether a designed test file would be collected, and where; None where the question
    does not arise: no command for a designed file can be taken from the plan's retained checks (a
    job then designs with its owner's command, which a trial is not told, or not at all), the
    command runs pytest, which runs the file it is given, or no selected leaf would be asked for
    files of this runner.

    ``{"runner", "command", "leaves", "probes"}``: the test runner the command starts, the command,
    the selected leaves such a design can ask ({leaf: its places after DESIGNED_TESTS, in order}:
    places) and the runs, each ``{"place", "path", "text", "check"}``: a file with one passing test
    at ``path`` and the check that runs it, as the job's own first run of a design makes them
    (_ran). The leaves are those a job could give a designer: not one the manifest carries with a
    reason that designs no test, not one of another ecosystem than the command's, and not an
    internal capability of a graph-contract manifest, which needs no test of its own
    (leaf_coverage). Which of them the freeze leaves without a valid test is not known before it.
    One kind of leaf is listed here although a job asks no designer for it: a leaf of a
    graph-contract manifest whose contract fixes no export a designed file could take up
    (design_tests' NO_EXPORT, decided from the contract's statements, which a trial does not read).
    Of such a leaf a trial may say that it has no place, and the job then says no_export_in_contract.

    The first run is of DESIGNED_TESTS. The others carry ``_unless`` with the first one's name:
    they are needed only where that one does not pass (check_trial.trial_items). For Jest the
    second is the same place with the pattern in Jest's other word (_other_pattern); for a runner
    that takes its patterns from a configuration alone (PLACED_BY_CONFIGURATION) they are the
    leaves' other places, MAX_TRIAL_PLACES at most, in the order of the leaves. With ``absent``
    in the place of the runs where the runner the command names is not installed (runner_absent).

    Each run's file has a name of its own (_trial_file). A trial writes all of them into its copy
    before it runs any, and vitest takes the path it is given as a part of a path: with one name
    for all, the run of a place that is not collected ran the file of a collected place whose
    path ends with it (``lib/t/`` and ``packages/x/lib/t/``), and the trial gave a leaf a place the
    job's own design, which has one file in the tree at a time, then did not.

    The leaves that a job asks with a command of their own, which is not the one command
    (execution._own_templates: the leaves of TypeScript and JavaScript source in a selection that
    holds Python, whose command is the vitest or Jest of a retained check), are asked the same
    question with that command, as the job's design step asks it before it starts their designers:
    where the one command runs pytest files or there is none, the runs are of their command and
    ``own`` says so (the answer's note then names it); where the one command is that runner's
    already, they stand among its leaves."""
    from . import execution
    from .capabilities import carried_undesigned
    template, own = execution._test_template(plan, None), execution._own_templates(plan, None)
    kind = designed_for(_template(template)) if template is not None else None
    apart = bool(own) and kind in (None, ecosystems.PYTHON)  # the question arises for the leaves' own command alone
    if apart:
        template = next(iter(own.values()))  # one command for all of them: that of the first retained check
    if template is None:
        return None
    template = _template(template)
    kind = designed_for(template)
    if kind == ecosystems.PYTHON:
        return None
    runner, lent = form_of(template)["runner"], plan["manifest"].get(dependencies.FIELD) or ()
    never = {*carried_undesigned(plan["manifest"]), *graph_contract.internal(plan["manifest"])}
    nodes = {node["id"]: node for node in plan["capabilities"]}
    leaves = {leaf: (places(plan, leaf, tree, kind) if runner in PLACED_BY_CONFIGURATION else [])
              for leaf in selected_leaves(plan) if leaf not in never and (
                  leaf in own or not apart and asked(nodes[leaf].get("files") or (), kind))}
    if not leaves:
        return None
    found = {"runner": runner, "command": list(template["argv"]), "leaves": leaves, **({"own": True} if apart else {})}
    absent = runner_absent(template, tree, lent)
    if absent is not None:
        return {**found, "absent": absent, "probes": []}
    jest = runner == "jest"

    def probe(number, place, command):
        path = _trial_file(place, number, jest)
        check, = core._checks([{**copy.deepcopy(command), "name": TRIAL_PROBE + ("-%d" % number if number > 1 else ""),
                                "compare": "exit", "argv": [word.replace("{test_file}", path) for word in command["argv"]],
                                "inputs": sorted({*command.get("inputs", []), path}),
                                **({dependencies.ON_CHECK: list(lent)} if lent else {})}])
        return {"place": place, "path": path, "text": PROBE_JEST if jest else PROBE,
                "check": {**check, **({"_unless": TRIAL_PROBE} if number > 1 else {})}}
    probes = [probe(1, DESIGNED_TESTS, template)]
    other = _other_pattern(template) if jest and _file_misplaced(template["argv"]) is None else None
    if other is not None:
        probes.append(probe(2, DESIGNED_TESTS, other))
    further = list(dict.fromkeys(place for offered in leaves.values() for place in offered))[:MAX_TRIAL_PLACES]
    probes.extend(probe(number, place, template) for number, place in enumerate(further, len(probes) + 1))
    return {**found, "probes": probes}


def _trial_file(place, number, jest=False):
    """The path of the file a trial's run ``number`` runs under ``place``: the job's own
    (PROBE_NAME, PROBE_JEST_PATH) with the run's number in its name, so that no run's path is a
    part of another's."""
    name, suffix = (PROBE_JEST_PATH[len(DESIGNED_TESTS):] if jest else PROBE_NAME).split(".", 1)
    return place + name + "_" + str(number) + "." + suffix


# What a trial's answer says where it does not know (its ``next_step``): nothing is to be done for it.
TRIAL_UNKNOWN = ("Not known from this trial (tried says why a run was not made). Nothing is to be done for it before "
                 "Submit: the job's design step makes the same runs before it asks any designer, one event says where "
                 "the designed files stand (designed_tests_placed), a leaf without a place gets a not_collected "
                 "failure in designed-tests.json, and what no check of its own then verifies is settled by "
                 "untested_capabilities.")


def _runner_answer(design, results=None, untried=None):
    """What a trial's record says of the designed tests (its ``designed_tests``), from trial_probes'
    ``design`` and the brief results of its runs, in their order (``results``; None where they did
    not run, ``untried`` then says why, as an item that was not tried does: ``reason`` and what the
    scheduler said):

    - ``runner``, ``command``: the test runner a job of this plan runs a designed file with, and the
      command it takes from the plan's retained checks; ``note`` says that this is the command the answer is
      about, and that a job whose owner gives a test_template runs another, which a trial is not told
      (or, where the runs are of the command of the leaves that are asked with one of their own, which
      leaves those are and that the others' files run with the job's pytest command: TRIAL_NOTE_OWN);
    - ``collected``: true where a file of a designed test is collected and passes for every selected
      leaf such a design can ask, false where at least one leaf has no place in which it is, null
      where that is not known (nothing ran, or a leaf's places were not all tried);
    - ``place``: where every leaf's files stand, where that is one directory (DESIGNED_TESTS for a
      project that collects it); ``leaves``: for each leaf its place, null where it has none or
      where it is not known which (``not_known`` then lists the leaf: a place before its first
      collected one was not tried, and the job takes the first that is collected, or none of its
      places was collected and one was not tried);
    - ``tried``: each run, ``{"place", "outcome"}`` with ``collected``, ``not_collected`` (and
      ``shown``, what the run showed) or ``not_tried`` (and ``reason``);
    - ``remedy``, where ``collected`` is false: what a host can do before it submits;
      ``next_step``, where it is null: that nothing is to be done, and where the job says it."""
    answer = {"runner": design["runner"], "command": design["command"],
              "note": TRIAL_NOTE_OWN if design.get("own") else TRIAL_NOTE}
    if design.get("absent"):
        return {**answer, "collected": False, "place": None, "leaves": dict.fromkeys(design["leaves"]), "tried": [],
                "reason": RUNNER_ABSENT, "remedy": absent_said(design["absent"])}
    tried, state = [], {}  # place -> True (a file is collected and passes there), False (it is not), None (not known)
    for position, probe in enumerate(design["probes"]):
        if "language" in probe:
            continue  # the file of a compiled language (_compiled_trial): no place of the runner's
        result = results[position] if results is not None else None
        if result is None or result.get("status") == "not_run":
            why = result or untried or {}
            tried.append({"place": probe["place"], "outcome": "not_tried",
                          **{key: why[key] for key in ("reason", "cause", "message") if why.get(key) is not None}})
            state.setdefault(probe["place"], None)
            continue
        ok, shown, _ = collected(result)
        tried.append({"place": probe["place"], "outcome": "collected" if ok else "not_collected",
                      **({} if ok else {"shown": shown})})
        # One place may have two runs (Jest's two words for its pattern): collected where either passes, and
        # known not to be only where neither run is missing.
        state[probe["place"]] = True if ok or state.get(probe["place"]) else (
            None if probe["place"] in state and state[probe["place"]] is None else False)
    usual = state.get(DESIGNED_TESTS)
    # A leaf's place: DESIGNED_TESTS where that is collected, else the first of its own places that is, as the
    # job takes it: known only where the usual place and every place of the leaf before it were tried and are
    # not collected. A leaf has no place where the usual one and all its own were tried and none is collected.
    leaves, somewhere, lacking, unknown = {}, set(), [], []
    for leaf, offered in design["leaves"].items():
        if usual:
            leaves[leaf] = DESIGNED_TESTS
            somewhere.add(leaf)
            continue
        first = next((index for index, place in enumerate(offered) if state.get(place)), None)
        settled = usual is False and all(state.get(place) is False for place in (offered if first is None else offered[:first]))
        leaves[leaf] = offered[first] if first is not None and settled else None
        if first is not None:
            somewhere.add(leaf)
        if not settled:
            unknown.append(leaf)
        elif first is None:
            lacking.append(leaf)
    collected_everywhere = True if len(somewhere) == len(leaves) else False if lacking else None
    stand = set(leaves.values())
    answer.update(collected=collected_everywhere, place=next(iter(stand)) if len(stand) == 1 and None not in stand else None,
                  leaves=leaves, tried=tried, **({"not_known": unknown} if unknown else {}))
    if collected_everywhere is None:
        answer["next_step"] = TRIAL_UNKNOWN
    if collected_everywhere is False:
        answer["remedy"] = (
            "A job would design no test for the leaves without a place (leaves: null). The project's configuration of "
            + design["runner"] + " collects test files by patterns that hold none of the places tried, and "
            + ("Jest was given the directory and the pattern in both of its words: give check_validation "
               "test_template a command with a --roots for each root of the project's own configuration beside --roots "
               + DESIGNED_TESTS.rstrip("/") + ", or the project's own script that starts Jest. " if design["runner"] == "jest" else
               "it takes its patterns from a configuration alone. Before Submit: map to such a leaf a retained check that "
               "names a test file, or a directory of test files, which the project's own configuration collects (a job "
               "puts the leaf's designed files into a directory " + DESIGNED_DIRECTORY + "/ beside it); or, where the "
               "repository itself holds a configuration of the runner whose include holds one of the places, give "
               "check_validation test_template a command that names it with --config. ")
            + "Where neither can be done, set check_validation design false: such a leaf then has only its own checks, "
            "and one that no check of it verifies is settled by untested_capabilities (drop, keep or rewrite).")
    return answer


# What a trial's answer says of a compiled language where its run was not made or says nothing (``next_step``).
COMPILED_TRIAL_UNKNOWN = ("Not known from this trial (reason says why the run was not made or did not end). Nothing is to "
                          "be done for it before Submit: the job's design step builds the same file before it asks any "
                          "designer of that language, and a leaf it cannot design for gets a failure in "
                          "designed-tests.json that says why (toolchain_not_available, build_failed_on_original).")
# What a host can do where a trial's file of a compiled language was not designed for, by the reason.
COMPILED_TRIAL_REMEDY = {
    TOOLCHAIN_MISSING: "The programs that build a designed file of this language are not there where the job's checks "
                       "run. Give the project's own checks of this language, in their env, a PATH with the toolchain "
                       "and every variable it reads: a designed file is built with the environment of the first such "
                       "check.",
    BUILD_FAILED: "A file with one passing case did not build against the original with the project's build shell "
                  "(shown: what the build said last, the compiler's places among it). Correct the manifest's "
                  "build_shells entry of this language, or the environment of the project's own checks that a "
                  "designed file is built with.",
    NOT_COLLECTED: "A file with one passing case was built with the project's build shell, and its case did not pass "
                   "or was not reported (shown).",
}
COMPILED_TRIAL_LEFT = (" As it stands a job designs no test, no scenario file and no benchmark for these capabilities, "
                       "and nothing is knocked out under their checks: they count by the checks the manifest maps to "
                       "them.")


def _compiled_trial(plan, tree):
    """What a trial of ``plan`` builds and runs in its copy ``tree`` of the original to say before a job is
    submitted which leaves of a compiled language the job will design for; None for a selection without
    such a leaf.

    ``{"languages": {language: [leaves]}, "without_shell": {language: [leaves]}, "unreached": {leaf:
    why}, "probes": [...]}``:
    the leaves a job gives a designer of their own language (compiled_designs with the tree, as the
    job's design step reads it; not a leaf the manifest carries with a reason that designs no test,
    not an internal capability of a graph contract), the leaves of such a language that the job has no
    build shell for (execution_readiness._unshelled, read with the tree), those whose own source no
    knockout reaches (compiled_unreached: no file of their language is designed for them), and for each language of the
    first a run, ``{"language", "place", "path", "text", "check"}``: the file with one passing case
    that the design step builds before it asks any designer of the language (_probe_check,
    _probe_text), with the leaf's command. Its time limit is the build's: a trial's item is ended
    with its check's limit, and the first build of a tree is the project's own."""
    from .capabilities import carried_undesigned
    from .execution_readiness import _unshelled
    never = {*carried_undesigned(plan["manifest"]), *graph_contract.internal(plan["manifest"])}
    records = {leaf: record for leaf, record in compiled_designs(plan, tree).items() if leaf not in never}
    spoken, probes = {}, []
    for leaf in sorted(records):
        spoken.setdefault(records[leaf]["language"], []).append(leaf)
    owned = own_sources(plan) if spoken else {}
    for language, leaves in sorted(spoken.items()):
        record = records[leaves[0]]
        path, check = _probe_check(record, TRIAL_PROBE + "-" + language)
        probes.append({"language": language, "place": DESIGNED_TESTS, "path": path,
                       "text": _probe_text(record, tree, [name for leaf in leaves for name in owned.get(leaf, ())]),
                       "check": {**check, "timeout": max(check["timeout"], core.BUILD_TIMEOUT)}})
    without = {}
    for note in _unshelled(plan, tree):
        said = leaf_languages(plan)
        for leaf in note["capabilities"]:
            if leaf not in never:
                without.setdefault(said[leaf], []).append(leaf)
    unreached = {leaf: entry for leaf, entry in compiled_unreached(plan, tree).items() if leaf not in never}
    if not spoken and not without and not unreached:
        return None
    return {"languages": spoken, "without_shell": without, "unreached": unreached, "probes": probes}


def _compiled_answer(design, results=None, untried=None):
    """What a trial's record says of the selected leaves of a compiled language (``compiled`` of its
    ``designed_tests``), from trial_probes' ``design`` and the brief results of its runs: a list, an
    entry a language and an outcome, ``{"language", "leaves", "designed"}``:

    - ``designed`` true: the file with one passing case was built against the original with the
      language's command and its case passed, so a job gives these leaves a designer of their language;
    - false, with ``reason`` and ``remedy``: ``no_build_shell`` (the job has no build shell for the
      language: what a host writes), ``knockout_units_missing`` or ``knockout_units_unavailable`` (no
      knockout reaches the source these leaves own: compiled_unreached, with what it says of the first
      of them), TOOLCHAIN_MISSING (the programs that build it are not there where
      the checks run), BUILD_FAILED (the file did not build against the original: ``shown`` has what
      the build said last), NOT_COLLECTED (it was built and its case did not pass);
    - null, with ``reason`` and ``next_step``: the run was not made, or ran out of its time."""
    from . import compiled as toolkits
    from .execution_readiness import _BUILD_SHELLS
    found = []
    for language, leaves in sorted(design["compiled"]["without_shell"].items()):
        found.append({"language": language, "leaves": leaves, "designed": False, "reason": "no_build_shell",
                      "remedy": "The job has no build shell for this language. " + _BUILD_SHELLS[language][1] + COMPILED_TRIAL_LEFT})
    apart = {}  # (language, reason) -> the leaves whose own source no knockout reaches
    for leaf, entry in sorted((design["compiled"].get("unreached") or {}).items()):
        apart.setdefault((entry["language"], entry["reason"]), []).append(leaf)
    for (language, reason), leaves in sorted(apart.items()):
        found.append({"language": language, "leaves": leaves, "designed": False, "reason": reason,
                      "remedy": design["compiled"]["unreached"][leaves[0]]["detail"]})
    for position, probe in enumerate(design["probes"]):
        if "language" not in probe:
            continue
        entry = {"language": probe["language"], "leaves": design["compiled"]["languages"][probe["language"]]}
        if not entry["leaves"]:
            continue  # every leaf of the language is one no knockout reaches, as its first build showed (trial_settled)
        result = results[position] if results is not None else None
        if result is None or result.get("status") in ("not_run", "timed_out"):
            why = result or untried or {}
            entry.update(designed=None, reason=why.get("reason") or ("timed_out" if why.get("status") == "timed_out" else None),
                         **{key: why[key] for key in ("cause", "message") if why.get(key) is not None},
                         next_step=COMPILED_TRIAL_UNKNOWN)
        elif collected(result)[0]:
            entry["designed"] = True
        else:
            reason = (TOOLCHAIN_MISSING if result.get("status") == "execution_failed" else
                      BUILD_FAILED if result.get("exit_code") == toolkits.BUILD_FAILED else NOT_COLLECTED)
            shown = [str(result["error"])] if reason == TOOLCHAIN_MISSING and result.get("error") else result.get("output_tail") or []
            entry.update(designed=False, reason=reason, shown=shown, remedy=COMPILED_TRIAL_REMEDY[reason] + COMPILED_TRIAL_LEFT)
        found.append(entry)
    return sorted(found, key=lambda entry: entry["language"])


def trial_probes(plan, tree):
    """What a trial of ``plan`` runs, in its copy ``tree`` of the original, to say before a job is
    submitted what the job's design step would find when it asks its leaves: for the leaves of the
    one command's test runner, whether a designed file is collected, and where (_runner_probes); for
    the leaves of a compiled language, whether the file the step builds before any designer of that
    language is built and passes (_compiled_trial). None where neither question arises.

    The runs of the first as they were, then one a compiled language (each with ``language``), and
    beside ``runner``, ``command`` and ``leaves`` (None, None and {} where the first question does not
    arise) ``compiled``: the leaves by language, and those the job has no build shell for. A plan
    without a leaf of a compiled language has what it always had."""
    found, built = _runner_probes(plan, tree), _compiled_trial(plan, tree)
    if built is None:
        return found
    base = found if found is not None else {"runner": None, "command": None, "leaves": {}, "probes": []}
    return {**base, "probes": [*base["probes"], *built["probes"]],
            "compiled": {"languages": built["languages"], "without_shell": built["without_shell"],
                         **({"unreached": built["unreached"]} if built["unreached"] else {})}}


def trial_settled(design, plan, tree, results=None):
    """trial_probes' ``design`` as the trial's own runs settle it, in place: where the file of a compiled
    language was built in ``tree`` and passed (``results``: the runs of the probes, in their order), the tree
    has its first build, and with it the answer a build shell may not have before one (a CMake shell: which
    source files the configured build compiles). The leaves of that language whose own source no knockout
    reaches are asked again (compiled_unreached), and one that is named now is no leaf of the language a job
    designs for any more: it is among the ``unreached``, with what compiled_unreached says of it, which is
    what the job's design step finds after the same build. A language that keeps no leaf has no entry in
    the trial's answer. Nothing changes where no such file was built, and for a plan without such a leaf."""
    served = (design or {}).get("compiled")
    if not served or not results:
        return design
    built = [probe["language"] for probe, result in zip(design["probes"], results)
             if "language" in probe and isinstance(result, dict) and collected(result)[0]]
    late = compiled_unreached(plan, tree) if built else {}
    for language in built:
        gone = [leaf for leaf in served["languages"].get(language, ()) if leaf in late]
        if gone:
            served["languages"][language] = [leaf for leaf in served["languages"][language] if leaf not in late]
            served["unreached"] = {**(served.get("unreached") or {}), **{leaf: late[leaf] for leaf in gone}}
    return design


def trial_answer(design, results=None, untried=None):
    """What a trial's record says of the designed tests (its ``designed_tests``), from trial_probes'
    ``design`` and the brief results of its runs, in their order (``results``; None where they did not
    run, ``untried`` then says why): what _runner_answer says of the one command's test runner, where
    that question arose, and ``compiled`` (_compiled_answer), where the selection holds leaves of a
    compiled language: which of them a job designs for, which not and why."""
    answer = _runner_answer(design, results, untried) if design.get("runner") else {}
    if design.get("compiled"):
        answer["compiled"] = _compiled_answer(design, results, untried)
    return answer


def _own_packages(tree):
    """The names an ES-module project gives itself (``name`` of the package.json at its root): a designed
    test may import the project by it, whatever it is named like."""
    try:
        name = json.loads((Path(tree) / "package.json").read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError, AttributeError):
        return frozenset()
    return frozenset({name}) if isinstance(name, str) and name else frozenset()


_ROUND = re.compile(r"round-([1-9][0-9]{0,3})\Z")
_UNIT = re.compile(r"(?P<slug>[a-z0-9_]+)(?:-b(?P<batch>[1-9][0-9]{0,3}))?\Z")
MAX_SESSIONS = 200  # designer sessions a page is told of (session_directories): the newest rounds' first


def session_directories(directory, leaves):
    """Where the designer sessions of the design under ``directory`` (design_tests' ``directory``, a
    job's ``design``) keep their records, for a page that shows them while they run:
    ``[(round, leaf, batch, [runner directories])]``, by round, then by name, the newest rounds'
    first when there are more than MAX_SESSIONS. One entry a session of a round as design_tests
    names its workspace: ``round-N/<the leaf's slug>``, and ``...-bK`` for batch K of a leaf with
    many original tests (batch 1 has no suffix). Its runner directories are the designer's own and,
    where a second session finished the files the first one left, that one's (``.../finish``), in
    the order they ran. ``leaves``: the capability ids a name is read back to; a name that is the
    slug of none of them is left out. Names are read and nothing else: no record is opened and
    nothing is written."""
    root = Path(directory)
    by_slug = {_slug(leaf): leaf for leaf in leaves if isinstance(leaf, str)}
    found = []
    try:
        rounds = sorted((int(match.group(1)), entry) for entry in root.iterdir()
                        if (match := _ROUND.match(entry.name)) and entry.is_dir())
    except OSError:
        return []
    for number, entry in reversed(rounds):
        try:
            units = sorted(unit for unit in entry.iterdir() if unit.is_dir())
        except OSError:
            continue
        rows = []
        for unit in units:
            match = _UNIT.match(unit.name)
            leaf = by_slug.get(match.group("slug")) if match else None
            if leaf is None:
                continue
            runners = [path for path in (unit / "runner", unit / "finish" / "runner") if path.is_dir()]
            if runners:
                rows.append((number, leaf, int(match.group("batch") or 1), runners))
        if len(found) + len(rows) > MAX_SESSIONS and found:
            break
        found = rows + found
    return found[-MAX_SESSIONS:]


def _feature_ids(node):
    """The ids a check may name as features of the leaf ``node``: a feature's id, or its label without one."""
    return {feature.get("id", feature["label"]) for feature in node.get("features", [])}


def _offered_features(node):
    """The feature ids a designer is offered for the leaf ``node``: those an answer can hold. The
    schema bounds a label, and an answer that copied a longer id would be invalid as a whole."""
    return sorted(name for name in _feature_ids(node) if len(name) <= _STRINGS["items"]["maxLength"])


def _known_labels(test, leaf, node, manifest):
    """``test`` with the feature and knowledge ids the leaf has, and the others in ``dropped_labels``.

    A label links a check to a feature or a knowledge record for the reports, and the knowledge
    ids of a file say which statements of the contract its reviewer is given beside it (_stated),
    which its designer is told. No other step that makes a test valid evidence (running it, the
    knockout) reads a label. One the leaf does not have cannot stay (the planner refuses such a
    check), and refusing the whole file for it threw away tests for a label, so it is dropped and
    recorded with the test.
    """
    known = {"features": _feature_ids(node), "knowledge_ids": {item["id"] for item in _contracts(manifest, leaf)}}
    dropped = {key: [label for label in dict.fromkeys(test[key]) if label not in known[key]] for key in known}
    return {**test, **{key: [label for label in test[key] if label in known[key]] for key in known},
            **({"dropped_labels": {key: labels for key, labels in dropped.items() if labels}}
               if any(dropped.values()) else {})}


def _proposal_reasons(test, leaf, tree, taken, owned=frozenset(), kind=ecosystems.PYTHON, listed=None, files=(),
                      form=None, place=None):
    """Why a test file of an answer is refused before it runs: its path is none of a designed test of the
    design's ecosystem (``kind``, designed_for) and form (``form``, form_of: a vitest file's name in a design
    of vitest files, a Jest file's in one of Jest files) directly in the leaf's directory (_directory, under
    ``place`` where the leaf's files stand elsewhere than under DESIGNED_TESTS) or is taken, and the rules its text obeys: a pytest
    file's (design_static.static_reasons, with ``owned``, the project's own modules) or, for another
    ecosystem, the rules of a vitest file, which hold for a Jest file as they are
    (design_static_es.static_reasons, with the project's own package).

    ``listed``: what the external contract fixes, where the job has one, in the form of the design's
    ecosystem (graph_contract.names, or es_names for a vitest file), and ``files``: the plan's source,
    for what the two gates make of a listed name (their static_reasons: it is no private name)."""
    reasons = []
    if (not re.fullmatch(re.escape(_directory(leaf, place)) + _test_file(kind, form), test["path"])
            or test["path"] in taken or (tree / test["path"]).exists()):
        reasons.append("invalid_or_taken_path")
    elif _traverses_symlink(tree, test["path"]):
        reasons.append("symlinked_path")  # the repository links the directory elsewhere
    if kind == ecosystems.PYTHON:
        return reasons + _static_reasons(test["content"], owned, listed)
    return reasons + design_static_es.static_reasons(test["content"], _own_packages(tree), test["path"], listed, files, tree)


def _traverses_symlink(tree, path):
    """Whether ``path`` under ``tree`` passes through, or is, a symbolic link."""
    current = Path(tree)
    for part in Path(path).parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _sentence_reasons(text, terms, roots=()):
    """Why ``text``, a sentence a designer wrote that an author is told (what a measured function
    measures), may not be told, in words; [] for one that may. It is bounded plain text as a
    statement of the knowledge is (knowledge's rules: no location of a host or of this run,
    ``roots`` being the directories the caller knows this run uses, no code, no trace), and it
    names no test: no node id and none of ``terms``.

    A node id is ``::`` with a name next to it on either side, at most a quote or backquote
    between them (``path.py::name``, ``Class::method``, ``case[1]::run``, `` `path.py`::name ``,
    ``::name``). An IPv6 literal is none: hex groups around ``::`` with a digit among them
    (``::1``, ``fe80::1``, ``2001:db8::``), or ``::`` alone. A scope path of another language
    (``std::vector``), a slice (``seq[i::step]``) and hex words without a digit (``dead::beef``)
    read as node ids and stay refused.
    """
    try:
        knowledge_text(text, "the sentence", 1500, roots)
    except ValueError as error:
        return [str(error)]  # the reason lets its designer correct the sentence
    group = r"[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*"
    address = re.compile(r"(?<![\w:.])(?=[0-9A-Fa-f:]*\d)(?:" + group + ")?::(?:" + group + r")?(?![\w:])")
    named = re.compile("|".join([r"""[\w\]]['"`]?::|::['"`]?[A-Za-z_]""",
                                 *(r"(?<!\w)" + re.escape(term) + r"(?!\w)" for term in terms if term)]))
    return ["the sentence names a test"] if named.search(address.sub(" ", text)) else []


def _test_terms(sources, *names):
    """Names identifying tests in {path: source}: the test functions and test classes a test runner
    collects from each file (_collected), and ``names``, paths, file names and stems unless plain
    words, which prose uses too."""
    terms, identifiers = set(names), set()
    for path, source in sources.items():
        terms |= {path, Path(path).name, Path(path).stem}
        try:
            identifiers |= _collected(ast.parse(source))
        except (SyntaxError, ValueError, RecursionError):
            pass  # an unparsable file still names its path
    return identifiers | {term for term in terms if not term.isalpha()}


# Scenario files (scenarios): what a designer may write beside its tests.
SCENARIO_FILE = r"scenario_[a-z0-9_]+\.py"


@_told
def _UNSTABLE_NOTE():
    return prompts.render("test_designer.feedback.trial.unstable", functions="%s")


# What the designer of a file that did not repeat is told beside it, when the repeated runs took other hash
# seeds than the first (_trial): what such a run changes, which no run under the one seed shows.
@_told
def _VARIED_NOTE():
    return prompts.text("test_designer.feedback.trial.varied") + " " + prompts.text("test_designer.feedback.trial.varied.order")


# The same for a file that stands for original tests (its ``migrates``): what an original test asserts is not
# loosened to make a file repeat, so its designer is told what to do with the test instead.
@_told
def _VARIED_MIGRATION_NOTE():
    return prompts.text("test_designer.feedback.trial.varied") + " " + prompts.text("test_designer.feedback.trial.varied.migration")


# What the designer of a vitest file that did not repeat is told. Hash seeds are Python's and change nothing a
# vitest file sees, so the note that names them pointed away from the cause: here nothing differs between the
# runs but what no run fixes.
@_told
def _ES_VARIED_NOTE():
    return prompts.render("test_designer.feedback.trial.varied.vitest", runner="vitest")


# The same for a design of Jest files: the fake timers such a file has are Jest's.
@_told
def _JEST_VARIED_NOTE():
    return prompts.render("test_designer.feedback.trial.varied.vitest", runner="Jest")


# Why a scenario file is refused whose run recorded a case that is no scenario function its text defines at its
# top level (_record_scenario), and what its designer is told. The runner calls every function of the file that
# the module binds under a name starting with scenario_, also one bound by an assignment or defined in a block,
# and names the case by the function's own name: any identifier its designer chose, of any length (a name that
# is none makes the run's report no report, scenarios._report), which no gate has read.
# A case is known by its name where the owner looks and where an author is told of a failed one, so every case
# of an accepted file is a function the gates before the run saw.
@_told
def _STRAY_CASES():
    return ("scenario_case_without_function",
            prompts.render("test_designer.feedback.trial.scenario_case_without_function", more="%d"))


def scenario_launch(template):
    """How a scenario file is started, from the owner's command for one test file: what stands before
    ``-m pytest`` when that command starts a Python interpreter (``python -B -m pytest {test_file}``
    gives ``python -B``). None for any other command (pytest's own program, a tool that runs it):
    nothing then says which interpreter imports the project, and no scenario is offered."""
    from .runtime_guard import PYTHON_NAME
    argv = template["argv"]
    position = core.pytest_program(argv)
    if position is None or position < 2 or argv[position - 1] != "-m" \
            or not PYTHON_NAME.fullmatch(re.sub(r"(?i)\.exe$", "", Path(argv[0]).name)):
        return None
    return list(argv[:position - 1])


def _scenario_check(template, launch, leaf, test, suffix):
    """The check of one scenario file: the template's environment, limits and audit, the scenario's
    file as the only thing the command names, and its output compared (scenarios)."""
    return {**{key: copy.deepcopy(value) for key, value in template.items() if key != "argv"},
            "name": "scenario-" + _slug(leaf) + "-" + suffix, "argv": [*launch, test["path"]],
            "inputs": sorted({*template.get("inputs", []), test["path"]}), "test_nodes": [test["path"]],
            "role": "contract", "compare": "output", "scenario": True, "capabilities": [leaf],
            **({"gpus": test["gpus"]} if test.get("gpus") else {}),
            **({"features": list(dict.fromkeys(test["features"]))} if test["features"] else {}),
            **({"knowledge_ids": list(dict.fromkeys(test["knowledge_ids"]))} if test["knowledge_ids"] else {})}


MAX_CUT_NAMED = 20  # scenario functions taken out of a file that the note to its designer names


def _cut_note(cut):
    """What a later session of the leaf reads of the scenario functions taken out of a file (``cut``,
    _usable_scenarios), in the form of a refusal's reasons: a code, then a sentence."""
    named = ", ".join("%s (%s)" % (item["function"][:MAX_NAME], item["reason"]) for item in cut[:MAX_CUT_NAMED])
    return ["scenario_functions_cut", prompts.render(
        "test_designer.feedback.trial.scenario_functions_cut", count="%d" % len(cut),
        functions=named + (", ..." if len(cut) > MAX_CUT_NAMED else ""), limit="%d" % scenarios.MAX_CASE_NAME)]


def _original_tests(plan, migrate):
    """The tests of the original a design knows of, as the ids it holds them under: the ones its
    leaves are given to migrate (``migrate``), the ones the conversion of the original's checks
    decided on, and the test nodes of the plan's checks. Nothing is collected for it."""
    manifest = plan.get("manifest") if isinstance(plan, dict) else None
    manifest = manifest if isinstance(manifest, dict) else {}
    found = [item["test"] for items in migrate.values() for item in items]
    for entry in manifest.get("original_checks") or ():
        tests = entry.get("tests") if isinstance(entry, dict) else None
        found += [test.get("id") for test in tests or () if isinstance(test, dict)]
    for check in manifest.get("checks") or ():
        found += list(check.get("test_nodes") or ()) if isinstance(check, dict) else []
    return found


def _scenario_reasons(test, leaf, tree, taken, owned=frozenset(), tests=(), listed=None):
    """Why a proposed scenario file is refused before it runs: its path, and what its text shows
    (design_static.scenario_reasons: the rules a test file's imports, calls and names obey, its
    own form, and no case named after one of the original's ``tests``; ``listed``: the names of
    the external contract, which are no private names). Each code is followed by the names it is
    about, for the designer who wrote them."""
    reasons = []
    if (not re.fullmatch(re.escape(_directory(leaf)) + SCENARIO_FILE, test["path"])
            or test["path"] in taken or (tree / test["path"]).exists()):
        reasons.append("invalid_or_taken_path")
    elif _traverses_symlink(tree, test["path"]):
        reasons.append("symlinked_path")
    return reasons + design_static.scenario_reasons(test["content"], owned, tests, listed)


CLAIM_LINE = re.compile(r"\s*claim\s*:\s*(\S+)\s*$")  # in the comment above a benchmark of another language: its claim


def _benchmark_functions(content, language=None):
    """The benchmark functions of a benchmark file's text, in the order of the file: [(name, docstring
    or None, what is wrong with its form or None)]; None for text that does not parse. A Python file is
    read by the rules a designed file obeys before it runs (design_static.benchmark_functions, which says
    what the form of a bench_ function is). Of a file of another ``language`` than Python: what its
    language's generator reads in it (benchmark_generators), with the claim a benchmark names itself as a
    fourth part."""
    if not benchmark_generators.of(language).native:
        return benchmark_generators.of(language).benchmarks({"content": content, "language": language})
    return design_static.benchmark_functions(content)


def _borrowed(content, modules):
    """Why a test, scenario or count file that imports from a benchmark file of its leaf is refused
    before it runs (``modules``: those files' module names, bench_<name>): the code and the
    modules it names. A file that does not parse has its own reason.

    A benchmark file is timed in a process of its own and is refused, or vetoed, alone. A file
    that took a helper from it passed its trial beside it and would be published without it,
    though it no longer runs. Refused here, its designer is told in the same round and gives the
    file its own helper, and nothing that was accepted has to run again. (Before, a refused or
    vetoed benchmark file made every accepted test and count file of the design run once more
    together, in what time was left: after a trial that had used its time they were dropped as
    design_deadline, and with a compute node that could not be used the design stopped.) Every
    import of the file is looked at, by the last part of the module it names and by the names it
    takes from one: only a file's own directory is on the path, where the module has that name."""
    if not modules:
        return []
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    found = []
    for node in ast.walk(tree):
        names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                 [node.module or "", *(alias.name for alias in node.names)] if isinstance(node, ast.ImportFrom) else [])
        found += [name.rsplit(".", 1)[-1] for name in names if name.rsplit(".", 1)[-1] in modules]
    found = list(dict.fromkeys(found))
    return ["imports_benchmark_file", "imports: " + ", ".join(found[:MAX_NAMED])] if found else []


def _called_as_tests(content, patterns):
    """Whether the project's ``python_functions`` (``patterns``, as written) take a function of the
    module ``content``: pytest takes a name that starts with one of them, or that one with a
    wildcard matches. A file that does not parse has no function."""
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return any(name.startswith(pattern) or (set("*?[") & set(pattern) and fnmatch.fnmatch(name, pattern))
               for name in names for pattern in patterns)


def _performance_reasons(test, leaf, tree, taken, owned=frozenset(), launch=None, collected=(), called=(), claims=None,
                         listed=None, record=None, place=None):
    """Why a proposed performance file is refused before it runs: its path, the rules a test file's
    imports, calls and names obey, and the form of its kind. Each code is followed by the names it
    is about, for the designer who wrote them.

    A benchmark file (kind "time") holds bench_ functions in the runner's form (_benchmark_functions),
    at most performance.MAX_CASES, and no test; it asserts nothing, so the two codes of a test
    file that ask for a test and an assertion do not apply. It needs a command that starts a
    Python interpreter (``launch``, scenario_launch). A count file (kind "count") is a test
    file. Every function that is measured (a bench_ function, a test of a count file) has a
    docstring of one sentence that names no test, path or code: an author whose code is slower is
    told that sentence. A performance file is refused when pytest runs a file of its name as a
    test file by itself: by its own patterns (a name that ends in ``_test.py``) or by the
    project's ``python_files`` (``collected``). A retained check that runs a directory would then
    run a count file as a behavior test, and a slower candidate would fail behavior acceptance.
    A benchmark file holds no test, so the project's patterns count for it only where the
    project also collects a function of the file as a test (its ``python_functions``,
    ``called``): it would call that function without what its setup_ builds. (Held to the
    project's ``python_files`` alone, no benchmark file could be accepted in a project that
    collects every Python file, under any name its designer may give it.) A count file needs a
    test where a runner looks for one (the module, a Test class of it), each under a name of its own.

    ``claims`` (the claims the file's session was given; None in a job of scope "leaves", for
    which nothing of this paragraph applies): the job measures what the project itself declares.
    A count file is then refused whatever it holds (``count_files_not_offered``). Every bench_
    function of a benchmark file names the claim it measures in the answer's entry of the file
    (``test["claims"]``: [{"function", "claim"}]): one that names none, or one this session was
    not given, is said by name (``benchmark_without_claim``), and so is a file whose functions
    name claims of both devices (``mixed_devices``): a file is measured with a GPU or without.

    ``listed``: the names of the external contract, where the job has one: such a name is no
    private name where the file's imports show it (design_static.static_reasons)."""
    kind, reasons, language = test["kind"], [], test.get("language")
    # The generator of the file's language (benchmark_generators; the test's ``language``, which a leaf of the
    # one command's ecosystem does not name): the native one's rules are those of this function; another has
    # the rules of its own files, and what follows them holds for the benchmarks of every generator.
    row = benchmark_generators.of(language)
    if claims is not None and kind == "count":
        return ["count_files_not_offered", prompts.text("test_designer.feedback.performance.count_files_not_offered")]
    if not row.native:
        if kind == "count" and not row.count_files:
            return ["count_files_not_offered",
                    prompts.text("test_designer.feedback.performance.count_files_not_offered.language")]
        reasons, done = row.gate(test, leaf, tree, taken, record, place)
        if done:
            return reasons
    else:
        named = re.fullmatch(re.escape(_directory(leaf)) + PERFORMANCE_FILE[kind], test["path"])
        if not named or test["path"] in taken or (tree / test["path"]).exists():
            reasons.append("invalid_or_taken_path")
        elif _traverses_symlink(tree, test["path"]):
            reasons.append("symlinked_path")
        if kind == "time" and launch is None:
            reasons.append("benchmarks_not_offered")
        # Said of a file whose name is its kind's: one named otherwise is refused for its path above.
        if named and any(fnmatch.fnmatch(test["path"].rsplit("/", 1)[-1], pattern) for pattern in (
                "test_*.py", "*_test.py", *(collected if kind == "count" or _called_as_tests(test["content"], called) else ()))):
            reasons.append("collected_as_test_file")
        static = _static_reasons(test["content"], owned, listed)
        reasons += [item for item in static if item not in ("no_test_function", "no_assertion")] if kind == "time" else static
    functions = (row.benchmarks(test) if kind == "time" and not row.native
                 else design_static.measured_functions(test["content"], kind))
    if functions is None:
        return reasons

    def named(items):
        return ", ".join(name[:MAX_NAME] for name in items[:MAX_NAMED])

    if kind == "time" and not row.native:
        # A benchmark file of another language: the form of what its generator read in it, in the words a
        # Python file is told (no Python text: nothing of it is parsed, and no test is looked for in it).
        if not functions:
            return reasons + ["no_benchmark_function"]
        if len(functions) > kernel.MAX_CASES:
            reasons += ["too_many_benchmark_functions", prompts.render(
                "test_designer.feedback.performance.too_many_benchmark_functions", count="%d" % len(functions),
                most="%d" % kernel.MAX_CASES)]
        malformed = [name + " " + wrong for name, _, wrong, *_ in functions if wrong]
        if malformed:
            reasons += ["invalid_benchmark_function", named(malformed)]
    else:
        # The form of its kind as the text shows it: the same rules, from the same place, as the program a
        # designer runs on its drafts (design_static.form_reasons, description_reasons).
        reasons += design_static.form_reasons(test["content"], kind, functions, kernel.MAX_CASES, reasons)
    if not functions:
        return reasons
    if kind == "time" and claims is not None:
        given = {claim["id"]: claim["device"] for claim in claims}
        said = _claims_named(test)
        unnamed = [name for name, *_ in functions if said.get(name) not in given]
        if unnamed:
            reasons += ["benchmark_without_claim", prompts.render(
                "test_designer.feedback.performance.benchmark_without_claim", functions=named(unnamed))]
        elif len({given[said[name]] for name, *_ in functions}) > 1:
            reasons += ["mixed_devices", prompts.text("test_designer.feedback.performance.mixed_devices")]
    described = [(name, text) for name, text, *_ in functions]
    undescribed, silent = design_static.description_reasons(functions, MAX_MEASURED_DESCRIPTION)
    if silent and not row.native:
        # A benchmark of another language has its sentence in the comment directly above it, where a Python
        # function has a docstring: its file is told so (the sentence is the last part of what was found).
        undescribed[-1] = prompts.render("test_designer.feedback.performance.measured_without_description",
                                         most="%d" % MAX_MEASURED_DESCRIPTION, benchmarks=named(silent))
    reasons += undescribed
    terms = _test_terms({test["path"]: test["content"]}, *(name.rpartition("::")[2] for name, _ in described))
    for name, text in described:
        if name not in silent:
            said = _sentence_reasons(" ".join(text.split()), terms, roots=[tree, Path(tree).parent])
            if said:
                return reasons + ["invalid_measured_description", name + ": " + " ".join(said)]
    return reasons


def _count_check(template, leaf, test, suffix):
    """The check of one count file: the owner's command for one test file, as for a designed test
    (_check), under a name that says what it is. In the manifest it is marked ``count``
    (capabilities.count_checks; execution._freeze_designed_tests puts it there)."""
    return {**_check(template, leaf, {**test, "features": [], "knowledge_ids": []}, suffix),
            "name": "performance-" + _slug(leaf) + "-" + suffix}


def _measures(test):
    """The functions a performance file measures, in the order of the file: [{"name", "measures"}],
    each with its own name (a method's without its class: the gate lets no two be alike) and its
    docstring on one line (what an author whose code is slower is told)."""
    functions = (_benchmark_functions(test["content"], test.get("language")) if test["kind"] == "time"
                 else _count_functions(test["content"]))
    said = _claims_named(test)  # scope "declared": the claim each function measures (the gate let none through without)
    return [{"name": name.rpartition("::")[2], "measures": " ".join(text.split()),
             **({"claim": said[name]} if name in said else {})} for name, text, *_ in functions]


def _claims_named(test):
    """function -> the claim it measures, as the answer's entry of the benchmark file ``test`` says
    it (its ``claims``, scope "declared"); {} for an entry that says none. A function the entry
    names twice keeps what it said first. For a file of another language than Python (a compiled
    language's or a Node project's: its ``language``, whose generator is not the native one) also what
    the comment above a benchmark says (its generator's reader), where the entry names none."""
    said = {}
    for entry in test.get("claims") or []:
        if isinstance(entry, dict) and isinstance(entry.get("function"), str) and isinstance(entry.get("claim"), str):
            said.setdefault(entry["function"], entry["claim"])
    if not benchmark_generators.of(test.get("language")).native and "claims" in test and isinstance(test.get("content"), str):
        # A file of another language than Python may also name a benchmark's claim in the comment above it
        # (``claim: <id>``): read for a benchmark the answer's entry does not name.
        for name, _, _, claim in benchmark_generators.of(test["language"]).benchmarks(test) or ():
            if claim is not None:
                said.setdefault(name, claim)
    return said


def _claim_lines(test):
    """The claims that the comment lines of the benchmark file ``test`` name (``claim: <id>``), where its
    generator is not the native one and reads no benchmark in its text: a text that is not read to its
    end, a file whose registrations name nothing that can be read. [] for every other file: there the
    claim of a benchmark is what _claims_named says, and a line above nothing names no claim.

    Such a file is refused for its form. Its designer wrote the line it was told to write, so a
    ``performance_none`` of the same answer does not decline the claim (design_tests), and the
    capability is asked again for it. A comment line is what the generators take one for above a
    benchmark: a line that begins with //, without its marks as the file's language strips them, and
    in a file of ES modules also the lines of a /* */ comment (benchmark_generators, es_bench)."""
    row = benchmark_generators.of(test.get("language"))
    if row.native or "claims" not in test or not isinstance(test.get("content"), str) or row.benchmarks(test):
        return []
    found, inside = [], False
    for line in test["content"].splitlines():
        line = line.strip()
        if line.startswith("//"):
            said = re.sub(r"^//[/!]*", "", line) if test["language"] == languages.RUST else line[2:]
        elif test["language"] == languages.NODE and (inside or line.startswith("/*")):
            inside = not line.endswith("*/")
            said = re.sub(r"^/\*+|\*+/$", "", line).strip().lstrip("*")
        else:
            continue
        named = CLAIM_LINE.fullmatch(said)
        if named:
            found.append(named.group(1))
    return found


class Targets(tuple):
    """What performance_targets and claim_targets return: the tuple each always returned, which a caller
    unpacks and compares as it did, and with it ``languages``: {capability: the language its performance
    files are written in (a name of languages.py)} for every capability that is a target. The generator of
    that language writes and measures them (languages.generator(language, "benchmark")). claim_targets'
    answer also has ``commanded``: {claim id: the id of the command claim that measures it} for the claims
    that name one, which are given to no designer and are in none of the tuple's parts; ``questioned``:
    {claim id: the capabilities an author writes that the claim's own source reaches} for the claims whose
    reason is ``capability_questioned``; and ``unchecked``: the ids of the claims that are not measured for a
    reason that excuses them and whose capability nothing could be held against (it is the owner's word)."""

    def __new__(cls, parts, languages, commanded=None, questioned=None, unchecked=()):
        made = super().__new__(cls, parts)
        made.languages, made.commanded = dict(languages), dict(commanded or {})
        made.questioned, made.unchecked = dict(questioned or {}), tuple(unchecked)
        return made

    def __getnewargs__(self):
        return tuple(self), self.languages, self.commanded, self.questioned, self.unchecked


# The generators of benchmark files (languages.json) a job has a designer and a runner for
# (benchmark_generators has a row for each): a leaf of a language whose generator is none of these gets no
# session (language_without_designed_benchmark).
BENCHMARK_GENERATORS = tuple(benchmark_generators.ROWS)  # the generators that have a row: one list, the table's


NO_NODE_TEST_RUNNER = "no_node_test_runner"  # why a leaf of ES modules gets no benchmark file (es_measured)


def es_commands(plan, policy):
    """What the job of ``plan`` runs the designed test files of its leaves of JavaScript or TypeScript with,
    read from the plan and the owner's policy alone: (whether the job's knockouts rewrite ES modules,
    {leaf: the command of its own}, the job's one command or None). A leaf has a command of its own where
    the one command is not the one it is asked with (execution._own_templates: in a selection that holds
    Python source such a leaf is asked for test files of its own language, with the vitest or Jest of a
    retained check); every other leaf is asked with the one command (execution._test_template: the
    owner's, else a retained check's)."""
    from . import leaf_test_validity as validity
    from .execution import _own_templates, _test_template
    return bool(validity.es_knocked(plan)), _own_templates(plan, policy), _test_template(plan, policy)


def es_measured(plan, policy, leaf, commands=None):
    """Whether the benchmark files of ``leaf``, a leaf of JavaScript or TypeScript, can be designed and
    measured in the job of ``plan``, asked of the plan and the owner's policy alone, as everything that
    names a job's targets is (performance_targets; ``commands``: es_commands' answer, where the caller
    has it). Two things must hold. The job's knockouts rewrite ES modules (leaf_test_validity.es_knocked):
    a trial slows of a leaf what a knockout of it replaces. And the command that runs a designed test
    file of the leaf starts vitest or Jest: a benchmark file runs under the test runner of the leaf's
    designed tests (es_benchmarks.record). That command is the leaf's own where it has one, also in a
    selection that holds Python source, else the job's one command. A leaf whose job has neither (no
    retained check and no test_template of the owner's starts one of the two) cannot be measured
    (NO_NODE_TEST_RUNNER)."""
    knocked, own, template = es_commands(plan, policy) if commands is None else commands
    return knocked and es_benchmarks.record(own.get(leaf, template)) is not None


def _undesigned(files, language, shells, es=None):
    """Why a leaf that alone owns ``files`` and is of ``language`` gets no benchmark file, or None for one
    that gets them: it owns no file alone, or none of a language of the table (a stub, a script
    of a shell, a data file: ``language`` is None), so no source of its own
    (``no_exclusive_source``); its language has no generator of benchmark files in this job
    (``language_without_designed_benchmark``); the generator builds what it measures and the job has no
    build shell for the language (``no_build_shell``), or the leaf's files of the language are all
    headers, which no compiler call builds alone, so that nothing could show a benchmark measures
    this leaf (``no_own_compile_unit``); the leaf's files of JavaScript or TypeScript are all
    declaration files, of which nothing runs and nothing can be slowed (``no_exclusive_source``); the
    generator runs a benchmark file under vitest or Jest, and neither the leaf's own command for a
    designed test file nor the job's one command starts one of the two (``no_node_test_runner``;
    ``es``: a function that says whether one does, es_measured for the leaf, asked only of a leaf with
    an ES module of its own)."""
    if not files or language is None:
        return "no_exclusive_source"
    generator = languages.generator(language, "benchmark")
    if generator not in BENCHMARK_GENERATORS:
        return "language_without_designed_benchmark"
    if generator == "node":
        if not any(ecosystems.is_source(name, ecosystems.NODE) for name in files):
            return "no_exclusive_source"
        if not (es is None or es()):
            return NO_NODE_TEST_RUNNER
    if generator == "compiled":
        if language not in shells:
            return "no_build_shell"
        entry = languages.get(language)
        if not any(entry.unit(name) for name in files):
            return "no_own_compile_unit"
    return None


# What says what a capability's code reaches, beside the tree (which a plan's reader does not read): kept_reach.
REACH_SOURCES = ("manifest", "imports", "index")


def kept_reach(plan):
    """What is known of each capability that the job keeps whole as the original's
    (capabilities.wholly_carried): whether its code reaches code an author writes.

        {capability: {"apart": bool, "reaches": [the selected capabilities with a file left for an
                      author that its code reaches, sorted], "shown": [the sources beside the manifest
                      that can say of this capability, of REACH_SOURCES]}}

    Three sources say what a capability's code reaches, each as the plan holds it:

    - "manifest": the graph as the manifest declares it. The capability's ``depends_on`` and that
      of every capability above it (a dependency a group declares is one of each of its members,
      as the planner's own closure reads it), and from a capability that groups others to those it
      groups;
    - "imports": the plan's import table (``file_imports``: what each Python, TypeScript and
      JavaScript file imports of the project's other files), from the capabilities that own a
      file to those that own what it imports. It can say of a capability whose own source files
      are all of those languages;
    - "index": the references the bound structure index resolved between capabilities
      (``understanding.relations``). It can say of a capability that it holds a reference to or
      from: then it read that capability's files. (The files of one Go package refer to each
      other without an import, and are in no reference: of them the index cannot say.)

    Every way is followed as far as it leads in the one graph of all three, through kept
    capabilities too: kept over kept over written reaches written code.

    ``apart`` is true only where no way leads to written code AND a source beside the manifest
    can say of the capability. A host declares ``depends_on`` for the author who writes a
    capability, and nobody writes a kept one: that the manifest declares no dependency of it shows
    nothing by itself. Where neither the table nor the index can say, the capability is not
    apart, and it is asked as any other leaf."""
    from .capabilities import wholly_carried
    kept, selected = wholly_carried(plan), set(plan["selection"]["kept"])
    nodes = {node["id"]: node for node in plan["capabilities"]}
    written = {name for name, node in nodes.items() if name in selected and name not in kept and node.get("files")}
    below = {name: set() for name in nodes}

    def declared(node):
        return [name for name in (node.get("depends_on") if isinstance(node.get("depends_on"), list) else ())
                if isinstance(name, str)]
    for name, node in nodes.items():
        below[name].update(declared(node))
        above, seen = node.get("parent"), {name}
        if above in nodes:
            below[above].add(name)  # from a group to those it groups
        while above in nodes and above not in seen:  # and what a group above it declares is the member's too
            seen.add(above)
            below[name].update(declared(nodes[above]))
            above = nodes[above].get("parent")
    owners = {}
    for name, node in nodes.items():
        for path in node.get("files") or ():
            owners.setdefault(path, set()).add(name)
    table = plan.get("file_imports") if isinstance(plan.get("file_imports"), dict) else None
    for path, targets in (table or {}).items():
        for target in targets if isinstance(targets, list) else ():
            for name in owners.get(path, ()):
                below[name].update(owners.get(target, set()) - {name})
    understanding = plan.get("understanding") if isinstance(plan.get("understanding"), dict) else {}
    indexed = set()
    for edge in understanding.get("relations") if isinstance(understanding.get("relations"), list) else ():
        source, target = (edge.get("source"), edge.get("target")) if isinstance(edge, dict) else (None, None)
        if isinstance(source, str) and isinstance(target, str):
            below.setdefault(source, set()).add(target)
            indexed.update((source, target))

    def reached(leaf):
        seen, waiting, found = {leaf}, list(below.get(leaf, ())), set()
        while waiting:
            name = waiting.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in written:
                found.add(name)
            waiting.extend(below.get(name, ()))
        return sorted(found)

    def shown(leaf):
        sources = [name for name in nodes[leaf].get("files") or () if languages.of_path(name) is not None]
        by_table = table is not None and bool(sources) and all(
            languages.of_path(name) in (languages.PYTHON, languages.NODE) for name in sources)
        return [*([REACH_SOURCES[1]] if by_table else []), *([REACH_SOURCES[2]] if leaf in indexed else [])]
    found = {}
    for leaf in sorted(kept):
        reaches, said = reached(leaf), shown(leaf)
        found[leaf] = {"apart": not reaches and bool(said), "reaches": reaches, "shown": said}
    return found


def _kept_apart(plan):
    """The capabilities of ``plan`` that the job keeps as the original's and that are shown to reach
    no code an author writes (kept_reach): only of such a capability can it be said that no
    rewrite makes its work slower."""
    return {leaf for leaf, row in kept_reach(plan).items() if row["apart"]}


def claim_targets(plan, policy, claims, gpus=True):
    """Under scope "declared" (performance.py): the capabilities that get a session for performance
    files, the claims each is given, and why the other claims are not measured:
    ([capabilities], {capability: [claim]}, {claim id: reason}), with the language of each of those
    capabilities (Targets).

    A claim names the capability its workload enters through, and its benchmark is a criterion
    only after it noticed that capability slowed. So the capability has to be one a leaf's
    performance files are written for (performance_targets, with its reasons): a selected leaf of
    the plan. A capability that is left out of this job has nothing of the claim's work in the
    edition (``capability_not_selected``; so one that is selected and has neither code nor a
    selected capability below it). One that is selected and only groups selected capabilities
    owns no function a slowdown could slow, while the work is in the edition:
    ``capability_groups_others``, which the claim's owner ends by naming the leaf. A claim whose
    ``device`` is "gpu" is measured only where a GPU can be had (``gpus``:
    check_executor.gpus_available): else ``no_gpu_available``. Every capability is a target once,
    in the order of the claims, and each claim that is given carries its ``position`` in the
    owner's list: where the job's cap is short, claims are served in that order (design_tests).

    A claim that names a command claim of the manifest (its ``command``) is asked of nothing here:
    that command measures it, whatever its capability is in this job, so it gets no designer and
    has no reason (``commanded`` of the answer names it with its command).

    The capability is the owner's word, and a word that excuses the claim (its capability is not in
    the edition, is kept as the original's, or is one the job has no way to measure) is held
    against the one thing of the claim the plan knows: its source file (_source_enters). Where
    that file belongs to capabilities, or imports files of capabilities, and the capability the
    claim names is none of them while one of them is written by an author, the claim is not
    excused: ``capability_questioned``, a claim that should be measured (``questioned`` names
    the capabilities the source reaches). Where the source is a document, or a file of no
    capability that imports none, nothing can be held against the word, and the answer says so
    (``unchecked``). What a benchmark calls beyond what its file imports is not read here."""
    able, without = found = performance_targets(plan, policy)
    kept = set(plan["selection"]["kept"])
    grouping = {node.get("parent") for node in plan["capabilities"] if node["id"] in kept}
    targets, given, unmeasured, commanded, questioned, unchecked = [], {}, {}, {}, {}, []
    for position, claim in enumerate(claims):
        if claim.get("command"):
            commanded[claim["id"]] = claim["command"]
            continue
        leaf = claim["capability"]
        reason = ((without.get(leaf) or ("capability_groups_others" if leaf in kept and leaf in grouping
                                         else "capability_not_selected")) if leaf not in able
                  else "no_gpu_available" if claim.get("device") == "gpu" and not gpus else None)
        if reason is not None and kernel.reason_class(reason) in kernel.REASON_CLASSES[:2]:
            entered = _source_enters(plan, claim)
            if entered is None:
                unchecked.append(claim["id"])
            elif entered:
                reason, questioned[claim["id"]] = "capability_questioned", entered
        if reason is not None:
            unmeasured[claim["id"]] = reason
            continue
        if leaf not in given:
            targets.append(leaf)
        given.setdefault(leaf, []).append({**claim, "position": position})
    # (An answer that names no language is one from before leaves were asked for theirs: every target was Python's.)
    spoken = getattr(found, "languages", {})
    return Targets((targets, given, unmeasured), {leaf: spoken.get(leaf, languages.PYTHON) for leaf in targets}, commanded,
                   questioned, unchecked)


def _source_enters(plan, claim):
    """What the plan shows of where the work of ``claim`` goes, from the claim's own source file (the file
    its quoted line or its benchmark task stands in): None where it shows nothing; [] where the capability
    the claim names is one the source belongs to or imports, or where no capability the source reaches is
    written by an author; else the capabilities an author writes that the source reaches, sorted.

    The source reaches the capabilities that own the file and those that own a file it imports (the plan's
    ``file_imports``, one step: what the benchmark's file itself imports). The capability a claim names
    agrees with it where it is one of them, or stands above or below one of them in the plan's tree. A
    document, a file outside the plan and a file of no capability with no row in the table show nothing."""
    source = claim.get("source") if isinstance(claim.get("source"), dict) else {}
    path = source.get("file")
    if not isinstance(path, str):
        return None
    nodes = {node["id"]: node for node in plan["capabilities"]}
    owners = {}
    for name, node in nodes.items():
        for owned in node.get("files") or ():
            owners.setdefault(owned, set()).add(name)
    table = plan.get("file_imports") if isinstance(plan.get("file_imports"), dict) else {}
    imported = table.get(path) if isinstance(table.get(path), list) else []
    reached = set(owners.get(path, ())).union(*(owners.get(name, ()) for name in imported))
    if not reached:
        return None

    def line(name):  # the capability with every capability above it
        seen = []
        while name in nodes and name not in seen:
            seen.append(name)
            name = nodes[name].get("parent")
        return seen
    named = claim["capability"]
    if any(named in line(name) or name in line(named) for name in reached):
        return []
    from .capabilities import wholly_carried
    carried, selected = wholly_carried(plan), set(plan["selection"]["kept"])
    return sorted(name for name in reached if name in selected and name not in carried and nodes[name].get("files"))


def performance_targets(plan, policy):
    """The selected leaves of ``plan`` that a job with performance acceptance on designs performance
    files for, and why the others get none: ([leaves], {leaf: reason}), with the language of each
    of those leaves (Targets).

    Which generator writes a leaf's files is decided by the leaf, never by the selection: by the
    language of the source files it alone owns (own_sources, languages.leaf_language with the
    sizes the plan measured). One Python script beside a leaf's C++ sources does not send it to the
    Python designer, and a C++ leaf beside Python leaves is asked of the C++ generator.

    A benchmark is a criterion of its leaf only after it noticed that leaf slowed
    (performance.trial), so a leaf has to own something a slowdown changes alone. The reasons, in
    this order:

    - ``kept_as_original``: every file of the leaf is one the job keeps as the original's
      (capabilities.wholly_carried), and nothing it depends on is written by an author
      (_kept_apart). The work that enters through it then runs in the original's code alone:
      there is nothing a rewrite could have made slower. A kept leaf above rewritten code is
      asked as any other leaf: a claim names the leaf its workload enters first, and what that
      leaf calls may be slower in a candidate;
    - ``internal_capability`` (an internal capability of a graph-contract manifest: it is reached
      through the external ones, as for its tests) and ``exempted`` (the owner exempted the leaf
      from having a test);
    - what _undesigned says of its files and its language: ``no_exclusive_source``,
      ``language_without_designed_benchmark``, ``no_build_shell``, ``no_own_compile_unit``,
      ``no_node_test_runner`` (a leaf of JavaScript or TypeScript whose designed tests run under
      neither vitest nor Jest in this job, by its own command or by the job's one command:
      es_measured, which reads the plan and the owner's policy).

    The plan alone is read, and no tree: the check when a job is submitted, the estimate before
    that, the review's receipt and the job's freeze step all ask this, and have to be given one
    answer for one job. So a leaf whose only code is functions that a graph contract assigns to
    it in a file it shares (leaf_test_validity.contract_functions, which reads the tree) gets no
    session either, though a knockout replaces those functions: ``no_exclusive_source``. Where a
    leaf with a file of its own has such functions besides, the trial of its benchmark slows both
    (performance.trial). And what only a tree shows of a compiled leaf (a crate or a package it
    shares with another leaf) is the trial's to say, with ``no_own_compile_unit``."""
    exempted = {item["capability"] for item in policy.get("coverage_exemptions", [])}
    internal = set(graph_contract.internal(plan.get("manifest")))
    kept, shells, said = _kept_apart(plan), build_shells(plan), leaf_languages(plan)
    asked = []  # what the job runs the designed files of ES modules with: asked once, and only where such a leaf is met

    def es(leaf):
        if not asked:
            asked.append(es_commands(plan, policy))
        return es_measured(plan, policy, leaf, asked[0])
    targets, without, spoken = [], {}, {}
    for leaf, files in own_sources(plan).items():
        language = said[leaf]
        reason = ("kept_as_original" if leaf in kept else "internal_capability" if leaf in internal
                  else "exempted" if leaf in exempted else _undesigned(files, language, shells, lambda: es(leaf)))
        if reason is None:
            targets.append(leaf)
            spoken[leaf] = language
        else:
            without[leaf] = reason
    return Targets((targets, without), spoken)


def _record_count(test, result):
    """Put into the count file ``test`` which of its tests passed when its trial ran the file on the
    original (``ran``: their own names, as _measures gives them; None when the run reported no
    cases). The file is accepted when a test of it passed and none failed, so a test that was
    skipped there is in it too; frozen as a criterion it would be inconclusive in every
    comparison, and no delivery of the job could be without the performance gap."""
    statuses = (result or {}).get("case_status")
    if not isinstance(statuses, dict):
        test["ran"] = None
        return
    found = {}
    for case, status in statuses.items():  # named as the kernel names a case: a parameter may hold "::" itself
        found.setdefault(kernel._function(str(case)), []).append(status)
    test["ran"] = sorted(name for name, seen in found.items() if all(status == "passed" for status in seen))


def _recorded(record):
    """name -> the result of every check in the sealed original baseline a capability baseline
    ``record`` (capture_capability_baseline's) names: what the original showed, a scenario's recording too."""
    try:
        baseline = core._load_baseline(Path(record["original_baseline_path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {result["name"]: result for result in baseline.get("results", []) if isinstance(result, dict) and "name" in result}


def _unstable_note(code, test, result, kind=ecosystems.PYTHON, runner=None, differed=False):
    """After ``not_repeated_identically``: for a scenario, which of its functions showed something else
    in a repeated run, as the baseline's result names them; for any file whose repeated runs took
    other hash seeds than the first (the record's ``hash_seeds``), what that changes (VARIED_NOTE; for
    a file that stands for original tests VARIED_MIGRATION_NOTE, which does not ask to sort what an
    original test compares). ``kind``: the ecosystem of the file (_trial); a vitest file is told what
    makes such a file differ between two runs (ES_VARIED_NOTE), whatever seeds the runs took, and a
    Jest file (``runner``: the test runner of the file's command, form_of) the same with the fake
    timers that are Jest's (JEST_VARIED_NOTE). Only where a repeated run was made and did not end as
    the first (``differed``: the trial found the file unstable). The code alone is also given to a
    file that ran once, because it failed on the original or is not light; before, such a file of a
    vitest or a Jest design was told of a repeated run that never was, of clocks and of fake timers,
    where a pytest file is told nothing. For a file of a compiled language (the test's ``language``,
    whatever the ``kind`` of the design's other files), where a repeated run did show something
    else (a case's status, the output, a scenario's case: the record of the repeated runs says it), what
    makes such a file differ from run to run (COMPILED_VARIED_NOTE). The code is also that of a file that
    was never repeated, since it did not pass on the original: nothing varied there, and nothing is said
    of it."""
    if code != "not_repeated_identically":
        return ()
    if kind != ecosystems.PYTHON and not test.get("language"):
        return (TOLD.JEST_VARIED_NOTE if runner == "jest" else TOLD.ES_VARIED_NOTE,) if differed else ()
    stability = (result or {}).get("stability") or {}
    cases = stability.get("unstable_cases") if test.get("scenario") else None
    names = [case.rpartition("::")[2] for case in cases or ()]
    # A file of a compiled language: a hash seed of Python's changes nothing in it; what does is said instead,
    # where the record of the repeated runs names a difference.
    changed = bool(stability.get("unstable_cases")) or stability.get("exit_stable") is False \
        or stability.get("output_stable") is False
    varied = ((TOLD.COMPILED_VARIED_NOTE,) if changed else ()) if test.get("language") else (
        (TOLD.VARIED_MIGRATION_NOTE if test.get("migrates") else TOLD.VARIED_NOTE,) if stability.get("hash_seeds") else ())
    return (*((TOLD.UNSTABLE_NOTE % (", ".join(name[:MAX_NAME] for name in names[:MAX_NAMED])
                                + (" and %d more" % (len(names) - MAX_NAMED) if len(names) > MAX_NAMED else "")),)
              if names else ()), *varied)


def _record_scenario(test, result):
    """Put into the scenario ``test`` the cases its trial recorded (``cases``: the names of its
    functions that the run on the original met, in the order of the file) and, where there are
    any, how many more the run recorded that are no scenario function the text defines at its top
    level (``strays``; the file is refused for them, STRAY_CASES, and their names are kept
    nowhere). In the test itself, which the rounds pass on by reference. Nothing is made from
    what a case showed: the recording stays in the baseline's result, where a comparison reads it."""
    recorded = scenarios.recording(result) or {}
    functions = (_compiled_cases(test["language"], "scenario", test["content"]) or []) if test.get("language") \
        else [name for name, _ in _scenario_functions(test["content"]) or ()]
    # In the order of the file, which a saved record does not keep.
    shown = {case.rpartition("::")[2] for case in recorded}
    test["cases"] = [name for name in functions if name in shown]
    test.pop("strays", None)
    if shown - set(functions):
        test["strays"] = len(shown - set(functions))


def migration_targets(plan):
    """The original tests a conversion marked for migration (``original_checks``: disposition
    ``migrate``), for a job's designers: ({leaf: [{"test", "reason", "names"}]}, [tests outside the
    selection]).

    Such a test could not stay in acceptance as written (it reaches into private structure), and
    the public behavior it checks is checked by nothing else: a designer of the leaf it belongs
    to rewrites it through public entry points, or says why nothing of it is public behavior
    (design_tests' ``migrate``). It belongs to the first selected leaf among the capabilities the
    conversion gave it (its own, else its check's), or under one of them. A test all of whose
    capabilities are outside the selection left the job's scope with them; one that names a
    selected capability without a selected leaf, or none at all, is given to nobody and stays
    unverified.

    A test function is one thing however many left-out checks name it (a check of the whole
    suite beside one of its file): it is listed once, as the first entry that holds it says it,
    so one designer gets it once and it is settled once."""
    given, outside, _ = _migrations(plan)
    return given, outside


def unassigned_migrations(plan):
    """The original tests marked for migration that are given to nobody though they did not leave
    the selection: they name a selected capability without a selected leaf under it, or no
    capability at all (migration_targets). They stay unverified, and a job says how many they are."""
    return _migrations(plan)[2]


MAX_TEST_SOURCE = 2 * 1024 * 1024  # bytes of an original test file that is read for its tests' marks
MAX_HELPERS = 16  # modules of the tests' own that are read beside one test file, or one conftest.py, for those marks


def _test_source(tree, path):
    """The text of the file at ``path`` in ``tree`` as the marks of original tests are read from it,
    or None: only a regular file of the tree, as itself (no path that leaves the tree or passes
    a link), of at most MAX_TEST_SOURCE bytes. A byte-order mark at the start of a file is no
    part of its text (ast.parse refuses it)."""
    target = Path(tree) / path
    if not path or os.path.isabs(path) or ".." in Path(path).parts or _traverses_symlink(tree, path) \
            or not target.is_file() or target.stat().st_size > MAX_TEST_SOURCE:
        return None
    return target.read_text(encoding="utf-8-sig", errors="replace")


def _helpers(tree, path, source):
    """{module: its text} for the modules of the tests' own that the Python file at ``path`` in
    ``tree`` (its text: ``source``) imports, each under the dotted name the import statement
    writes (a relative one with its dots, ``.helpers``; ``from . import helpers`` names
    ``.helpers`` too): what design_static.clock_dependence follows a test into (its ``beside``).

    A module is looked for where an import of a test file finds one: a relative import from the
    file's own package directory, any other in the file's directory and then in each directory
    above it, up to the top of the tree (pytest puts a test file's directory, or the directory
    above its package, on the path). Only a file that is the tests' own by its place or its name
    (repository.classify: one in a test directory, or named as a test file is) is such a module,
    and under a name that is not relative none of the standard library's: what the project
    itself does with time is not what a test puts into it, and a module of the project that
    was read as a helper would mark tests for the project's own code. At most MAX_HELPERS, the
    first the file names; a file that does not parse imports none."""
    from .repository import classify
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    directory, found = PurePosixPath(path).parent, {}
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            named = [(alias.name, 0) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            named = ([(base, node.level)] if node.module else []) + [
                (base + ("." if node.module else "") + alias.name, node.level) for alias in node.names if alias.name != "*"]
        else:
            continue
        for written, level in named:
            dotted = written.lstrip(".")
            if written in found or len(found) >= MAX_HELPERS or not dotted:
                continue
            if not level and dotted.split(".")[0] in design_static.LIBRARY_MODULES:
                continue
            above = [directory, *directory.parents]
            for start in above[level - 1:level] if level else above:
                places = [(start / (dotted.replace(".", "/") + ending)).as_posix() for ending in (".py", "/__init__.py")]
                text = next((text for text in (_test_source(tree, place) for place in places if classify(place) == "test")
                             if text is not None), None)
                if text is not None:
                    found[written] = text
                    break
    return found


def _takes_time(node):
    """Whether the interface of the capability ``node`` (a graph-contract manifest's: its
    ``interface`` entries) shows something a test could make time pass through: a class (what its
    constructor and its attributes take, the entry does not say), or a name or a parameter that
    stands for a clock (design_static.stands_for_time: a clock, a timer, a sleep, a time) or
    that holds a word for how time is paced or how long something lasts (PACE_WORDS: mininterval,
    delay, refresh_rate, ttl, max_age, deadline), in what an entry takes or in what it returns (a
    callable that returns a Timer gives the test one). An
    interface that shows none of these gives a designer no public way to do what a test with an
    internal clock does. A word that only holds one of them (a parameter named separate) counts
    as well: what is decided here is to give a test up unread, so in doubt it is attempted."""
    for entry in node.get("interface") or ():
        if not isinstance(entry, str):
            continue
        if entry.startswith("Public class "):
            return True
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", entry):
            if design_static.stands_for_time(name) or any(word in name.lower() for word in PACE_WORDS) \
                    or name.lower() in ("ms", "age"):
                return True
    return False


def _beside(tree, path, source):
    """What is read beside the test file at ``path`` in ``tree`` (its text: ``source``) for the marks
    of its tests (design_static.clock_dependence's ``beside``): the helper modules it imports
    (_helpers) and the conftest.py files of its directory and of every directory above it, the
    nearest first, each with its own helpers. Only files of the tree, as _test_source reads them."""
    directory = PurePosixPath(path).parent
    conftests = []
    for start in [directory, *directory.parents]:
        place = (start / "conftest.py").as_posix()
        text = _test_source(tree, place)
        if text is not None:
            conftests.append((text, _helpers(tree, place, text)))
    return {"helpers": _helpers(tree, path, source), "conftests": conftests}


def _library_clocks(sources):
    """The dotted names by which modules of the project hold a module of the standard library that
    gives time or waiting (design_static.LIBRARY_CLOCKS) under another name: ``pkg.log.time_mod``
    for ``import time as time_mod`` in pkg/log.py. ``sources``: {dotted module: (its parsed source,
    ...)}, as graph_contract.module_names collects them. A test that replaces something under such
    a name replaces it in the library's module, which a rewritten test may do as well, and only
    the project's source shows that the name is one (design_static.clock_dependence's ``library``)."""
    from .leaf_test_validity import _statements
    return {module + "." + alias.asname for module, (parsed, *_) in sources.items() for node in _statements(parsed.body)
            if isinstance(node, ast.Import) for alias in node.names
            if alias.asname and alias.name.split(".")[0] in design_static.LIBRARY_CLOCKS}


def _clock_marked(tree, migrate, external=(), project=None, classes=(), library=()):
    """``migrate`` ({leaf: [what its designer is given]}) with a mark on every original test that
    depends on a clock, or on a helper, that no public interface gives it: ``internal_clock``
    and ``internal_helper``, each the names the dependence was seen by, and only where there are
    any (design_static.clock_dependence, which says what counts), and with them the marks of
    their own for a clock of the standard library the test replaces (``library_clock``) and
    for what a fixture every test of its directory gets does (``autouse_clock``). A test without
    one is the entry it was, so a design none of whose tests has one gives out what it always gave.

    The marks are read in each test's own file as ``tree`` holds it (the private copy of the
    original that the designers' workspaces are made from), once a file, with the conftest.py
    files above it and the helper modules of the tests that those files import (_beside), and nothing of it is
    run or imported. ``external``: the names of the external contract, which are no internal
    ones, and ``classes`` those of them that are classes (a listed class stands for its members,
    a listed function has none); ``project``: the project's top-level module names; ``library``:
    the names by which the project's modules hold the library's clock (_library_clocks). A file
    that is no regular file of the tree, that lies behind a link, is larger than
    MAX_TEST_SOURCE or does not parse marks nothing, and neither does one whose reading fails
    for any other reason: a mark is a hint for a designer, and a file of a shape the reading
    was not written for (classes nested a thousand deep) costs that hint, never the design."""
    files = {}
    for items in migrate.values():
        for item in items:
            files.setdefault(item["test"].partition("::")[0], []).append(item["test"])
    marks = {}
    for path, tests in files.items():
        try:
            source = _test_source(tree, path)
            if source is None:
                continue
            marks.update(design_static.clock_dependence(source, tests, external, project, classes, library,
                                                        _beside(tree, path, source)))
        except Exception:  # whatever the file's text makes of the reading: this file marks nothing
            continue
    return {leaf: [{**item, **marks[item["test"]]} if item["test"] in marks else item for item in items]
            for leaf, items in migrate.items()}


def _migrations(plan):
    """The tests of ``plan`` marked for migration, by where they go: ({leaf: [what its designer is
    given]}, [those outside the selection], [those given to nobody]). See migration_targets."""
    from . import original_checks
    from .leaf_test_validity import selected_leaves
    kept, leaves = set(plan["selection"]["kept"]), selected_leaves(plan)
    parents = {node["id"]: node.get("parent") for node in plan["capabilities"]}

    def under(leaf, capability):
        while leaf is not None:
            if leaf == capability:
                return True
            leaf = parents.get(leaf)
        return False

    given, outside, nobody, seen = {}, [], [], set()
    for entry in original_checks.in_scope(plan["manifest"].get("original_checks"), kept):
        for test in entry["tests"]:
            if test.get("disposition") != "migrate" or test["id"] in seen:
                continue
            seen.add(test["id"])
            named = test.get("capabilities") or entry["check"].get("capabilities", [])
            leaf = next((leaf for capability in named for leaf in leaves if under(leaf, capability)), None)
            if leaf is not None:
                given.setdefault(leaf, []).append({"test": test["id"], "reason": test.get("reason", ""),
                                                   "names": list(test.get("names", []))})
            elif named and not set(named) & kept:
                outside.append(test["id"])
            else:
                nobody.append(test["id"])
    return given, outside, nobody
