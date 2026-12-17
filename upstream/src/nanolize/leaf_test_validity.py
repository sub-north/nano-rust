# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Leaf test validity: case reports, repeated baselines and leaf knockouts.

Driven by a ``check_validation`` policy, which the CLI and MCP interfaces apply by
default (see requested_policy). Retained checks run only through the verifier's
executor, in fresh private exports of the frozen commit, each a Git repository of
its own (repository.commit_plain_tree) that is lent the native binaries a build left
in the checkout, the links it made there to directories of the tree and, where the
baseline recorded them, the files, file links and directories the owner's preparation
left beside the source (_lend_built); no target module is imported here and the
caller's checkout is never changed.
"""

from __future__ import annotations

import ast
import codecs
import contextlib
import contextvars
import hashlib
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ecosystems, es_knockout, extension_knockout, languages
from . import verification as core
from .records import file_sha256
from .repository import classify, commit_plain_tree, fingerprint, is_skipped_dir, run_git, write_commit_tree
from .runtime_guard import inheriting
from .check_executor import NO_GPU  # why a check that declares GPUs did not run: its batch got none

DEFAULT_POLICY = {"repetitions": 3, "light_seconds": 60, "budget_seconds": 3600, "strict": False,
                  "knockout_scope": "all", "provenance_ref": None, "coverage_exemptions": [],
                  "max_workers": 4, "design": True, "runner_argv": None}
# A setting that is none any more, with what a job's owner is told who still gives it.
REMOVED_POLICY = {"facts": "check_validation.facts no longer exists: no step writes test facts (an author reads the "
                           "original's source). Leave the setting out"}
# A job's knockout_scope when its owner names none (execution's review writes it into the job's policy): the pairs
# its checks declare. Whether a leaf has a valid test, the obligations of a delivery and what a report says of a
# leaf read those pairs alone; the others only say which leaves a test depends on beyond the ones it declares, and
# they are most of a matrix (one job: 12,193 pairs, 141 of them declared, and 4.9 hours of knockouts that left 606
# pairs untried). The stand-alone capture keeps DEFAULT_POLICY's "all".
JOB_KNOCKOUT_SCOPE = "declared"
# Kept in a policy only when the owner gives it. test_template: {"argv": [... "{test_file}" ...
# "--junitxml={junit_path}"], "env", "timeout"}, the command that runs one designed test file (default:
# the job's first retained pytest check). designer_seconds: how long one test designer's session for one
# leaf may take (default: leaf_test_design.DESIGNER_SECONDS, or the leaf runner's own limit when longer); set
# above the default it is also what a job's reviewers of designed tests may take (execution._leaf_session).
# runner_workers: how many sessions of the leaf runner (test designers, their reviewers) run at once (kept out
# of the policy when the owner gives none: leaf_test_design then decides); fewer for a small machine or a model
# account with a low rate limit, more where both allow it. scenarios: whether test designers may write scenario files (scenarios)
# beside their tests: "designed" (the default: in the sessions that run anyway), "all" (also one session
# for every selected leaf that already has a valid test, asked for scenarios alone) or false.
# internal_clock_tests: what the test design does with an original test to migrate that makes time pass through
# something inside the project (leaf_test_design marks it internal_clock): "attempt" (the default: it is given to
# its designer like any other) or "unverifiable" (it is settled as unverified before any designer reads it, test
# by test, where the interface of its leaf shows nothing a test could make time pass through; such a migration
# worked for some projects and cost rounds for others, so it is the owner's choice).
# extension_knockout: whether a leaf whose code is the source of a built extension of a Python package is knocked
# out through what the built module hands out (extension_knockout; where the owner gives none, its DEFAULT: off);
# without it such a leaf's checks are what they always were.
OPTIONAL_POLICY = {"test_template", "designer_seconds", "runner_workers", "scenarios", "internal_clock_tests",
                   "extension_knockout"}
# What is read of one case report: so large a report, so many cases, and identifiers of so many bytes together.
# They were 8 MiB, 20,000 cases and 2 MiB, and the check of a real project's version tests reports 51,511 cases
# with 4.5 MB of identifiers in 7 MB (packaging): each of the three refused that report whole. These hold it
# with about twice the room. The statuses of a check's cases are kept in the baseline, which is read with a bound
# of its own (verification.MAX_BASELINE_BYTES): a record above it is refused where it is written.
MAX_JUNIT_BYTES = 32 * 1024 * 1024
MAX_CASES = 100_000
MAX_CASE_BYTES = 8 * 1024 * 1024
# Why a report gives no case evidence (parse_junit's ``case_evidence_reason``): it holds more than MAX_CASES
# cases, it is larger than MAX_JUNIT_BYTES, the identifiers of its cases are larger than MAX_CASE_BYTES together,
# or it is no report that can be read (there is none, it is no regular file, no UTF-8 text or no JUnit XML, it
# holds a document type or an entity declaration, or a case without a name). A report that was read can still
# give its cases up when the baseline is captured: where the baseline could not hold the results of all checks
# and be read again (verification.RECORDS_TOO_LARGE, see verification.keep_records_readable). Only a report
# beyond what was read before these bounds were raised can.
TOO_MANY_CASES, REPORT_TOO_LARGE, IDENTITIES_TOO_LARGE, INVALID_REPORT = (
    "too_many_cases", "report_too_large", "case_identities_too_large", "invalid_report")
_PIECE = 64 * 1024  # bytes of a report read at a time
# What no report may hold, wherever it stands in the text: the beginning of a document type or entity declaration.
# The second pattern is the same while more text may follow (the word has ended), and the third finds where such
# a beginning may stand unfinished at the end of the text read so far (_report_text keeps the text from there).
_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.I)
_DECLARATION_FOLLOWED = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)(?=\W)", re.I)
_DECLARATION_BEGUN = re.compile(r"<(?:!\s*[A-Za-z]{0,7})?\Z")
MAX_FAILED_CASES = 100
MAX_SKIP_REASONS = 20  # different reasons kept of the cases one check skipped (parse_junit's case_skips)
MAX_SKIP_REASON = 120  # characters of one such reason
# What pytest reports of a test module that was skipped as a whole while it was collected (pytest.importorskip or
# pytest.skip(allow_module_level=True) at its top): ONE case for the module, this constant as the message of its
# ``skipped`` element, and as the element's text the tuple (file, line, "Skipped: <reason>").
COLLECTION_SKIPPED = "collection skipped"
_COLLECTION_REASON = re.compile(r"""\A\(.*?,\s*\d+,\s*(?P<quoted>(?P<quote>['"])Skipped: .*(?P=quote))\)\s*\Z""", re.S)
MAX_SKIP_TEXT = 4096  # characters read of such a text
MAX_KEPT = 40  # names, in a pair's record, of the functions a plain knockout kept
MAX_REPLACED = 12  # names, in a pair's record, of the functions a knockout replaced in the files its leaf shares
EXHAUSTED = "knockout_budget_exhausted"  # why a knockout pair was not settled in time
# How often a matrix whose batch got no GPUs is sent again without the checks that asked for the most (_knockouts_told).
WITHOUT_GPU_TRIES = 3
NOT_REPRODUCED = "export_control_not_passed"  # why no knockout of a check was tried: it fails in a pristine export
UNAVAILABLE = "export_unavailable"  # why no check ran in an export: it could not be made
# Why no knockout of a leaf was assessed: every check it was knocked out against failed while importing (under the
# scope "declared", a job's: every check that declares the leaf).
BREAKS_IMPORT = "knockout_breaks_import"
NOT_RUN = "knockout_not_run"  # why a test is no valid one when no knockout of it gave a verdict (see not_run)
# Why a designed test the job kept is no valid test of its leaf: it passed on the original and its
# review, and passed again with the leaf knocked out (leaf_test_design.design_tests marks the check).
PINNED = "pinned_without_knockout_evidence"
KNOCKED = "nanolize knockout"  # what a knocked-out function raises
# How a check was killed that failed in an export which was not lent what a preparation built from its
# leaf's own files (withheld), where no knockout of Python functions had killed it by behavior. Weaker
# evidence than a function knockout: it shows that the check needs the built product, not which function
# of it. And how many of the withheld entries a pair's record names.
WITHHELD = "built_product_withheld"
MAX_WITHHELD = 12
# Why the knockout of a leaf's Python functions replaced nothing: only such a leaf is knocked out by
# withholding what was built. A leaf with functions of its own is judged by their knockout, whatever its
# checks do without the built product: a check that passed with every function of the leaf replaced
# does not watch them, and a product it needs for another reason must not make it a test of the leaf.
# NO_EXCLUSIVE: the same for a leaf of JavaScript or TypeScript without a Python file, whose files are all
# shared with other selected capabilities and of which no contract assigns it an export (the old word, which
# names Python, stays for every leaf that had it: one with a Python file, and one of a language no knockout rewrites).
NO_EXCLUSIVE = "no_exclusive_source"
NOTHING_TO_REPLACE = frozenset({"no_exclusive_python_source", NO_EXCLUSIVE, "no_function_bodies"})
# On the pair of a check and a leaf with nothing to knock out (nothing_to_knock_out): the check counts for the
# leaf as it passed on the original, and no export was made to say more.
NOTHING_TO_KNOCK_OUT = "nothing_to_knock_out"
# Why a run without what was built gave no verdict on a check that failed there: a module of the project
# that is not the leaf's own could not be imported without it. Every check that imports the project then
# fails, whatever it tests (_project_import_failed).
UNIMPORTABLE = "project_import_fails_without_built_product"
# What a validity record says of its knockouts where the contract of a graph-contract manifest assigns a
# function of a Python file that selected capabilities share to a selected leaf (contract_functions), in
# the place of the sentence every other record has.
BY_CONTRACT = ("Knockouts replace function bodies of Python files owned by one selected leaf and, in a Python file "
               "that selected capabilities share, the bodies of the functions the graph contract assigns to the leaf: "
               "a check that fails there shows that this group of functions is watched, not each of them. What "
               "else a shared file holds and other languages are not assessed.")
# What a validity record says more where a selected leaf alone owns JavaScript or TypeScript files (es_knockout).
ES_MODULES = ("In a selection without Python source, the JavaScript and TypeScript files that one selected leaf owns alone "
              "are knocked out against every check: every function of them throws, unless a module of the project's "
              "own source that is being loaded is on the call's stack (what a module runs of the leaf while it loads "
              "runs as written), or a test file that a retained check names: what such a file's top level runs of "
              "the leaf while it is collected runs as written too (under Jest also the bodies of its describe "
              "blocks; vitest runs those after the file has loaded, where a call of the leaf throws and the file's "
              "cases are gone), so a check whose cases only compare what the file computed then does not notice "
              "the leaf. Replaced are functions, methods, the members of object literals and the functions "
              "that are assigned or that a call keeps; a callback a module registers while it loads is named in a "
              "pair's unreplaced and not replaced. A check that reports its cases is a valid test where a case that "
              "passed fails then; one whose cases are gone lost its import, which is no evidence (so does one "
              "whose cases vitest skipped because a hook of the file threw before them). A check without "
              "cases is one only where its output shows a failed case of a test file that loaded, as vitest, jest "
              "or the Node test runner print one (mocha's output is not read), or where it runs a plain program "
              "with Node. A program that another module loads (a launcher that imports it) is not the program's "
              "entry but a module that is being loaded: what its top level runs of the leaf runs as written, and "
              "a check that runs it so does not notice the leaf. A test that only expects some error passes, "
              "since the knockout throws one. Where a check runs compiled output of these files (a dist directory), what a module runs of "
              "the leaf while it loads throws too, and such a check loses its import. Such files that "
              "capabilities share are not assessed.")
# The same where the contract of a graph-contract manifest assigns exports of such a file that selected
# capabilities share to a selected leaf (contract_exports): its last sentence says what is replaced there.
_ES_SHARED = (" In such a file that selected capabilities share, the functions of the exports the graph contract assigns to "
              "the leaf are replaced: a check that fails there shows that this group of functions is watched, not each of "
              "them.")
ES_BY_CONTRACT = ES_MODULES.rsplit(" Such files", 1)[0] + _ES_SHARED
# The two where the selection holds Python source too and a leaf of it is Node's by its own source (es_leaves):
# said beside what the record says of the Python files, with the same words for what the knockout does.
_ES_SELECTION = "In a selection without Python source, the JavaScript and TypeScript files that one selected leaf owns alone "
ES_BY_LEAF = ("In a selection with Python source, the JavaScript and TypeScript files that a selected leaf of those "
              "languages owns alone (a leaf less than a tenth of whose own source is Python) " + ES_MODULES[len(_ES_SELECTION):])
ES_BY_LEAF_BY_CONTRACT = ES_BY_LEAF.rsplit(" Such files", 1)[0] + _ES_SHARED
# What the issue of a check that survived says more where the knockout replaced functions of a file the
# leaf shares (the pair's ``replaced``): the check is not shown to be weak where it reaches the leaf another way.
SHARED_SURVIVAL = (" In the files this leaf shares with other capabilities the knockout replaces only the functions "
                   "the contract assigns to the leaf (the pair's replaced): a check that reaches the leaf there "
                   "through something else (a method inherited from another class, a name bound to a call) is "
                   "not shown to be weak by this.")
# Added to a guarded knocked file: whether the top level of a module is running somewhere up the
# stack. That is a frame the import system marked (its spec, while the module is imported; Python
# 3.7 and later), or one whose globals are a module's own (a spec of the module's name, a real
# file): what loads a module without the import statement, as pytest's importlib mode loads test
# files and conftest.py, as importlib.reload and a lazy loader do. A program's entry (__main__),
# runpy's run_path and exec'd text are no module's top level. Where it cannot tell, it says no
# and the function raises.
_GUARD = """def _nanolize_importing():
    try:
        import sys
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "<module>":
                spec = frame.f_globals.get("__spec__")
                if getattr(spec, "_initializing", False) or (
                        spec is not None and frame.f_globals.get("__name__") == getattr(spec, "name", None) != "__main__"
                        and not frame.f_code.co_filename.startswith("<")):
                    return True
            frame = frame.f_back
    except Exception:
        pass
    return False
"""
MAX_CONTROL_DETAIL = 300  # characters kept for the owner of what a failing control printed, or of the export's error
MAX_BUILT_BYTES = 1024 * 1024 * 1024  # native binaries an export is lent, in all: every export copies them
_SEVERITY = {"passed": 0, "skipped": 1, "failed": 2, "errors": 3}  # a case reported twice keeps its worst outcome
_PYTHON_FRAME = re.compile(r'^\s*File "([^"\n]+)", line \d+, in (\S+)', re.M)  # Python's traceback format
_PYTEST_FRAME = re.compile(r"^([^\s:]+\.py):\d+: in (\S+)", re.M)  # pytest's short format
# The same for any code, a frozen module's and exec'd text too ("<frozen runpy>:88: in _run_code"), with its line.
_PYTEST_ENTRY = re.compile(r"^([^\s:]+\.py|<[^>\n]*>):\d+: in (\S+)[^\n]*\n?", re.M)
# What pytest says when it could not collect or load what it was given: an import that failed. A
# failure of pytest's own (its INTERNALERROR lines) is none of these: it may come after cases failed
# by behavior, and is read apart (_runner_failure, _kill_kind).
_COLLECTION = re.compile(r"ERROR collecting |Interrupted: .*error.*collection"
                         r"|ImportError while loading conftest|Failed to import test module")
_INTERNAL = "INTERNALERROR>"  # before every line of the traceback pytest prints for a failure of its own
RUNNER_ERROR = "knockout_runner_error"  # why a knockout measured nothing: the test runner itself broke
# Why a run with a leaf knocked out gave no verdict on a check of designed files that the compiled toolkit builds
# (nanolize.compiled): the build of the knocked tree gave no program, so no case ran. By how the build ended
# (verification.build_outcome): it failed (the knockout made code the compiler or the linker refuses), it took
# longer than a build may, or the toolchain was not there. None of them is a kill: nothing a test asserts was
# measured, and read as one it would tell a designer that its assertions are weak (not_run, test_problems).
KNOCKED_BUILD = {"failed": "knocked_build_failed", "timed_out": "knocked_build_timed_out",
                 "unavailable": "knocked_build_unavailable"}
# Why such a run gave no verdict though its program was built and ran: the build says which files it really
# compiled knocked out (a file the build shell does not compile into the program is none of them), and none of
# the leaf's files is among them. The knockout was not applied, so a check that passed did not survive anything.
NOT_APPLIED = "knockout_not_applied"
# Why the checks a compiled toolkit builds were not knocked out against a leaf of its language at all: the toolkit
# could not say which files of the leaf a knockout builds changed (it raised when it was asked for the leaf's
# units of this tree). Nothing was run, so nothing is known of those checks: they are no valid tests of the leaf
# for it (not_run), and never ones that count without evidence. Every other check of the leaf is what it was.
NO_UNITS = "knockout_units_unavailable"
# Why they were not knocked out against a leaf of its language that alone owns source files of it (files a build
# compiles by themselves: no header), where the toolkit answered and named none of them as a file a knockout
# builds changed in this tree: a build shell of listed sources that compiles none of the leaf's files, a leaf
# of Go whose own files are test files. That is no leaf with nothing to knock out: its code is there and no
# knockout reached it, so nothing is known of those checks. As with NO_UNITS they are no valid tests of the
# leaf for it (not_run), never ones that count without evidence, and the record names the files. Every other
# check of the leaf is what it was.
MISSING_UNITS = "knockout_units_missing"
# Why a pair of a leaf of a compiled language that the job has a build shell for (compiled_leaves) is not
# assessable where no knockout of it could run. Main's word for such a pair names Python
# (no_exclusive_python_source), which says nothing true of a leaf of C, Rust or Go; these say what holds for
# it. Every other leaf keeps the word it had: a Python leaf, a leaf of ES modules, a leaf of no language of the
# table, and a leaf of a compiled language in a job without a build shell for it (a job with nothing of the
# compiled toolkit in it is recorded as it always was).
# NO_UNIT: the leaf alone owns no file of its language that a build compiles by itself (its code is all in
# headers: COMPILED_UNITS), so no knockout of it exists, for a check the verifier builds or for any other.
# The word is the one the performance side has for the same leaf.
# UNREACHED: the leaf has such files, and this check is none the verifier builds for the leaf's language (the
# project runs it itself, or it is a designed file of another language): a knockout of compiled code is made
# by the verifier's own build of a check, and reaches no other.
# Either way the check counts for the leaf as it passed on the original, WITHOUT dynamic evidence, exactly as a
# check of a leaf with nothing to replace counts on main, and the record says so in three places: the pair
# (not_assessable, with NOTHING_TO_KNOCK_OUT), an issue for the pair (leaf_knockout_not_assessable) and, where
# no check of the leaf was killed by behavior, the coverage's warning (selected_leaf_knockout_not_assessable).
# No such pair has a kill_kind: nothing reads it as a test that a knockout validated.
NO_UNIT = "no_own_compile_unit"
UNREACHED = "check_not_built_by_verifier"
# Every reason of a pair that counts without a knockout (discriminates): main's and the two above.
NOTHING_REPLACED = NOTHING_TO_REPLACE | {NO_UNIT, UNREACHED}
# What the record's issue says of such a pair, by its reason (main's sentence for every other reason).
_NOT_ASSESSABLE = {
    NO_UNIT: "This leaf alone owns no source file that a build compiles by itself (its code is in headers), so no "
             "knockout of it is possible; the check counts for it without dynamic evidence.",
    UNREACHED: "The knockout of this leaf's compiled source is made in the verifier's own build of a designed file "
               "and does not reach this check, which the verifier does not build for the leaf's language; the check "
               "counts for the leaf without dynamic evidence.",
}
# On a pair of the toolkit's whose run left or changed something in the kept export that is no changed input of
# the export's other checks (a scratch file, a log, a directory it made, a data file): the export was put back
# to what it was after the run, and the run's verdict stands as it would in an export of its own. Where the run
# changed what main asks about (a source, test or dependency file), the pair is void and says that instead.
PUT_BACK = "put_back"
# What a validity record says more where a leaf of a compiled language was knocked out against a check the
# compiled toolkit builds (compiled_sources, _Kept), and for each of the languages what a knockout of it leaves.
_COMPILED = ("the source files of such a language "
            "(C and C++, Rust, Go) that one selected leaf owns alone are knocked out against the checks of designed "
            "test and scenario files that the verifier builds for that language, and against no other check. Every "
            "function such a file defines then ends the case that enters it, while what the program runs before its "
            "cases (initialisation) runs as written; no source of the export is rewritten. The knockouts of one "
            "language run one after another in one export of the commit, which is built once and then only where a "
            "knockout changes it, and a kill counts when it is found again there. A check of such a leaf that the "
            "project runs itself (its own test runner, a program) is not reached by this knockout and counts for the "
            "leaf as it does without it. A case that enters no function of the leaf (it only reads the leaf's data) "
            "is not shown to depend on it. A knocked build that gives no program is no evidence of anything "
            "(knocked_build_failed), and neither is a run whose build compiled none of the leaf's files knocked out "
            "(knockout_not_applied).")
COMPILED = "Except for the compiled languages the job has a build shell for: " + _COMPILED
# The same as the record's FIRST sentence, where the selection holds no Python source and no ES module was knocked
# out: the compiled knockout is then all that was knocked out, and main's first sentence, which speaks of Python
# files, says nothing of the job. Followed by what each language's knockout leaves and by COMPILED_REST.
COMPILED_FIRST = "Knockouts are of the compiled languages the job has a build shell for: " + _COMPILED
COMPILED_REST = "Files that selected capabilities share and other languages are not assessed."
COMPILED_UNITS = {
    languages.CPP: "C and C++: the unit is a source file the build shell compiles. Code in a header (a template, an "
                   "inline function) is compiled into the files that include it, so it is not knocked out with the "
                   "leaf that owns the header, and a leaf whose code is all in headers has no knockout.",
    languages.RUST: "Rust: the unit is a source file. A const fn is left as it is (it may be evaluated while the "
                    "crate is compiled), and so is a function the reader of the text cannot place.",
    languages.GO: "Go: the unit is a source file that is no test file. A function written in assembly, a file that "
                  "uses cgo and a function marked go:nosplit are left as they are.",
}


# Who is told how far a run of knockouts is, or None: a function taking keyword counts, set by the job step
# that runs a capture or a trial (job_tools.freeze) for the length of that step. Nothing depends on it, and
# it keeps its own failures to itself. What is raised under it all the same is the stop of the job (its
# worker raises one in the main thread wherever that thread is) and goes on: nothing here catches it.
PROGRESS = contextvars.ContextVar("nanolize_knockout_progress", default=None)
# The state directories in whose stores (codegraph_tool) the structure index is looked for that a plan is
# bound to, or None: set by a job's step for as long as it runs (job_tools.freeze._telling, with the stores
# of the job's state). Where the plan of a matrix is bound and a store holds the index of its source, the
# functions of the leaves' JavaScript and TypeScript files are the index's, and the reader gives their
# bodies (structure_places, es_knockout.knock). Unset (no job: a capture by hand), for a plan without a
# binding, an index that is not found or cannot be read, and a file the index does not hold as the tree
# has it, the functions are the ones nanolize's own reader lists. A pair says which it was (FUNCTIONS).
STRUCTURE = contextvars.ContextVar("nanolize_knockout_structure", default=None)
PLACES = "knockout_places"  # in the plan a matrix runs with: {file: [[line, column, name]]}, on a compute node too
FUNCTIONS = "functions_from"  # on a pair of a leaf with ES modules: where the knocked functions were taken from
PARTLY = "partly_knocked_out"  # on a pair that survived: what its ``unreplaced`` names holds code that was not replaced
# Where a pair was judged through a built extension module of its leaf (extension_knockout: the functions the
# module hands out raised in the check's process) the pair names the modules (extension_knockout.PAIR). What a
# record's issue says of a check that passed there, and what the record says once of such knockouts.
EXTENSION_SURVIVAL = ("The check still passed when everything a knocked run replaces of this leaf's built extension "
                      "module raised (the pair's extension names the modules): it calls none of that in a process "
                      "that loads the verifier's startup file.")
EXTENSION_PARTLY = ("The check passed when the functions of this leaf's built extension module raised, and a knocked "
                    "run leaves something of the module as it is (the pair's unreplaced), through which the check "
                    "may reach the leaf: nothing is shown, and the check counts for the leaf without dynamic evidence.")
EXTENSION_NOT_KNOCKED = ("This leaf's own files are built into an extension module that was not knocked out under "
                         "this check (the pair's " + extension_knockout.UNPROBED + " says why); the check counts "
                         "for the leaf without dynamic evidence.")
EXTENSION_KNOCKED = (
    "For a leaf whose own files are built into an extension module of a Python package and that has no Python "
    "function of its own, what the built module hands out was replaced by functions that raise (a pair's "
    "extension names the modules): the functions of the module and of a submodule it makes, and the methods "
    "and constructors of its classes and what their properties compute, where a class takes other members. "
    "That was done under the leaf's checks "
    "whose command is a Python interpreter that loads a startup file; a process that reads no PYTHONPATH or "
    "runs no startup file (python -I, -E, -S) is not reached. A module is the leaf's where it lies beside a "
    "source file of the leaf and is named as that file, else where it is the one native binary the record says "
    "the preparation built from the leaf's files. All functions of a module are replaced together, so two "
    "leaves whose files are built into one module are not told apart. Where a knocked run leaves something of "
    "a module as it is, a check that passed counts as it does without this knockout (" + PARTLY + ", with what "
    "was left under unreplaced).")
INDEXED, READ, BOTH = "structure_index", "reader", "structure_index_and_reader"


def _ends(deadline):
    """The wall-clock time the monotonic ``deadline`` falls on, as an ISO time; None for none."""
    if not math.isfinite(deadline):
        return None
    from datetime import datetime, timezone
    return datetime.fromtimestamp(time.time() + deadline - time.monotonic(), timezone.utc).isoformat()


def requested_policy(value):
    """What an interface asks for: the default policy unless one is given; False turns validation off."""
    return {} if value is None else value


def sized_budget(plan, job_timeout):
    """Seconds each run of knockouts (the baseline's, and each trial of designed tests) gets when
    the owner names no ``budget_seconds``: 90 s for each retained check
    and 60 s for each selected leaf, at least DEFAULT_POLICY's hour and at most a quarter of the
    job's time limit (and the policy's maximum). An hour fits a small library; a repository with
    160 checks needs most of a working day there. Leaf test design is not sized by it: what it
    takes follows the leaves without a valid test, a session each (execution._design_window)."""
    kept = set(plan["selection"]["kept"])
    # A count check (capabilities.count_checks) is in no knockout: it adds nothing to the budget or the number.
    checks = sum(1 for check in plan["manifest"]["checks"]
                 if (not set(check.get("capabilities", [])) or set(check.get("capabilities", [])) & kept)
                 and check.get("count") is not True)
    leaves = len(selected_leaves(plan))
    seconds = max(DEFAULT_POLICY["budget_seconds"], 90 * checks + 60 * leaves)
    return {"checks": checks, "leaves": leaves,
            "budget_seconds": float(min(seconds, 86400, max(DEFAULT_POLICY["budget_seconds"], job_timeout / 4)))}


def validate_policy(value):
    """None (validation off, also for False) or the complete policy; unknown fields are rejected."""
    if value is None or value is False:
        return None
    for key in REMOVED_POLICY.keys() & (value.keys() if isinstance(value, dict) else ()):
        raise ValueError(REMOVED_POLICY[key])
    if not isinstance(value, dict) or set(value) - DEFAULT_POLICY.keys() - OPTIONAL_POLICY:
        raise ValueError("check_validation accepts only: " + ", ".join(sorted({*DEFAULT_POLICY, *OPTIONAL_POLICY})))
    policy = {**DEFAULT_POLICY, **value}
    if policy.get("test_template") is None:
        policy.pop("test_template", None)
    else:  # how one designed test file runs, for a job none of whose retained checks is a pytest check
        from .leaf_test_design import _template
        policy["test_template"] = _template(policy["test_template"])
    for key in ("designer_seconds", "runner_workers", "scenarios", "internal_clock_tests", "extension_knockout"):
        if policy.get(key) is None:
            policy.pop(key, None)
    if type(policy.get("extension_knockout", True)) is not bool:
        raise ValueError("check_validation.extension_knockout must be true or false")
    if policy.get("internal_clock_tests", "attempt") not in ("attempt", "unverifiable"):
        raise ValueError('check_validation.internal_clock_tests must be "attempt" or "unverifiable"')
    if policy.get("scenarios", "designed") not in (False, "designed", "all") or policy.get("scenarios") is True:
        raise ValueError('check_validation.scenarios must be "designed", "all" or false')
    # max_workers: knockout exports checked at once; 1 for checks that share ports or files.
    for key, integer, low, high in (("repetitions", True, 2, 10), ("max_workers", True, 1, 16),
                                    ("light_seconds", False, 0, 300), ("budget_seconds", False, 0.01, 86400),
                                    ("designer_seconds", False, 60, 14400), ("runner_workers", True, 1, 32)):
        if key not in policy:
            continue  # an optional setting the owner did not give
        number = policy[key]
        if type(number) not in ((int,) if integer else (int, float)) or not math.isfinite(number) \
                or not low <= number <= high:
            raise ValueError(f"check_validation.{key} must be a number in [{low}, {high}]")
    if any(type(policy[key]) is not bool for key in ("strict", "design")) \
            or policy["knockout_scope"] not in ("declared", "all"):
        raise ValueError("check_validation.strict and design must be boolean and knockout_scope declared or all")
    if policy["runner_argv"] is not None:  # the job's designers and reviewers; default fresh codex exec
        from .effort_runner import normalize_runner_config
        policy["runner_argv"] = normalize_runner_config({"runner_argv": policy["runner_argv"]})["runner_argv"]
    ref = policy["provenance_ref"]
    if ref is not None and not (isinstance(ref, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", ref)):
        raise ValueError("check_validation.provenance_ref must be a full commit hash or null")
    exemptions = policy["coverage_exemptions"]
    if (not isinstance(exemptions, list) or len(exemptions) > 50 or any(
            not isinstance(item, dict) or set(item) != {"capability", "reason"}
            or not isinstance(item["capability"], str) or not isinstance(item["reason"], str)
            or not item["reason"].strip() or len(item["reason"]) > 1000 for item in exemptions)
            or len({item["capability"] for item in exemptions}) != len(exemptions)):
        raise ValueError("check_validation.coverage_exemptions must name each capability once with a reason")
    policy["coverage_exemptions"] = [dict(item) for item in exemptions]
    return policy


class _Unread(ValueError):
    """A report that is read no further for its size; its argument is the reason parse_junit gives."""


def _report_text(stream):
    """The text of the report in ``stream``, piece by piece, held to what the whole text is held to:
    at most MAX_JUNIT_BYTES of strict UTF-8 (a byte order mark is skipped), no NUL, and nowhere
    the beginning of a document type or entity declaration, whatever it stands in and wherever a
    piece ends: the text from where one may have begun is scanned again with the next piece, with
    its white space as one space (a run of it says the same however long it is, and kept whole it
    would be scanned again with every piece), so what is kept is a dozen characters at most."""
    decoder, size, kept = codecs.getincrementaldecoder("utf-8-sig")(), 0, ""
    while True:
        data = stream.read(_PIECE)
        size += len(data)
        if size > MAX_JUNIT_BYTES:
            raise _Unread(REPORT_TOO_LARGE)
        text = decoder.decode(data, final=not data)
        scanned = kept + text
        if "\x00" in text or (_DECLARATION_FOLLOWED if data else _DECLARATION).search(scanned):
            raise ValueError("unsafe report")
        if not data:
            return
        begun = _DECLARATION_BEGUN.search(scanned)
        kept = re.sub(r"\s+", " ", begun.group()) if begun else ""
        yield text


def _report_events(stream):
    """The start and the end of every element of the report in ``stream``, as its text is read."""
    parser = ET.XMLPullParser(events=("start", "end"))
    for text in _report_text(stream):
        parser.feed(text)
        yield from parser.read_events()
    parser.close()
    yield from parser.read_events()


def _skip_reason(skipped):
    """The reason a case's ``skipped`` element states, and whether the case is a test module that was
    skipped as a whole (COLLECTION_SKIPPED). There the message is pytest's constant and the reason
    stands only in the element's text, behind the module's file and line, which are left out (the
    file is a path of the tree the check ran in); a text that does not read so leaves the constant."""
    message = skipped.get("message", "")
    if message != COLLECTION_SKIPPED:
        return message, False
    found = _COLLECTION_REASON.match((skipped.text or "")[:MAX_SKIP_TEXT])
    try:
        told = ast.literal_eval(found.group("quoted")) if found else None  # one string, as repr wrote it
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        told = None
    return (told[len("Skipped: "):] if isinstance(told, str) else message), True


NODE_CLASS = "test"  # the class name the Node test runner's JUnit report gives every case


def _case_identity(case, above, root=None):
    """What a case of a report is called: its class name and its name, ``classname::name``, as
    pytest and vitest write them (a module or a file, and a test).

    The Node test runner (``node --test --test-reporter=junit``) gives every case the class name
    "test", so two tests of one name were one case, in two files and in two groups of one file
    alike, and the worse outcome stood for both. A case of that report is told apart by what the
    report has: the file it names for the case or for a suite around it (``file``, relative to
    the tree ``root`` the check ran in, so that it is the same on the original and on a
    candidate; newer runners write it), and the names of the suites around the case (its
    ``describe`` groups), as ``file::group > test``. A report without files leaves two top-level
    tests of one name in two files one case, as it was. Such a report is known by its form: the
    class name "test", and the case stands directly in the report or in a suite the runner
    marked with ``disabled``. No case of pytest (always inside its suite "pytest") or of vitest
    (whose class name is the file) is read this way: theirs are called as before."""
    name = case.get("name") or ""
    suites = [item for item in above if item.tag == "testsuite"]
    if case.get("classname", "") != NODE_CLASS or suites and "disabled" not in suites[-1].attrib:
        return case.get("classname", "") + "::" + name
    file = next((item.get("file") for item in (case, *reversed(suites)) if item.get("file")), None)
    where = None
    if file and not os.path.isabs(file):
        where = Path(file).as_posix()
    elif file and root is not None:
        with contextlib.suppress(ValueError, OSError):
            where = Path(os.path.realpath(file)).relative_to(os.path.realpath(root)).as_posix()
    return (where or NODE_CLASS) + "::" + " > ".join([*(item.get("name") for item in suites if item.get("name")), name])


def parse_junit(path, root=None, started=None, tracked=None, runner=None):
    """Case statuses from a bounded, regular UTF-8 JUnit report; case output is never kept.

    With ``root`` (the tree the check ran in), ``case_errors`` also maps at most MAX_FAILED_CASES
    non-passing cases to the error failure_digest.describe allows an author to see; ``tracked`` is
    what the caller listed of that tree before the check ran (see failure_digest). For a case whose
    assertion failed, ``case_assertions`` maps it to what the assertion compared
    (assertion_feedback.compared): kept with the result, and told to nobody but a repair that the
    owner lets read the original. So for ``case_messages``, which maps a failed case of a vitest
    report to {``lines``: the message of its error, ``from``: the file of the frame that raised
    it}, where that frame, the first of the stack after the message's end, is a source file of the
    tree other than the case's own test file (assertion_feedback states the limits). A report is
    vitest's where the check's own command asks for it (``runner``, assertion_feedback.report_form):
    no line of a report says so, and no other report has the field. So for ``case_modules``, which
    maps a case of such a report to the module vitest says could not be found and the file that
    asked for it (case_reports.asked_module), and for ``case_transforms``, which maps one to the
    file that vitest's transform refused (case_reports.asked_transform).

    ``module_failures`` lists failed cases whose traceback passes through a module's
    initialization (an import failed inside the test), as pytest reports record.
    ``case_skips`` says why cases were skipped, where the report states it: the reasons (the
    ``message`` of a case's ``skipped`` element, one bounded line each; the element's text names
    the file in the tree the check ran in and is not kept) with how many cases each skipped, the
    reason of most cases first, at most MAX_SKIP_REASONS of them. A test module that was skipped
    as a whole is one case in the report, whatever number of tests it holds: its reason is read
    from where pytest states it (_skip_reason, which reads the text without the file), and
    ``modules`` of the reason's entry counts such cases. A reason is what a test of the project
    printed: data for whoever reads the record, and in no event. pytest reports a test that
    fails and then errors in teardown twice; it keeps the worse outcome, and of the two errors
    the one the test itself showed.

    The report is read piece by piece and each case is dropped once its status is taken, so what
    is held at a time is one piece, one case and the statuses, whatever the report's size. A
    report that gives no case evidence says why in ``case_evidence_reason``: TOO_MANY_CASES,
    REPORT_TOO_LARGE, IDENTITIES_TOO_LARGE or INVALID_REPORT. One that exceeds a bound is read no
    further, so nothing says what else is wrong with it.

    A report that is a test runner's own and no JUnit file (Jest's JSON report) is read by
    case_reports.read_file, into the same fields: the path is the run's case report, whatever its
    format.
    """
    from . import case_reports
    own = case_reports.read_file(path, root=root, started=started, tracked=tracked, runner=runner)
    if own is not None:
        return own
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)  # here: os.fdopen refuses a directory and leaves its descriptor open
            raise ValueError("non-regular report")
        statuses, importing, errors, assertions = {}, {}, {}, {}  # importing: its keys, in the order they were found
        messages = {}  # of a vitest case: the message of an error the candidate's own tree raised
        asked = {}     # of a vitest case: the module that could not be found, and who asked for it
        transforms = {}  # of a vitest case: the file that the transform refused
        reasons, skips = [], {}  # the reasons cases were skipped for, and for each such case its reason's place there
        seeded = set()  # the cases of vitest (their class name is a TypeScript or JavaScript file): see below
        from .es_imports import reads
        wholes = set()  # of those cases, the ones that are a test module skipped as a whole
        opened, inside, size = [], 0, 0  # the open elements, how many of them are cases, bytes of the identifiers
        with os.fdopen(descriptor, "rb") as stream:
            for event, case in _report_events(stream):
                if event == "start":
                    if not opened and case.tag not in {"testsuite", "testsuites"}:
                        raise ValueError("not a JUnit report")
                    opened.append(case)
                    inside += case.tag == "testcase"
                    continue
                opened.pop()
                inside -= case.tag == "testcase"
                if case.tag == "testcase":
                    identity = _case_identity(case, opened, root)
                    if not case.get("name"):
                        raise ValueError("invalid case identities")
                    if case.get("classname", "") != NODE_CLASS and reads(case.get("classname", "")):
                        seeded.add(identity)
                    if identity not in statuses:
                        size += len(identity.encode())
                        if len(statuses) >= MAX_CASES:
                            raise _Unread(TOO_MANY_CASES)
                        if size > MAX_CASE_BYTES:
                            raise _Unread(IDENTITIES_TOO_LARGE)
                    tags = {child.tag for child in case}
                    outcome = ("errors" if "error" in tags else "failed" if "failure" in tags
                               else "skipped" if "skipped" in tags else "passed")
                    failure = case.find("error") if outcome == "errors" else case.find("failure")
                    if failure is not None and identity not in importing \
                            and _module_frames((failure.text or "") + "\n" + failure.get("message", "")):
                        importing[identity] = None
                    if _SEVERITY[outcome] >= _SEVERITY[statuses.get(identity, "passed")]:
                        statuses[identity] = outcome
                        if outcome == "skipped":
                            from .failure_digest import sanitize
                            stated, whole = _skip_reason(case.find("skipped"))
                            reason = sanitize(stated, MAX_SKIP_REASON)
                            if reason and (reason in reasons or len(reasons) < MAX_SKIP_REASONS):
                                if reason not in reasons:
                                    reasons.append(reason)
                                skips[identity] = reasons.index(reason)
                                if whole:
                                    wholes.add(identity)
                        if failure is not None and root is not None and (identity in errors or len(errors) < MAX_FAILED_CASES):
                            from .failure_digest import describe
                            error = describe(failure.get("message", ""), failure.text or "", root, failure.get("type"),
                                             started=started, tracked=tracked)
                            # A test that failed and then had an error in its teardown is reported twice. What
                            # the test itself showed stays: the teardown's error is the case's only where it
                            # has no other.
                            if error and not (identity in errors and error.get("phase") == "teardown"):
                                errors[identity] = error
                            from .assertion_feedback import compared
                            said = (compared(failure.get("message", ""), failure.text or "")
                                    if outcome == "failed" and error and error["type"] == "AssertionError" else None)
                            if said:
                                assertions[identity] = said
                            else:  # the worse outcome of a case reported twice is no assertion
                                assertions.pop(identity, None)
                            # A vitest case that ended in an error raised by a source file of the tree: its
                            # message and that file (assertion_feedback states when; a report is vitest's by
                            # the check's own command, so a Python report is never read this way).
                            thrown = None
                            if not said and outcome == "failed" and error and runner == "vitest":
                                from .assertion_feedback import apart, raised
                                from .failure_digest import raising_file
                                found = apart(failure.get("message", ""), failure.text or "")
                                raiser = raising_file(found[1], root, started, tracked) if found else None
                                # The message as the body holds it, with its lines and the error's name.
                                lines = raised(found[0].splitlines()) if raiser else None
                                if lines and raiser != (case.get("file") or case.get("classname")):
                                    thrown = {"lines": lines, "from": raiser}
                            if thrown:
                                messages[identity] = thrown
                            else:
                                messages.pop(identity, None)
                            # A module that could not be found, as vitest says it (a test file that does not
                            # load is a case of its own): what was asked for, and who asked. The message is
                            # the report's own attribute.
                            module = None
                            if error and runner == "vitest":
                                from .case_reports import asked_module
                                module = asked_module(failure.get("message", ""), root, started, tracked)
                            if module:
                                asked[identity] = module
                            else:
                                asked.pop(identity, None)
                            # And a file that vitest's transform refused, by the same reading of the body.
                            refused = None
                            if error and runner == "vitest" and not module:
                                from .case_reports import asked_transform
                                refused = asked_transform(failure.text or "", root, started, tracked)
                            if refused:
                                transforms[identity] = refused
                            else:
                                transforms.pop(identity, None)
                if opened and not inside:
                    # Nothing reads it again: not a case that has been read, and nothing else outside a case.
                    # What stands inside a case stays until that case ends, which reads its children.
                    opened[-1].remove(case)
    except _Unread as unread:
        return {"case_evidence": "unavailable", "case_evidence_reason": unread.args[0]}
    except (OSError, UnicodeError, ValueError, ET.ParseError):
        return {"case_evidence": "unavailable", "case_evidence_reason": INVALID_REPORT}
    # A property test of ``@fast-check/vitest`` is named with the seed its run drew, ``label (with
    # seed=<number>)``: another name in every run of the original itself, so its cases were lost and new in
    # every repeat, and the whole check was no criterion and a valid test of no leaf. A case of vitest is called
    # without that ending where the name is then still one case's alone (case_reports.unseeded); nothing else of
    # a name changes, and a name of any other runner is kept as it is.
    short = case_reports.unseeded(statuses, seeded.__contains__)
    if short:
        statuses, importing, errors, assertions, skips, messages, asked = (
            {short.get(key, key): value for key, value in kept.items()}
            for kept in (statuses, importing, errors, assertions, skips, messages, asked))
        wholes = {short.get(key, key) for key in wholes}
    cases = {key: sum(value == key for value in statuses.values()) for key in ("passed", "failed", "errors", "skipped")}
    cases["executed"] = len(statuses) - cases["skipped"]
    # A case that was reported again with a worse outcome was not skipped: its reason counts for nothing.
    counted, modules = [0] * len(reasons), [0] * len(reasons)
    for identity, place in skips.items():
        counted[place] += statuses[identity] == "skipped"
        modules[place] += statuses[identity] == "skipped" and identity in wholes
    skipped = sorted(({"reason": reason, "cases": count, **({"modules": whole} if whole else {})}
                      for reason, count, whole in zip(reasons, counted, modules) if count),
                     key=lambda item: (-item["cases"], item["reason"]))
    return {"case_evidence": "available", "cases": cases, "case_status": statuses,
            **({"case_skips": skipped} if skipped else {}),
            **({"module_failures": list(importing)} if importing else {}),
            **({"case_errors": errors} if errors else {}),
            **({"case_assertions": assertions} if assertions else {}),
            **({"case_messages": messages} if messages else {}),
            **({"case_modules": asked} if asked else {}),
            **({"case_transforms": transforms} if transforms else {})}


def _unread(reason):
    """What the issue of a check says that asked for a case report and has no case evidence
    (``reason``: parse_junit's ``case_evidence_reason`` of the original's run). A report that
    exceeds a bound was written, so the issue says which bound and what the owner can do; every
    other report is one that was not written or cannot be read. A report that was read and whose
    cases were given up for the size of the job's records (core.RECORDS_TOO_LARGE) is said apart."""
    if reason == core.RECORDS_TOO_LARGE:
        return ("The check asks for a " + core.JUNIT_PATH + " report and wrote one, but the baseline holds the "
                "results of all checks, and with the cases of this report it "
                "could not be read again (a record is read up to %g MiB). Its cases were given up when the baseline "
                "was captured, so the check has no case evidence and is judged by how its run ends."
                % (core.MAX_BASELINE_BYTES / 2 ** 20))
    said = {
        TOO_MANY_CASES: "the one it wrote holds more than %d test cases, the most that are read from one report"
                        % MAX_CASES,
        REPORT_TOO_LARGE: "the one it wrote is larger than %g MiB, the most that is read" % (MAX_JUNIT_BYTES / 2 ** 20),
        IDENTITIES_TOO_LARGE: "the identifiers of the test cases in the one it wrote are larger than %g MiB together, "
                              "the most that are kept for one check" % (MAX_CASE_BYTES / 2 ** 20),
    }.get(reason)
    if said is None:
        return "The check asks for a " + core.JUNIT_PATH + " report but wrote no readable one."
    return ("The check asks for a " + core.JUNIT_PATH + " report, and " + said + ", so the check has no case "
            "evidence. Split it into checks that each report fewer cases (one for a test file, or for a -k expression).")


def selected_leaves(plan):
    """Selected capabilities without a selected child: leaves of the graph, or parents that own source.

    A parent whose children were all excluded is an empty group unless it owns files.
    """
    kept = set(plan["selection"]["kept"])
    selected_parents = {node.get("parent") for node in plan["capabilities"] if node["id"] in kept}
    parents = {node.get("parent") for node in plan["capabilities"]}
    return sorted(node["id"] for node in plan["capabilities"] if node["id"] in kept
                  and node["id"] not in selected_parents and (node["files"] or node["id"] not in parents))


def knockout_pairs(plan, scope):
    """check -> the selected leaves a capture knocks out against it under the policy's knockout_scope
    ``scope``, for every retained check: the leaves the check declares ("declared"), or every selected
    leaf ("all"). A check with none is outside the scope."""
    leaves = selected_leaves(plan)
    return {check["name"]: [leaf for leaf in leaves if scope == "all" or leaf in check["capabilities"]]
            for check in plan["checks"]["retained"]}


def _owners(plan):
    """file -> the selected capabilities that own it, as a knockout counts them: a file the job keeps
    as the original's (the manifest's ``carry``) is none of a capability of which an author
    writes another file. A knockout asks whether a test notices that a leaf's code is gone, to
    say that the test is a valid one of the leaf. A kept file is in every candidate as it is, so
    in a leaf that also has files an author writes, a test that fails only when the kept file is
    taken out watches code no author writes: it said "valid" of a leaf whose written files
    nothing watched. No knockout of such a leaf rewrites a kept file, withholds what was built
    from one, or slows one. A capability whose every file is kept has nothing an author writes:
    its kept files are all a knockout can take out, and that still says whether a check watches
    the kept code at all (the delivery's "carried, not verified by a valid test")."""
    from .capabilities import carried_paths, wholly_carried
    kept, carried = set(plan["selection"]["kept"]), set(carried_paths(plan))
    owners, wholly = {}, wholly_carried(plan)  # a file that holds nothing beside the kept ones leaves it whole
    for node in plan["capabilities"]:
        whole = node["id"] in wholly
        for name in node["files"] if node["id"] in kept else ():
            if name not in carried or whole:
                owners.setdefault(name, set()).add(node["id"])
    return owners


def kept_sources(plan):
    """leaf -> the files of it that the job keeps as the original's and that no knockout of the leaf
    therefore touches (_owners), sorted; only the selected leaves that have any. A leaf whose every
    file is kept has none here: its kept files are what its knockout takes out. What a test's
    designer is told before it writes (leaf_test_design: the payload's ``kept_files``) and after a
    file passed with the leaf knocked out: a test that exercises only the code of such a file cannot
    fail the knockout, and nothing else said why."""
    from .capabilities import carried_paths, wholly_carried
    carried, wholly, leaves = set(carried_paths(plan)), wholly_carried(plan), set(selected_leaves(plan))
    found = {node["id"]: sorted(name for name in node["files"] if name in carried)
             for node in plan["capabilities"] if node["id"] in leaves and node["id"] not in wholly}
    return {leaf: files for leaf, files in found.items() if files}


# A compiled language has a build shell where the manifest names one (``build_shells``), and Rust and Go
# also where the project's own package file stands at its top: the toolkit makes the shell from that.
_SHELL_FILES = {languages.RUST: "Cargo.toml", languages.GO: "go.mod"}


def own_sources(plan):
    """leaf -> the source files it alone owns among the selected capabilities, of any language, sorted,
    for every selected leaf: what says which language a leaf is of (leaf_languages) and whether it
    has anything a slowdown or a knockout could change alone. A file the job keeps as the
    original's is none of a leaf an author writes other files of (_owners: exclusive_sources is
    this for one ecosystem)."""
    owners = _owners(plan)
    return {leaf: sorted(name for name, ids in owners.items() if ids == {leaf}) for leaf in selected_leaves(plan)}


def source_sizes(plan, files):
    """{file: its size} for ``files`` as the plan measured them, in one unit for all of them: tokens where
    the plan's size measurement has every file, else lines where its inventory has, else None (a
    language's part of a leaf is then counted by files). A file of no token or no line has the size 0,
    which is a size: the empty ``__init__.py`` of a package or an empty header does not make its whole
    leaf one whose files are only counted."""
    for listed, key in (((plan.get("size_measurement") or {}).get("inventory"), "tokens"), (plan.get("inventory"), "lines")):
        if isinstance(listed, dict):
            found = {name: (listed.get(name) or {}).get(key) if isinstance(listed.get(name), dict) else None for name in files}
            if files and all(type(size) is int and size >= 0 for size in found.values()):
                return found
    return None


def leaf_languages(plan):
    """leaf -> the language it is of (a name of languages.py: "python", "node", "cpp", "rust", "go"), or
    None for a leaf that alone owns no source of the table, for every selected leaf.

    The one place that says it. Which generator designs a leaf's tests, its scenario files and its
    benchmark files, what a knockout of it rewrites and what a slowdown of it changes are all decided
    by the leaf and never by the selection: one Python script in a selection of C++ leaves makes none
    of them Python's, and a C++ leaf beside Python leaves is the C++ generator's. The plan alone is
    read, no tree: what is asked before a job is submitted and what its steps ask get one answer.

    The rule, of the source files the leaf alone owns (own_sources), by their sizes as the plan
    measured them (source_sizes: tokens, else lines, else by the number of files):

    - A leaf without Python source is of the language that holds the most of it
      (languages.leaf_language): Rust and Go, C and C++, Node.
    - A leaf that owns Python source is Python's, as it always was: its Python functions are knocked
      out and slowed, and its tests and benchmarks are Python files. A thin Python wrapper over a C
      or Rust extension is measured and knocked out through the wrapper, and nothing changes for it
      in a job that has none of the new fields.
    - Unless less than a tenth of the leaf's own source is Python (languages.PYTHON_FLOOR: its
      Python files are scripts beside code of another language) AND the language that holds the most
      can be used for the leaf in this job without anything being read from a tree: a compiled
      language only where the MANIFEST names a build shell for it (``build_shells``, an explicit
      entry: the shell a toolkit would read from Cargo.toml or go.mod does not count here), Node
      always (its generators need no shell). So a C++ leaf with one stray script is C++'s once the
      host declared the shell, and a TypeScript leaf with a generator script is Node's."""
    manifest = plan.get("manifest") if isinstance(plan.get("manifest"), dict) else {}
    named = manifest.get("build_shells") if isinstance(manifest.get("build_shells"), dict) else {}
    found = {}
    for leaf, files in own_sources(plan).items():
        language = languages.leaf_language(files, source_sizes(plan, files))
        if language not in (None, languages.PYTHON) and not named.get(language) \
                and any(languages.of_path(name) == languages.PYTHON for name in files) \
                and any(languages.generator(language, kind) == "compiled" for kind in languages.KINDS):
            language = languages.PYTHON  # no shell was declared for the other language: the leaf is what it was
        found[leaf] = language
    return found


def build_shells(plan):
    """{language: True} for the compiled languages of the table that ``plan``'s job can build designed
    files for: the manifest names a build shell for it (``build_shells``, by the language's name), or
    the language is one whose toolkit makes the shell from the project's own package file and the plan
    lists that file at the project's top (Cargo.toml, go.mod). Names alone are read, as everything a
    plan is asked before a job is submitted."""
    manifest = plan.get("manifest") if isinstance(plan.get("manifest"), dict) else {}
    named = manifest.get("build_shells") if isinstance(manifest.get("build_shells"), dict) else {}
    measured = plan.get("size_measurement") if isinstance(plan.get("size_measurement"), dict) else {}
    listed = set()
    for files in (plan.get("inventory"), measured.get("inventory"), measured.get("excluded_files")):
        listed.update(files if isinstance(files, dict) else ())
    return {name: True for name, entry in languages.LANGUAGES.items() if entry.toolkit is not None
            and (named.get(name) or _SHELL_FILES.get(name) in listed)}


def compiled_leaves(plan, root=None):
    """leaf -> (language, build shell) for the selected leaves whose designed tests the compiled
    toolkit builds (nanolize.compiled): the leaf's language (leaf_languages) has the generator
    "compiled" for test files, and the job has a build shell for that language. Only these leaves
    are designed, knocked out and measured through the toolkit; every other leaf is what it is
    without it, so a plan none of whose leaves is here is read exactly as before.

    With ``root`` (a tree of the plan's commit) the shell is the one the toolkit builds with: the
    manifest's ``build_shells`` entry of the language, normalized, else what the toolkit reads from
    the tree itself (compiled.shell_of: Cargo.toml's package, go.mod's module). A language whose
    shell the toolkit refuses or does not find, or whose toolkit is not part of this installation,
    has none, and its leaves are not here.

    Without a tree (``root`` None: what is asked of a plan before a job is submitted) names alone
    are read (build_shells): the shell is then the manifest's entry as it is written, or None where
    the toolkit would read it from the tree."""
    manifest = plan.get("manifest") if isinstance(plan.get("manifest"), dict) else {}
    named = manifest.get("build_shells") if isinstance(manifest.get("build_shells"), dict) else {}
    known = build_shells(plan) if root is None else {}
    found, shells = {}, {}
    for leaf, language in leaf_languages(plan).items():
        if languages.generator(language, "test") != "compiled":
            continue
        if language not in shells:
            shells[language] = _build_shell(manifest, language, root) if root is not None \
                else (language in known, named.get(language) or None)
        there, shell = shells[language]
        if there:
            found[leaf] = (language, shell)
    return found


def _build_shell(manifest, language, root):
    """(whether ``language`` has a build shell in the tree ``root``, that shell): compiled.shell_of,
    with every way it has of saying no."""
    from . import compiled
    try:
        shell = compiled.shell_of(manifest, language, root)
    except (ValueError, OSError):
        return False, None
    return shell is not None, shell


def python_plan(plan):
    """Whether the selection of ``plan`` holds a Python file (ecosystems.selection_has_python: the files of
    the capabilities it keeps; every capability's for a plan without a selection). Without any, the job
    is one on a project of another language, and every leaf of it is judged as such a job's leaves
    always were: its ES modules are knocked out (es_leaves), and a leaf of source no knockout rewrites
    counts as it passed (nothing_to_knock_out). Python files that no selected capability owns (a
    TypeScript project's helper scripts) do not make the job a Python one.

    With Python source in the selection the line is drawn leaf by leaf, by each leaf's own language
    (leaf_languages), and no longer once for the selection: one Python script made every C++
    capability of a real project a leaf of a Python project. A leaf that is Python's, and a leaf of
    no language of the table (a shell script, a stylesheet), is judged exactly as it always was
    there. A leaf of JavaScript or TypeScript, or of a compiled language, is judged as the same leaf
    is in a selection without Python (foreign_leaves: es_leaves, nothing_to_knock_out, python_leaves)."""
    return ecosystems.selection_has_python(plan)


def foreign_leaves(plan):
    """leaf -> its language, for the selected leaves of a selection WITH Python source that are of
    another language of the table by their own source (leaf_languages: "node", "cpp", "rust", "go").
    {} for a selection without Python source, where no leaf is told apart from the others."""
    if not python_plan(plan):
        return {}
    return {leaf: language for leaf, language in leaf_languages(plan).items() if language not in (None, languages.PYTHON)}


def python_leaves(plan):
    """The selected leaves the Python knockout takes: every leaf but one that is another language's in
    a selection with Python source (foreign_leaves). Such a leaf owns Python only as a script beside
    its code (less than a tenth of it, leaf_languages), and a check of it that does not run the script
    would be shown to watch nothing; the same leaves get no pytest designer. A leaf that is Python's
    is knocked out exactly as it always was."""
    foreign = foreign_leaves(plan)
    return frozenset(leaf for leaf in selected_leaves(plan) if leaf not in foreign)


def es_leaves(plan):
    """The selected leaves whose ES modules the knockouts of ``plan`` rewrite, where the table of
    ecosystems lets a knockout replace their functions. In a selection without Python source: every
    leaf, against every check of the plan, whatever program starts it (a test runner, a launcher,
    ``make`` and a shell script all load JavaScript there, and nothing else can be what a check
    loads). In a selection with Python source: the leaves that are Node's by their own source
    (leaf_languages), against every check too; the ES modules of every other leaf (a Python leaf's
    browser script) are not touched, as they never were."""
    if not ecosystems.get(ecosystems.NODE).knockouts:
        return frozenset()
    if not python_plan(plan):
        return frozenset(selected_leaves(plan))
    return frozenset(leaf for leaf, language in foreign_leaves(plan).items() if language == languages.NODE)


def es_knocked(plan, leaf=None):
    """Whether the knockouts of ``plan`` rewrite ES modules: those of ``leaf``, or (asked without a
    leaf) those of any leaf at all. See es_leaves: every leaf's in a selection without Python
    source, a Node leaf's in one with it."""
    if leaf is not None:
        return leaf in es_leaves(plan)
    return bool(ecosystems.get(ecosystems.NODE).knockouts and (not python_plan(plan) or es_leaves(plan)))


def _no_source(plan, leaf):
    """Why a leaf with no file to knock out is not assessable: NO_EXCLUSIVE for a leaf of ES modules
    without a Python file in a plan whose knockouts rewrite ES modules (its files are all shared),
    else the reason every such leaf had."""
    files = next((node.get("files") or () for node in plan["capabilities"] if node["id"] == leaf), ())
    return NO_EXCLUSIVE if es_knocked(plan, leaf) and es_knockout.among(files) and not ecosystems.has_python(files) \
        else "no_exclusive_python_source"


def exclusive_sources(plan, ecosystem=ecosystems.PYTHON):
    """leaf -> the Python source files that it alone owns among the selected capabilities, sorted, for
    every selected leaf. What a knockout rewrites whole, and what says whether a leaf is slowed at
    all: a leaf with none is not slowed and gets no performance file, and is knocked out only
    where a graph contract assigns it functions of a file it shares (knockout_sources). Not a
    file the job keeps as the original's, in a leaf an author writes other files of (_owners).

    ``ecosystem``: the same for the source files of another ecosystem of the table (ecosystems:
    "node" for JavaScript and TypeScript, without their declaration files), which a knockout
    rewrites too (knockout_sources) and nothing slows."""
    def own(name):
        return name.endswith(".py") if ecosystem == ecosystems.PYTHON else ecosystems.is_source(name, ecosystem)
    return {leaf: sorted(name for name, ids in _owners(plan).items() if ids == {leaf} and own(name))
            for leaf in selected_leaves(plan)}


def shared_sources(plan, ecosystem=ecosystems.PYTHON):
    """leaf -> the Python source files that it owns together with another selected capability, for
    every selected leaf: no knockout rewrites such a file whole (exclusive_sources). A kept file
    counts for the capabilities _owners gives it. ``ecosystem``: the same for the source files of
    another ecosystem (exclusive_sources)."""
    def own(name):
        return name.endswith(".py") if ecosystem == ecosystems.PYTHON else ecosystems.is_source(name, ecosystem)
    owners = _owners(plan)
    return {leaf: sorted(name for name, ids in owners.items() if leaf in ids and len(ids) > 1 and own(name))
            for leaf in selected_leaves(plan)}


def contract_exports(plan):
    """leaf -> {file: the exports of the file that are the leaf's, sorted}, for the JavaScript and
    TypeScript files that a selected leaf of a graph-contract manifest shares with another selected
    capability: what a knockout of the leaf replaces there (es_knockout.knock's ``only``), as
    contract_functions says it for a Python file. An export is the leaf's when the leaf's interface
    states it: "Export name of path" (graph_contract.es_entry, read by es_names). {} for a manifest
    without a graph contract, where the table of ecosystems does not let a knockout replace such
    functions, and where no leaf's interface names an export of a file it shares.

    Only names are read here, no file: which function an export is, is for the knockout to find in
    the file's text (the function or the class of that name in the file, with its methods; an
    export the file only passes on from another module has nothing to replace there)."""
    from . import graph_contract
    manifest = plan.get("manifest")
    knocked = es_leaves(plan) if graph_contract.enabled(manifest) else frozenset()
    if not knocked:
        return {}
    found = {}
    for leaf, paths in shared_sources(plan, ecosystems.NODE).items():
        for entry in graph_contract.es_names(manifest, {leaf}) if paths and leaf in knocked else ():
            path, _, name = entry.rpartition(":")
            if path in paths:
                found.setdefault(leaf, {}).setdefault(path, set()).add(name)
    return {leaf: {path: sorted(names) for path, names in sorted(files.items())} for leaf, files in found.items()}


def contract_functions(plan, root):
    """leaf -> {file: the functions of the file that are the leaf's, sorted}, for the Python files
    that a selected leaf of a graph-contract manifest shares with another selected capability:
    what a knockout of the leaf replaces there, and a slowdown slows, beside the files that are
    the leaf's alone (exclusive_sources). {} for a manifest without a graph contract, and for
    one none of whose selected leaves shares a Python file: nothing is read then, and every
    knockout is what it was.

    A file that several capabilities are mapped to is no leaf's own, so no knockout touched it,
    and a leaf whose code lives in such a file (one large module behind several capabilities)
    had tests no knockout could check. A graph contract says which public names are whose
    (graph_contract.names). The functions of a leaf in a file it shares are those the contract
    assigns to it, read in the source under ``root`` (graph_contract.definitions: a name is
    followed through the modules that only pass it on): a function or a method that one of the
    leaf's names is, and, for a class that one of its names is, the public methods of the
    class's own body that the contract does not state by name for another capability (a
    listed class stands for its members). Each is named as the file holds it: ``name`` for a
    function of the module, ``Class.name`` for a method.

    Nothing else of the file is the leaf's: not what the module runs while it is imported,
    not a function the contract assigns to another capability or to none, and no private
    helper (but one the contract states by name). So a test that fails under this knockout
    shows that a function of this group is watched, not that each of them is."""
    from . import graph_contract
    manifest = plan.get("manifest")
    if not graph_contract.enabled(manifest):
        return {}
    shared = shared_sources(plan)
    if not any(shared.values()):
        return {}
    stated = {node["id"]: graph_contract.names(manifest, {node["id"]}) for node in manifest["capabilities"]}
    every = sorted({name for names in stated.values() for name in names})
    found = graph_contract.definitions(root, set(plan.get("inventory") or ()), every, graph_contract.module_evidence(every))
    functions = {}  # leaf -> {file: {the name of a function in it}}
    for leaf, paths in shared.items():
        if not paths:
            continue
        # What the contract states by name for another capability is that capability's, whatever class it is in.
        others = {found[name][:2] for capability, names in stated.items() if capability != leaf
                  for name in names if name in found and found[name][2] == "function"}
        for name in stated.get(leaf, ()):
            if name not in found or found[name][0] not in paths:
                continue
            path, parts, kind = found[name]
            if kind == "function":
                functions.setdefault(leaf, {}).setdefault(path, set()).add(".".join(parts))
                continue
            for method in _class_methods(Path(root) / path, parts):
                if graph_contract._public(method) and (path, (*parts, method)) not in others:
                    functions.setdefault(leaf, {}).setdefault(path, set()).add(".".join((*parts, method)))
    return {leaf: {path: sorted(names) for path, names in sorted(paths.items())} for leaf, paths in functions.items()}


def _class_methods(path, parts):
    """The names of the functions that the class ``parts`` (its name, inside the classes before it)
    of the Python file at ``path`` defines in its own body; none for a file or a class that
    cannot be read."""
    try:
        body = ast.parse(path.read_bytes()).body
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    for part in parts:
        node = next((item for item in _statements(body) if isinstance(item, ast.ClassDef) and item.name == part), None)
        if node is None:
            return []
        body = node.body
    return [item.name for item in _statements(body) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _statements(body):
    """The statements of a module's or a class's ``body`` with those of the blocks in it that are no
    scope of their own (if, try, with, loops): where a function or a class of it may be defined."""
    for node in body:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for block in ("body", "orelse", "finalbody"):
                yield from _statements(getattr(node, block, None) or [])
            for handler in getattr(node, "handlers", None) or []:
                yield from _statements(handler.body)


def _functions(body, prefix=""):
    """(name, statement) of every function that ``body`` (a module's, a class's) defines, named as
    contract_functions names one: ``name`` for a function of the module, ``Class.name`` for a
    method. Every statement that defines one, also one of two under an ``if``."""
    for node in _statements(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node
        elif isinstance(node, ast.ClassDef):
            yield from _functions(node.body, prefix + node.name + ".")


def _named_functions(module, names):
    """The ids of the functions of the parsed ``module`` that ``names`` name (_functions)."""
    names = set(names)
    return {id(node) for name, node in _functions(module.body) if name in names}


def withheld(plan, prepared):
    """leaf -> the entries of ``prepared`` (a baseline's record of what the original's preparation
    left beside the source, baseline_guard._prepared), by path and sorted, that a knockout of the
    leaf withholds from its export; only the selected leaves that have any.

    A knockout replaces Python functions. A capability whose code is compiled (C, C++, CUDA; a
    generated module) is not reached by that: its Python, if it has any, is a build script or a
    wrapper, the export is lent the product the original's preparation built, and every test
    passes with the leaf "knocked out", so the leaf never gets a valid test. What says that a
    leaf is such a one needs no knowledge of a build system: the owner's recipes declare the paths
    they build from (their ``inputs``), and the record says of each entry which paths it may have
    been built from (``from``). The entries withheld for a leaf are those whose ``from`` names a
    file that is no Python source (``.py``, ``.pyi``) and that the leaf alone owns among the
    selected capabilities, or a directory above such a file. A capability's files are the
    snapshot's source files (repository.SOURCE_SUFFIXES), so this reaches C, C++ and CUDA and
    does not reach a source the snapshot counts as none (Cython, Fortran, a protocol file): no
    capability owns such a file. Which recipe built which entry is not
    recorded: the record gives every entry the paths of all the recipes that declare any, so for
    such a leaf every entry the preparation left is withheld, whichever recipe built it. That is
    more than the leaf's own product where the recipes build several things, and it is why a
    check that fails without them is weaker evidence than one a function knockout kills (WITHHELD).
    But for a directory the preparation made and left empty (``kind`` directory): it is a place for
    what checks write and no product of anything, and a check that fails for want of it would be
    read as one that needs what was built.

    This says whose files a recipe builds from, by their names. Whether the leaf is knocked out
    this way is for the knockout of its functions to say: only a leaf in which that found nothing
    to replace is (_knockouts_here: NOTHING_TO_REPLACE), never one with Python functions of its
    own, though it be listed here for a header or a script beside them.

    {} for a record without ``from`` (no recipe declares what it builds from, or the baseline is
    an older one) and for a plan none of whose leaves owns such a file: every knockout is then
    what it was. A kept source is none of a leaf's own here where an author writes other files
    of the leaf (_owners): what was built from it is the original's product, and a check that
    fails without it watches no author's code."""
    owners = _owners(plan)
    found = {}
    for leaf in selected_leaves(plan):
        own = [name for name, ids in owners.items() if ids == {leaf} and not name.endswith((".py", ".pyi"))]
        paths = sorted({entry["path"] for entry in prepared or ()
                        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
                        and entry.get("kind") != "directory"
                        and any(name == source or name.startswith(source + "/")
                                for source in (entry["from"] if isinstance(entry.get("from"), list) else ())
                                if isinstance(source, str) for name in own)})
        if paths:
            found[leaf] = paths
    return found


class _Knocked(list):
    """The files a knockout of one leaf rewrites, by their names. ``only``: {file: the functions of it
    that are the leaf's (contract_functions)} for the files among them that the leaf shares, in
    which nothing else is replaced; a file that is not in it is the leaf's alone and knocked
    out whole. None for a leaf that shares none: the list is then all there is to it.
    ``placed``: {file: where the structure index places its functions} for the ES modules among
    them that the index of a bound plan holds (PLACES); None, and a file that is not in it: the reader's.
    ``beside``: the project's other ES modules, for a leaf that has any among the files: each is
    marked as a module of the project, so that what its top level runs of the leaf runs as written
    (es_knockout.mark). None for a leaf of Python files alone: no other file is touched.
    ``exports``: {file: the exports of it that are the leaf's (contract_exports)} for the ES modules
    among them that the leaf shares, in which nothing else is replaced; None for a leaf that shares none.
    ``compiled``: {"language", "shell", "files"} for a leaf of a compiled language (compiled_sources): the
    files among them that its language's toolkit knocks out, in a tree that is built with ``shell``. They
    are rewritten by nobody: the toolkit builds them changed where the tree's marks name them
    (nanolize.compiled.mark), and only the checks the toolkit builds are run against that (_Kept). With
    ``error`` and no file where the toolkit could not say the leaf's units (NO_UNITS), with ``missing``
    (the leaf's source files) and no file where it named none of them (MISSING_UNITS). None for every
    other leaf, and wherever nobody asked for these files (knockout_sources)."""
    only = None
    placed = None
    beside = None
    exports = None
    compiled = None


def named_tests(plan):
    """The test files of JavaScript and TypeScript that the retained checks of ``plan`` name, sorted: by a
    test node, a word of a command or an input, or a directory above the file (scope_check._runner_files:
    one rule for what a check names). A check that names none adds none."""
    from . import scope_check
    return sorted(name for name in scope_check._runner_files(plan, (), None)[1] if es_knockout.is_source(name))


def compiled_sources(plan, root):
    """leaf -> {"language", "shell", "files"} for the selected leaves a knockout of compiled code reaches:
    the leaves whose test files the compiled toolkit builds in the tree ``root`` (compiled_leaves: by the
    leaf's own language, with the build shell of that language), each with the files of that language
    that it alone owns and that the language's toolkit can knock out (its units(): a source file the
    shell compiles; no header, no file without a function a build can reach), sorted. A leaf that owns
    no file of its language but headers is not here: it has nothing a knockout could build changed,
    and its checks count as they do without this (NO_UNIT). {} for a plan without compiled leaves,
    for which nothing of the toolkit is asked.

    A leaf that does own source files of its language (files a build compiles by themselves:
    languages' ``unit``) of which the toolkit names none is here with no file and with ``missing``,
    those source files: code that is there and that no knockout reaches is not "nothing to knock
    out", and the checks the toolkit builds for that leaf say so (MISSING_UNITS).

    A leaf whose units its toolkit cannot say of this tree (it raises) is here with no file and with
    ``error``, the toolkit's word for it: the capture goes on, every check of the project's own keeps
    the pair it had, and the checks the toolkit builds for that leaf are not said to count without a
    knockout (NO_UNITS)."""
    served = compiled_leaves(plan, root)
    if not served:
        return {}
    from . import compiled
    owned, found = own_sources(plan), {}
    for leaf, (language, shell) in served.items():
        entry = languages.get(language)
        files = [name for name in owned[leaf] if entry.owns(name)]
        try:
            knock = compiled.toolkit(language).units(root, shell, files)["knock"] if files else []
        except (ValueError, OSError, RuntimeError) as error:
            found[leaf] = {"language": language, "shell": shell, "files": [],
                           "error": _line(type(error).__name__ + ": " + str(error))}
            continue
        if knock:
            found[leaf] = {"language": language, "shell": shell, "files": sorted(knock)}
        elif any(entry.unit(name) for name in files):
            found[leaf] = {"language": language, "shell": shell, "files": [],
                           "missing": sorted(name for name in files if entry.unit(name))}
    return found


def _without_compiled(knocked):
    """The files a knockout of a leaf rewrites (_Knocked) without those its language's toolkit builds
    changed (``compiled``): the list every check but the toolkit's own is knocked out with, which is
    what knockout_sources gives where nobody asks for compiled files."""
    if not knocked.compiled:
        return knocked
    built = set(knocked.compiled["files"])
    plain = _Knocked(name for name in knocked if name not in built)
    plain.only, plain.placed, plain.beside, plain.exports = knocked.only, knocked.placed, knocked.beside, knocked.exports
    return plain


def compiled_language(argv):
    """The language whose toolkit builds the check with the command ``argv``, or None for every other
    check: the project's own, whatever they run. A check is the toolkit's where its command is one the
    toolkit takes (nanolize.compiled.parse_command, which is also what builds and runs it): the one
    reader of such a command. So what is judged as a check of a language is exactly what is built as
    one, and a command the toolkit refuses is no check of it here either (it does not pass on the
    original, and is knocked out by nobody)."""
    from . import compiled
    if not isinstance(argv, (list, tuple)) or not argv or argv[0] != compiled.MARKER:
        return None
    try:
        return compiled.parse_command(list(argv))["language"]
    except ValueError:
        return None


def knockout_sources(plan, root, node=False, compiled=False):
    """leaf -> the files a knockout of it rewrites (_Knocked), for every selected leaf: the Python
    files it alone owns (exclusive_sources) and, for a graph-contract manifest, the files it shares
    in which the contract assigns functions to it (contract_functions), with those functions.
    For a manifest without a graph contract, and a leaf that shares no such file, the files are
    the leaf's own and nothing else, as before. A leaf with no file here cannot be knocked out.
    A slowdown slows the same files and functions, for a leaf that owns a file alone
    (performance.trial); one that owns none is not slowed.

    In a selection with Python source, a leaf that is another language's by its own source
    (foreign_leaves) is not knocked out in Python at all: the Python it owns is a script beside its
    code, and the list of such a leaf holds no Python file (python_leaves).

    ``node``: with the JavaScript and TypeScript files the leaf alone owns, where the knockouts of
    the plan rewrite the leaf's ES modules (es_leaves: the table of ecosystems lets them, and the
    selection holds no Python source or the leaf is Node's by its own source): what the knockouts
    of a validity step rewrite (es_knockout), for every check. A leaf with files of both is knocked out in
    both. A file of them that the leaf shares is in the list where a graph contract assigns the leaf
    exports of it (contract_exports), with those exports, and in no other case.
    Such a leaf's list also names the other JavaScript and TypeScript files of the project's own
    source (the plan's inventory) and the test files of those languages that the retained checks name
    (named_tests), which its knockout marks and does not knock out (``beside``).
    What slows a leaf and what designs its tests ask without it, and get the Python files alone.

    ``compiled``: with the files of a compiled leaf that its language's toolkit knocks out
    (compiled_sources), named in the list's ``compiled``: what a validity step knocks out against the
    checks that toolkit builds, and against no other (_knockouts_here). A leaf with such a file can be
    knocked out, whatever else it owns. Without it, and for every leaf that is no compiled one, the
    lists are what they were."""
    partial = contract_functions(plan, root)
    served = compiled_sources(plan, root) if compiled else {}
    taken = python_leaves(plan)  # a leaf of another language in a selection with Python is not knocked out in Python
    knocked = es_leaves(plan) if node else frozenset()
    modules = {leaf: files for leaf, files in exclusive_sources(plan, ecosystems.NODE).items() if leaf in knocked} \
        if knocked else {}
    exports = contract_exports(plan) if node else {}
    for leaf, files in exports.items():  # with the files the leaf shares in which exports are its own
        modules[leaf] = sorted({*modules.get(leaf, ()), *files})
    others = sorted(name for name in plan.get("inventory") or () if es_knockout.is_source(name)) if any(modules.values()) else []
    named = named_tests(plan) if any(modules.values()) else []
    placed = plan.get(PLACES) or {}  # what the structure index says of these files, where the matrix was given it
    sources = {}
    for leaf, files in exclusive_sources(plan).items():
        files, functions = (files, partial.get(leaf, {})) if leaf in taken else ([], {})
        sources[leaf] = _Knocked(sorted({*files, *functions, *modules.get(leaf, ()),
                                         *(served[leaf]["files"] if leaf in served else ())}))
        sources[leaf].compiled = served.get(leaf)
        sources[leaf].only = functions or None
        sources[leaf].placed = {name: placed[name] for name in modules.get(leaf, ()) if name in placed} or None
        sources[leaf].exports = exports.get(leaf) or None
        if modules.get(leaf):
            # With the test files the retained checks name: what a test file's top level runs of the leaf
            # while the file is collected runs as written, as for a module of the project, and what its cases
            # run throws. Before, a file that builds a table of its cases with a function of the leaf did not
            # load, every case of it was gone, and that is no evidence. (Under Jest the bodies of describe
            # blocks run while the file loads and are covered; vitest runs them after the file has loaded, so a
            # table built inside one still ends the file there. A helper the test file imports is covered
            # where a check names it too, and a check that names no test file marks none.)
            sources[leaf].beside = [name for name in others if name not in modules[leaf]] + named
    return sources


def structure_places(plan, state_roots):
    """{file: where the structure index places its functions and methods, [(line, column, name)]} for
    the JavaScript and TypeScript files that the selected leaves of ``plan`` alone own, from the index
    the plan is bound to (its ``understanding`` block: job_structure.bound), looked for in the stores
    of ``state_roots``. {} for a plan without a binding or without such a file, and where no store holds
    an index of the bound source that can be read.

    The index is the one a bind would take: the entry whose receipt names the block's source file
    by file, built by the pinned version (codegraph_tool.stored_index). A file is in the answer when
    the index holds it without an error and the tree's file is the one that was bound (the plan's
    inventory and the block name the same content): the index is then the source of what a function
    of the file is, also where it names none. Every other file is read by the reader alone."""
    import sqlite3
    from . import codegraph_tool, job_structure
    block = job_structure.bound(plan)
    knocked = es_leaves(plan) if block is not None else frozenset()
    files = sorted({*(name for leaf, names in exclusive_sources(plan, ecosystems.NODE).items() if leaf in knocked for name in names),
                    *(name for names in contract_exports(plan).values() for name in names)}) if knocked else []
    source = block.get("source") if block is not None else None
    if not files or not isinstance(source, dict) or not isinstance(source.get("files"), dict):
        return {}
    inventory = plan.get("inventory") or {}
    same = [name for name in files if isinstance(inventory.get(name), dict)
            and inventory[name].get("sha256") == source["files"].get(name)]
    for state_root in state_roots or ():
        try:
            entry = codegraph_tool.stored_index(state_root, source)
            if entry is not None:
                return es_knockout.index_places(entry["db_path"], same)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            continue  # a store or an index that cannot be read is none
    return {}


def upstream_base(root):
    """The commit a checkout started from upstream, to verify ``original`` tests against: HEAD's
    merge-base with its branch's upstream, else with origin/HEAD; None when neither exists."""
    for ref in ("@{upstream}", "origin/HEAD"):
        upstream = run_git(Path(root), "rev-parse", "--verify", "--quiet", ref + "^{commit}")
        base = run_git(Path(root), "merge-base", "HEAD", upstream.stdout.decode().strip()) \
            if upstream.returncode == 0 else upstream
        if base.returncode == 0:
            return base.stdout.decode().strip()
    return None


def exempted(policy):
    """Leaves the owner exempted from needing a valid test; none without a policy."""
    return [item["capability"] for item in (policy or {}).get("coverage_exemptions", [])]


def assess(root, plan, checks, observed, snapshot, policy, *, _deadline=None, prepared=None):
    """Validity evidence for the retained checks of a baseline captured with ``policy``.

    ``observed`` is the baseline observation (results, frozen inputs); repeated runs
    already recorded each light passing check's stability. ``prepared``: what the baseline
    recorded of the entries a preparation left beside the source (baseline_guard._prepared), which
    every export of the knockouts is lent (_lend_built); None for a baseline without that record.
    """
    from .leaf_assignment import static_evidence, suggestions
    started = time.monotonic()
    deadline = min(started + policy["budget_seconds"], _deadline if _deadline is not None else math.inf)
    results = {item["name"]: item for item in observed["results"]}
    executable = {check["name"]: check for check in checks}
    retained = plan["checks"]["retained"]
    info, issues = static_evidence(root, plan, executable, policy, selected_leaves(plan))
    for check in retained:
        result = results.get(check["name"], {})
        repeated = result.get("stability") or {}
        stable = repeated.get("exit_stable") and (
            executable[check["name"]]["compare"] != "output" or repeated.get("output_stable"))
        item = info[check["name"]]
        item.update({
            "baseline_passed": result.get("status") == "passed" and result.get("exit_code") == 0,
            "light": core.weight_seconds(result) <= policy["light_seconds"],
            "stability": "not_assessed" if repeated.get("runs", 1) < 2 else "stable" if stable else "unstable",
            "case_evidence": result.get("case_evidence", "unavailable")})
        if result.get("status") == "not_run" and result.get("reason") == NO_GPU:
            item["not_run"] = NO_GPU  # it declares GPUs and its batch got none: why it is no valid test (test_problems)
        if "cases" in result:
            item["cases"] = result["cases"]
            if not result["cases"]["executed"]:
                issues.append({"code": "check_executes_no_cases", "check": check["name"],
                               "capabilities": list(check["capabilities"]),
                               "detail": "The original case report executed no test case."})
        elif item["baseline_passed"] and any(core.JUNIT_PATH in arg for arg in executable[check["name"]]["argv"]):
            item["case_evidence"] = "missing"
            issues.append({"code": "check_case_report_missing", "check": check["name"],
                           "capabilities": list(check["capabilities"]),
                           "detail": _unread(result.get("case_evidence_reason"))})
    matrix = _knockouts(Path(root), plan, executable, results, observed["verification_inputs"], snapshot,
                        policy, deadline, prepared)
    for check in retained:
        lost = next((pair for pair in matrix[check["name"]].values() if pair.get("outcome") == "not_assessed"
                     and pair.get("reason") in (NOT_REPRODUCED, UNAVAILABLE)), None)
        if lost is not None:
            # Said once for the check: no leaf it maps to has it as a valid test. ``evidence`` is the
            # one place that keeps what the control printed (or why no export could be made): a
            # line of captured output, the baseline's own and never a portable bundle's.
            issues.append({"code": "check_not_reproduced_in_export", "check": check["name"],
                           "capabilities": list(check["capabilities"]),
                           "detail": ("The check passed on the original but not in a pristine export of its commit"
                                      if lost["reason"] == NOT_REPRODUCED else
                                      "No pristine export of the commit could be made for the check")
                                     + ", so no knockout of it was tried and it is a valid test of no leaf.",
                           **({"evidence": lost["detail"]} if lost.get("detail") else {})})
        for leaf in check["capabilities"]:
            pair = matrix[check["name"]].get(leaf, {})
            if pair.get("kill_kind") == "framework":
                # Said with the line the runner ended on, kept here only (like a control's): the
                # owner sees that this is the runner's failure, not a weak test and not a broken import.
                issues.append({"code": RUNNER_ERROR, "check": check["name"], "capabilities": [leaf],
                               "detail": "With this leaf's functions knocked out the test runner ended with an "
                                         "internal error of its own before a case of the check had failed, so "
                                         "the knockout measured nothing for the check.",
                               **({"evidence": pair["detail"]} if pair.get("detail") else {})})
        for leaf, pair in matrix[check["name"]].items():
            pair.pop("detail", None)
            if leaf not in check["capabilities"]:  # said for the leaves a check is a test of: the record stays small
                pair.pop("replaced", None)
                pair.pop("replaced_more", None)
                pair.pop("unreplaced", None)
                pair.pop("unreplaced_more", None)
                pair.pop(PARTLY, None)
                pair.pop(extension_knockout.UNPROBED, None)
        for leaf in check["capabilities"]:
            pair = matrix[check["name"]].get(leaf, {})
            if pair.get("outcome") == "survived":
                issues.append({"code": "check_not_discriminative", "check": check["name"], "capabilities": [leaf],
                               # A leaf with no function to replace survives only the run without what was built.
                               "detail": ("The check passed in an export that was not lent what the preparation built "
                                          "from this leaf's own files, where another check of the leaf failed: it "
                                          "does not need the built code." if pair.get("withheld") else
                                          EXTENSION_SURVIVAL if pair.get(extension_knockout.PAIR) else
                                          "The check still passed when this leaf's functions were knocked out."
                                          + (SHARED_SURVIVAL if pair.get("replaced") else ""))})
            elif pair.get("kill_kind") == WITHHELD:
                # Said for every such pair: which kind of knockout made the check a valid test of the leaf.
                issues.append({"code": "check_validated_by_withheld_product", "check": check["name"],
                               "capabilities": [leaf],
                               "detail": "No knockout of this leaf's Python functions made the check fail by "
                                         "behavior. It failed in an export that was not lent what the "
                                         "preparation built from the leaf's own files, so it counts for the leaf "
                                         "as a check that needs the built product: which function of it the "
                                         "check watches is not shown."})
            elif pair.get("outcome") == "not_assessable" and not test_problems(info[check["name"]], pair):
                issues.append({"code": "leaf_knockout_not_assessable", "check": check["name"], "capabilities": [leaf],
                               "detail": EXTENSION_PARTLY if pair.get(PARTLY) and pair.get(extension_knockout.PAIR)
                               else EXTENSION_NOT_KNOCKED if pair.get(extension_knockout.UNPROBED)
                               else _NOT_ASSESSABLE.get(pair.get("reason"),
                                                        "No knockout of this leaf's own source is possible; "
                                                        "the check counts for it without dynamic evidence.")})
    assignment, dependencies = suggestions(plan, info, matrix)
    from . import graph_contract
    # Where the contract of a graph-contract manifest assigns a function of a shared Python file to a selected
    # leaf, the leaf's knockout also replaces it (contract_functions), and the record says what that shows.
    # Every other record says what it always said: every knockout of it is what it was.
    by_contract = bool(contract_functions(plan, root))
    knocked = es_leaves(plan)
    es_modules_knocked = bool(knocked) and bool(any(files for leaf, files in exclusive_sources(plan, ecosystems.NODE).items()
                                                    if leaf in knocked) or contract_exports(plan))
    by_leaf = es_modules_knocked and python_plan(plan)  # beside Python leaves: the record says both
    unbuilt = any(pair.get("withheld") or pair.get("withheld_inconclusive") for row in matrix.values() for pair in row.values())
    # The compiled languages of which a leaf was knocked out against a check its toolkit builds.
    served = compiled_sources(plan, root)
    for leaf in sorted(leaf for leaf in served if "error" in served[leaf]):
        # Said once for the leaf, with the toolkit's word, kept here only (like a control's last line).
        issues.append({"code": "leaf_knockout_units_unavailable", "capabilities": [leaf],
                       "detail": "The toolkit of " + served[leaf]["language"] + " could not say which files of this leaf "
                                 "a knockout builds changed, so the checks it builds were not knocked out against the "
                                 "leaf and are valid tests of it for nothing.", "evidence": served[leaf]["error"]})
    for leaf in sorted(leaf for leaf in served if "missing" in served[leaf]):
        # Said once for the leaf, with its source files (as many as a line holds), kept here only.
        issues.append({"code": "leaf_knockout_units_missing", "capabilities": [leaf],
                       "detail": "This leaf owns source files of " + served[leaf]["language"] + " and the job's build "
                                 "shell compiles none of them into what a designed file is built with (its toolkit "
                                 "names no file of them that a knockout builds changed), so the checks the verifier "
                                 "builds were not knocked out against the leaf and are valid tests of it for nothing.",
                       "evidence": _line(", ".join(served[leaf]["missing"]))})
    through_toolkit = sorted({served[leaf]["language"] for check in retained for leaf in matrix[check["name"]]
                              if leaf in served and served[leaf]["files"]
                              and compiled_language(executable[check["name"]].get("argv")) == served[leaf]["language"]})
    # What the knockouts of this plan were, in the record's first sentence: of compiled code alone where the
    # selection holds no Python source, no ES module was knocked out and a compiled leaf was (K1 of the whole
    # job on a C project: the first sentence spoke of Python files there). Every other record starts as it did.
    compiled_first = bool(through_toolkit) and not es_modules_knocked and not python_plan(plan)
    units = [COMPILED_UNITS[language] for language in through_toolkit]
    return {"policy": policy, "checks": info, "matrix": matrix, "assignment": assignment,
            "issues": issues + dependencies,
            # What was knocked out in this plan: Python's sentence for a plan with Python source and for one
            # in which no leaf owns an ES module, as it always read; else the sentence of the ES modules.
            "limitations": [" ".join([COMPILED_FIRST, *units, COMPILED_REST]) if compiled_first else
                            (ES_BY_CONTRACT if contract_exports(plan) else ES_MODULES) if es_modules_knocked and not by_leaf else
                            BY_CONTRACT if by_contract else
                            "Knockouts replace function bodies of Python files owned by one selected leaf; "
                            "shared files and other languages are not assessed.",
                            "Valid checks are bounded evidence, never proof of semantic equivalence.",
                            # Only where a leaf had such a knockout: every other record says what it said.
                            *(["For a leaf with no Python function to replace that alone owns files a preparation "
                               "recipe says it builds from, its checks were also run without what the preparation "
                               "built (" + WITHHELD + "): a check that fails there, and not because the project "
                               "itself could not be imported, needs the built product, which "
                               "does not show which function of it the check watches. Which recipe built which "
                               "entry is not recorded, so every file, link and binary the original's preparation "
                               "left was withheld (a pair's withheld names them)."] if unbuilt else []),
                            # Only where a leaf was knocked out through its built extension module.
                            *([EXTENSION_KNOCKED] if any(pair.get(extension_knockout.PAIR) for row in matrix.values()
                                                         for pair in row.values()) else []),
                            # Only where a leaf of ES modules was knocked out beside Python leaves.
                            *([ES_BY_LEAF_BY_CONTRACT if contract_exports(plan) else ES_BY_LEAF] if by_leaf else []),
                            # And only where a compiled leaf was knocked out through its toolkit, beside the others.
                            *([" ".join([COMPILED, *units])] if through_toolkit and not compiled_first else [])]}


def test_problems(item, pair):
    """Why a check (validity ``item``) is no valid evidence for a leaf (knockout ``pair``); [] when it is.

    A valid test passed on the original, repeated identically, does not claim an
    original role it cannot prove, delivered any case report it asked for and ran
    those cases without failures, uses no private target names, and failed by
    behavior when the leaf was knocked out (see discriminates). When it did not, the code
    says what the knockout showed: "knockout_not_assessed" when the budget ran out before
    it ran or was confirmed; BREAKS_IMPORT when knocking the leaf out broke importing for
    every check, so that nothing a test asserts was measured or could change it; NOT_RUN
    when no knockout of the check gave a verdict for other reasons (not_run: it was not
    tried, or its run ended without one; the pair's reason says why), so that nothing is
    known of the test's strength; "import_only_knockout_failure" when this check alone
    failed while importing, not by behavior; RUNNER_ERROR when the test runner itself broke
    before a case of the check had failed (_kill_kind's "framework"), which says nothing
    about the test; else "no_behavioral_knockout_failure" (it passed, or its kill was not
    confirmed when it ran again).

    A check that declares GPUs and whose batch got none on the original (check_executor.NO_GPU:
    the scheduler refused the request, or did not start it in time) has that code and no other:
    it never ran, so that it did not pass, did not repeat and was not knocked out says the same
    again, and "fails on the original" would say what nobody observed. A leaf whose only tests
    are such checks has no valid test, for this reason. One that ran, and whose knockout got no
    GPU (the matrix was sent again without it: the pair's reason), has the same code in the
    place of the knockout's: nothing says that it is weak, and what kept it from a verdict is
    no export and no weight of the file.
    """
    if item.get("not_run") == NO_GPU:
        return [NO_GPU]
    cases = item.get("cases") or {}
    return [code for code, failed in (
        ("not_passing_on_original", not item.get("baseline_passed")),
        # Not repeated is not "differs": for a leaf with nothing to knock out a heavy check, which nothing
        # repeats, counts as it passed (NOTHING_TO_KNOCK_OUT). One that was repeated and differed does not.
        ("not_repeated_identically", item.get("stability") != "stable"
         and not (item.get("stability") == "not_assessed" and pair.get(NOTHING_TO_KNOCK_OUT) is True)),
        ("role_not_proven", item.get("role_mismatch")),
        ("case_report_missing", item.get("case_evidence") == "missing"),
        ("no_passing_cases", "cases" in item and not (cases["executed"] and not cases["failed"] and not cases["errors"])),
        ("private_structure", "structure_coupled_test" in item.get("mapping_warnings", [])),
        ("knockout_not_assessed" if pair.get("reason") == EXHAUSTED else
         BREAKS_IMPORT if pair.get("reason") == BREAKS_IMPORT else
         NO_GPU if pair.get("reason") == NO_GPU else  # the check ran, and the matrix that was to knock it out got no GPU
         NOT_RUN if not_run(pair) else
         "import_only_knockout_failure" if pair.get("kill_kind") == "import" else
         RUNNER_ERROR if pair.get("kill_kind") == "framework" else "no_behavioral_knockout_failure",
         not discriminates(pair)),
    ) if failed]


def not_run(pair):
    """Whether no knockout gave a verdict on the check for the leaf (knockout ``pair``), for a reason
    other than the budget (EXHAUSTED, which a leaf awaits: knockout_not_assessed): the pair was not
    tried (not_assessed: a heavy check, one that did not pass on the original or in a pristine
    export of its commit, or whose run there timed out), its run with the leaf knocked out ended
    without one (error: it timed out, the export did not hold the frozen tree or a check changed it,
    no export could be made), the run that was to confirm its kill ended so, or no knockout of it
    was planned. Its ``reason`` says which. A knockout that ran gave one: the check passed
    (survived), failed (killed), or ran again alone and did not fail the same way
    (unconfirmed_kill, kill_not_reproduced); and a leaf no knockout can assess is no pair to run."""
    outcome = pair.get("outcome")
    return pair.get("reason") != EXHAUSTED and outcome not in {"survived", "killed", "not_assessable"} and not (
        outcome == "unconfirmed_kill" and pair.get("reason") == "kill_not_reproduced")


def leaf_tests(plan, validity):
    """Selected leaf -> {retained check mapped to it: its test_problems for that leaf}.

    A check the test design kept as pinned (``pinned`` in the manifest: it passed on the original
    and its review, but no knockout showed that it depends on its leaf) is never a valid test: its
    problems start with PINNED, whatever a later knockout of it shows (that it passed, or that none
    gave a verdict), followed by what else is wrong with it. So a leaf that has only such checks
    stays without a valid test, with a reason that is neither "no_check" nor the one of a check
    that was never reviewed.
    """
    def problems(check, leaf):
        found = test_problems(validity["checks"].get(check["name"], {}),
                              validity["matrix"].get(check["name"], {}).get(leaf, {}))
        return [PINNED, *(code for code in found if code not in ("no_behavioral_knockout_failure", NOT_RUN))] \
            if check.get("pinned") else found

    return {leaf: {check["name"]: problems(check, leaf)
                   for check in plan["checks"]["retained"] if leaf in check["capabilities"]}
            for leaf in selected_leaves(plan)}


def knockout_evidence(validity):
    """check -> leaf -> "behavior" (knocking the leaf out broke the check's behavior) or "refuted"
    (the check survived it, or only importing broke); pairs no knockout assessed are left out, and
    so is a pair that only a withheld built product killed (WITHHELD): no function of the leaf was
    shown to be watched, and the check was not refuted either."""
    return {check: {leaf: "behavior" if pair.get("kill_kind") == "behavior" else "refuted"
                    for leaf, pair in pairs.items()
                    if pair.get("kill_kind") in {"behavior", "import"} or pair.get("outcome") == "survived"
                    or pair.get("reason") == BREAKS_IMPORT}
            for check, pairs in validity["matrix"].items()}


def discriminates(pair):
    """A behavioral kill, or a leaf no knockout can assess (no exclusive Python source, no functions; of a
    compiled leaf: no file a build compiles by itself, or a check the verifier does not build: NOTHING_REPLACED).

    A knockout that only breaks importing measured no behavior, so it never counts: not for
    one check, and not for a leaf whose every check it breaks (BREAKS_IMPORT), which stays
    without a valid test. A check that failed once what a preparation built from its leaf's
    own files was withheld from the export (WITHHELD) counts too: it passes with the built
    product and fails without it, whatever way it fails. That is weaker evidence than a
    behavioral kill, and the pair says which of the two it is (its ``kill_kind``).
    """
    return pair.get("kill_kind") in ("behavior", WITHHELD) or (
        pair.get("outcome") == "not_assessable" and pair.get("reason") in NOTHING_REPLACED)


def _knockouts(root, plan, checks, results, inputs, snapshot, policy, deadline, prepared=None):
    """check -> leaf -> outcome for the pairs in scope (declared leaves, or every leaf).
    ``prepared``: what every export is lent of a preparation's entries (assess), on a node too.

    The matrix runs where the job's checks run (check_executor): on a compute node as one batch,
    exports included, so a check is knocked out in the kind of place its baseline was observed
    in, and the whole matrix queues once. A node without git cannot export the frozen commit;
    the matrix then runs here, as it does for a job whose checks run here."""
    from . import check_executor
    budget = max(0.0, deadline - time.monotonic())
    remote = check_executor.remote() if budget > 0 else None  # nothing left to assess: nothing is sent
    report = PROGRESS.get()
    # Where a step named the stores of its state and the plan is bound to a structure index: what the index
    # says of the leaves' ES modules goes with the plan, to this machine's matrix and to a node's alike.
    places = structure_places(plan, STRUCTURE.get()) if budget > 0 and PLACES not in plan else {}
    if places:
        plan = plan.copy()  # (a copy of the plan, read by nobody here: its readers read through it)
        plan[PLACES] = places
    try:
        return _knockouts_told(root, plan, checks, results, inputs, snapshot, policy, deadline, budget, remote, report,
                               prepared)
    finally:
        if report is not None:
            report(ended=True)  # whatever its caller does next is not told with the counts of this matrix


def _knockouts_told(root, plan, checks, results, inputs, snapshot, policy, deadline, budget, remote, report,
                    prepared=None):
    """_knockouts' work; ``budget``: the seconds left until ``deadline`` when it began, ``remote``: the
    compute node's executor or None, ``report``: who is told how far the matrix is (PROGRESS), or None."""
    from . import check_executor
    observed = [results]  # what the matrix is run with: the baseline's results, until its batch on a node got no GPUs
    if remote is not None and report is not None:
        # The matrix is one batch on a node: how far it is there is not known here, only when its time ends.
        report(place="compute_node", leaves=len(selected_leaves(plan)), budget_ends=_ends(deadline))
    if remote is not None:
        # The node gets what the batch's time allows, short of its end: a matrix the budget cuts
        # short reports what it did not assess; one the scheduler ends reports nothing. The batch
        # asks for its time by what the checks took when the baseline observed them (measured), which
        # is less than the budget allows. When that time, and not the budget, cut the matrix short,
        # the estimate fell short: the matrix runs once more, for what is left of the budget.

        def sent(seconds, measured=None, again=True):
            allowed = max(0.0, min(seconds, remote.batch_seconds(seconds, measured) - 120))

            def matrix():
                return remote.call("knockouts", seconds, measured=measured, again=again, root=str(root), plan=plan,
                                   checks=checks, results=observed[0], inputs=inputs, snapshot=snapshot,
                                   policy=policy, budget=allowed,
                                   # Named only where there is something to lend: a request without it is
                                   # the request a matrix always sent.
                                   **({"prepared": prepared} if prepared else {}))
            # The matrix is one batch, which asks for the GPUs the checks it knocks out declare. Where the
            # scheduler gave it none (no node has so many, or it did not start within its time in the queue),
            # the other checks are still knocked out: the matrix goes out again with the checks that declared
            # the most as not run, so it asks for fewer, and their pairs say why they were not assessed
            # (check_executor.NO_GPU). So a check that asks for twelve costs one that asks for one nothing.
            # WITHOUT_GPU_TRIES times at most; the last of them leaves out every check that declares GPUs.
            # Anything else that kept the batch from running is raised.
            without = getattr(remote, "without_gpus", None)
            for attempt in range(1, WITHOUT_GPU_TRIES + 1):
                try:
                    return allowed, matrix()
                except check_executor.CheckExecutorUnavailable as error:
                    kept = without(error, checks, observed[0], policy, attempt == WITHOUT_GPU_TRIES) if without else None
                    if kept is None:
                        raise
                    observed[0] = kept
            return allowed, matrix()
        pool = getattr(remote, "matrix_pool", None)
        measured = matrix_seconds(plan, results, policy, pool=pool(policy) if pool else None)
        most, ended = max(0.0, min(budget, remote.batch_seconds(budget) - 120)), None
        try:
            # The executor does not send it again by itself: the node would be given the same short time.
            allowed, value = sent(budget, measured, again=False)
            short = value is not None and allowed < most and _cut_short(value)
        except check_executor._RanOut as error:
            allowed, value, short, ended = 0.0, None, True, error  # ended before it answered: nothing of it is kept
        left = max(0.0, deadline - time.monotonic())
        if short and left > allowed:
            # Once more, for what is left of the budget, and only when that is more than the first run had: a
            # matrix runs in one order, so a run that begins again with less time reaches nothing new. The
            # second run adds to what the first settled (_settled), and where it cannot run the first's answer
            # stands: a matrix that answered is never lost for a second one, and neither is the capture.
            try:
                second = sent(left)[1]
            except check_executor.CheckExecutorUnavailable:
                if ended is not None:
                    raise
                second = None
            value = second if ended is not None else _settled(value, second)
        elif ended is not None:
            raise ended
        if value is not None:
            return value
        if check_executor.bound():
            # The node cannot export the frozen commit (no git there). Any other job runs the matrix here; the
            # main job of a pair runs none of its checks beside its draft job's authors.
            raise check_executor.CheckExecutorUnavailable(
                "the compute node cannot export the frozen commit for the leaf knockouts (it has no git), and the "
                "main job of a pair runs none of them on this machine")
    # Where the node cannot run the matrix and it runs here: with what the node was last sent, so the checks
    # whose batch got no GPUs there are not knocked out on this machine instead. And with no more leaves at once
    # than a matrix of the job had to be halved to for its memory on a node (check_executor.pool_here).
    return _knockouts_here(root, plan, checks, observed[0], inputs, snapshot, check_executor.pool_here(policy), deadline,
                           prepared)


def _cut_short(matrix):
    """Whether a pair of ``matrix`` (check -> leaf -> outcome) was left out because its time ran out."""
    return any(pair.get("reason") == EXHAUSTED for row in matrix.values() for pair in row.values())


def _settled(first, second):
    """Two runs of one matrix as one answer (None for ``second``: it gave no answer). Each pair is
    as the first run settled it, with three exceptions that take the second run's: a pair the
    first run's time ran out before, a pair the second run killed by behavior where the first
    did not, and a pair of which the second run says what it showed without what a preparation
    built (``withheld``: _knockouts_here) where the first does not and did not kill it by
    behavior. The first run's time may have ended between a leaf's knockouts (the guarded one,
    then the plain one that measures a check whose own top level runs the leaf, then the one
    without the built product): the pair then keeps the outcome of a knockout it never finished,
    a "survived" with no reason or a "not_assessable"."""
    if second is None:
        return first

    def pair_of(check, leaf, pair):
        other = (second.get(check) or {}).get(leaf)
        if other is not None and (pair.get("reason") == EXHAUSTED or pair.get("kill_kind") != "behavior" and (
                other.get("kill_kind") == "behavior" or other.get("withheld") and not pair.get("withheld"))):
            return other
        return pair
    return {check: {leaf: pair_of(check, leaf, pair) for leaf, pair in row.items()} for check, row in first.items()}


def matrix_seconds(plan, results, policy, pool=None):
    """What the knockout matrix of ``plan`` is expected to take, in seconds, by how long each
    retained check took when the baseline observed it (``results``: name -> its result).

    Only the checks the matrix runs count: those with a pair in scope that passed in the baseline
    within the policy's ``light_seconds`` (the matrix skips a check that did not pass, a heavy one
    and one without a measurement: _knockouts_here). The control export runs each once. Each pair
    runs once with its leaf knocked out, ``pool`` leaves at a time (the policy's ``max_workers``,
    never more than the selected leaves; ``pool``: fewer, where the caller knows the node gives
    fewer CPUs), and where that kills it once more alone, one leaf after the other: every pair is
    counted for that run, since which are killed is what the matrix finds out. A run counts with
    what it spent outside its command as well (``staging_seconds``): the expectation is for the
    batch's time on a node."""
    pairs = knockout_pairs(plan, policy["knockout_scope"])
    took = {}
    for name, leaves in pairs.items():
        result = results.get(name) or {}
        seconds = result.get("duration_seconds")
        # Whether the matrix runs it is the check's weight (core.weight_seconds); what a run of it is expected
        # to take is its first run's time, which a run on a node that has not read the files takes again.
        if (leaves and result.get("status") == "passed" and result.get("exit_code") == 0
                and type(seconds) in (int, float) and seconds >= 0 and core.weight_seconds(result) <= policy["light_seconds"]):
            # Whether the matrix runs the check is judged by its command's time. What a run of it takes on a
            # node holds what it spends outside the command too (staging_seconds), where the result says it.
            staging = result.get("staging_seconds")
            took[name] = seconds + (staging if type(staging) in (int, float) and 0 <= staging < math.inf else 0)
    pool = max(1, min(pool or policy["max_workers"], policy["max_workers"], len(selected_leaves(plan)) or 1))
    knocked = sum(took[name] * len(pairs[name]) for name in took)
    return sum(took.values()) + knocked / pool + knocked


def knockouts(root, plan, checks, results, inputs, snapshot, policy, budget, prepared=None):
    """_knockouts on a compute node (a batch's function): ``budget`` seconds from now. None where
    the frozen commit cannot be exported (no git on this node): the job then runs the matrix itself.
    ``prepared``: what the exports are lent of a preparation's entries (_knockouts), where the job names any.

    The leaves are knocked out as many at a time as the allocation has CPUs, and never more than
    the policy's max_workers: the pool follows the allocation (a batch asks for the pool's CPUs,
    check_executor.SlurmExecutor._cpus, but an allocation that stays may have fewer, and an
    owner's ``cpus`` decides alone)."""
    if shutil.which("git") is None:
        return None
    from . import check_executor
    pool = max(1, min(policy["max_workers"], check_executor.cpu_quota()))
    return _knockouts_here(Path(root), plan, checks, results, inputs, snapshot, {**policy, "max_workers": pool},
                           time.monotonic() + budget, prepared)


def nothing_to_knock_out(plan, sources, built=()):
    """The selected leaves of ``plan`` that no knockout can say anything of: a capability that
    holds source, and none of an ecosystem whose functions a knockout can replace (ecosystems:
    knockable; Python's), that has no function to replace (``sources``: knockout_sources) and
    nothing a preparation built from its files to withhold (``built``: withheld). A frozenset of
    their ids.

    A knockout rewrites the functions of the ecosystems it can read, and an export without a built
    product stands in for one where code is compiled. For such a leaf neither exists, so nothing an export shows is about
    the leaf: its checks count for it as they passed on the original, without dynamic evidence
    (the pair is not_assessable and says NOTHING_TO_KNOCK_OUT). They are not asked to reproduce
    in a pristine export of the commit first, which a project that keeps what its checks need
    outside the commit (an install's directory) never does, and they are not left out for
    running longer than a knockout may: before, either left the leaf without a valid test for a
    knockout that could not have run.

    The rule holds for every leaf of a plan whose selection holds no Python file at all
    (python_plan: the files of the capabilities it keeps): a job on a project of another language.
    Python files that no selected capability owns do not count: a TypeScript project with helper
    scripts in Python is judged as a TypeScript project for a selection of its TypeScript (found on
    a real repository of a million lines of TypeScript and a hundred Python files, which the rule
    by the inventory left without any of what a project of another language gets).

    In a selection with Python source it holds for the leaves that are another language's by their
    own source (foreign_leaves), each asked of the files of its own language: a leaf of C++, Rust
    or Go there is the leaf it would be in a project without Python, whatever script it owns beside
    its code (a real project's one Python script had made its five C++ capabilities leaves of a
    Python project, whose checks then had to pass in a pristine export that a check of built code
    never passes in). A leaf of JavaScript or TypeScript is judged by knockouts, as everywhere.
    Every other leaf of such a selection is judged exactly as it always was and is never one of
    these: a Python leaf, and a leaf of no language of the table (a shell script or a stylesheet
    of a Python project is the code "no knockout reaches" there, for which the policy for
    unverified code was written)."""
    from . import ecosystems
    files = {node["id"]: node.get("files") or () for node in plan["capabilities"]}
    foreign = foreign_leaves(plan) if python_plan(plan) else None

    def reached(leaf):
        """Whether a knockout can rewrite source of the leaf: any of it in a selection without Python,
        and the source of its own language where it is told apart from the Python leaves beside it."""
        if foreign is None:
            return ecosystems.knockable(files.get(leaf, ()))
        return leaf not in foreign or ecosystems.knockable(
            [name for name in files.get(leaf, ()) if languages.of_path(name) == foreign[leaf]])

    return frozenset(leaf for leaf in selected_leaves(plan)
                     if not sources.get(leaf) and leaf not in built
                     and ecosystems.found_in(files.get(leaf, ())) and not reached(leaf))


def _knockouts_here(root, plan, checks, results, inputs, snapshot, policy, deadline, prepared=None):
    """_knockouts where this process runs the matrix (this machine, or a node's worker).

    Every leaf's declared pairs run before any undeclared one, so a short budget settles
    the declared mappings first. Leaves run ``max_workers`` at a time, so each behavioral
    kill then runs once more alone and that run is kept: one that does not reproduce, or
    cannot before ``deadline``, is an unconfirmed_kill, no evidence.

    With more than one worker the checks of the control run in several pristine exports at once,
    and one that does not reproduce there runs once more in an export of its own, alone, before it
    counts as not reproduced: running beside others never costs a check its knockouts. A
    behavioral kill of a check that the baseline marked ``parallel_safe`` (it observed the same
    beside others as it does alone) is run again beside the other leaves' kills first, and is
    confirmed when it is a behavioral kill there too with the same failed cases as the first time:
    two runs beside others that agree case by case, of a check that running beside others does
    not change. One that is not, and every kill of a check without that mark, runs alone as
    before. With one worker everything runs one after another.

    A leaf is knocked out guarded (_Knockout): its functions run as written while a module is
    being imported, so what importing the project runs of the leaf, from any module, does not
    break the import, and the checks reach their own calls. When that shows no behavioral kill
    among a leaf's declared checks, the ones that ran (they passed, or failed while importing)
    run once more with the leaf knocked out the plain way, and _stands says which of a check's
    two outcomes is kept: a check whose own top level runs the leaf, or a leaf whose functions
    something compiles from their source at import and that refuses the guard, is measured
    that way. It costs at most one more export for a leaf, and only for a leaf its declared
    checks would otherwise leave without a valid test. Undeclared pairs are knocked out the way
    the declared ones settled on, and the plain way once more only when every one of them
    failed while importing. A leaf that breaks importing both ways is BREAKS_IMPORT.

    A leaf of a compiled language (compiled_sources) is knocked out in another way, and only against
    the checks its language's toolkit builds (a check of designed files: compiled_language). No source
    is rewritten: the tree's marks say which files are built so that every function of them ends the
    case that enters it (nanolize.compiled.mark), and the check's own build reads them. Such a build
    reaches nothing else: a check the project runs itself (its own test runner) would pass with the
    leaf "knocked out", or not link. So every other check of that leaf keeps exactly the pair it has
    without this (the leaf's list without its compiled files: for most such leaves, a check that counts
    without dynamic evidence), and the toolkit's checks are not knocked out with anything else of it.
    The pairs of one language run in ONE export of the commit that is kept for them (_Kept): the
    control first, then leaf after leaf, each kill once more with the same marks, all one after another
    and after the other knockouts of the stage. A fresh export for each would build the whole project
    each time; in the kept one a build compiles what the marks changed. After every run the export is
    put back to what it was, so that nothing a run left is there for the next.
    """
    leaves, every = selected_leaves(plan), knockout_sources(plan, root, node=True, compiled=True)
    # What a compiled leaf's knockout builds changed, apart from what every other knockout rewrites: ``sources``
    # is each leaf's list without it, which is the list a plan without compiled leaves has.
    served = {leaf: files.compiled for leaf, files in every.items() if files.compiled}
    sources = {leaf: _without_compiled(files) for leaf, files in every.items()}
    built = withheld(plan, prepared)  # leaf -> what a preparation built from its own files, where the record says
    pairs = knockout_pairs(plan, policy["knockout_scope"])
    inert = nothing_to_knock_out(plan, sources, built)  # the leaves no knockout says anything of
    # The leaves whose own files are built into an extension module of a Python package, with those modules
    # (extension_knockout.candidates): such a leaf is knocked out through what the built module hands out, where
    # nothing of the leaf's own can be rewritten, under the checks whose command is a Python interpreter that
    # loads a startup file (``pythons``).
    extensions = extension_knockout.candidates(root, plan, checks, built, own_sources(plan), sources) \
        if policy.get(extension_knockout.POLICY, extension_knockout.DEFAULT) else {}
    pythons = {name for name in pairs if extension_knockout.loads_startup(checks[name])} if extensions else set()
    # check -> the language whose toolkit builds it; asked only where a leaf could be knocked out that way.
    spoken = {name: compiled_language(checks[name].get("argv")) for name in pairs} if served else {}

    def toolkit_pair(name, leaf):
        """Whether the check ``name`` is knocked out against ``leaf`` through the leaf's toolkit, in the
        kept export of its language: a check that toolkit builds, and a leaf it can knock out."""
        return leaf in served and spoken.get(name) == served[leaf]["language"]

    def unserved(leaf):
        """Why the toolkit's checks are not run against ``leaf`` though it is a leaf of the toolkit's with
        source: the toolkit could not say what of it a knockout builds changed (NO_UNITS), or named none
        of its source files (MISSING_UNITS). Each of those pairs says it. None for every other leaf."""
        entry = served.get(leaf) or {}
        return NO_UNITS if "error" in entry else MISSING_UNITS if "missing" in entry else None

    # The leaves of a compiled language the job has a build shell for: what a pair of theirs that no knockout
    # ran for says is said in the words of such a leaf (NO_UNIT, UNREACHED), for every other leaf in main's.
    shelled = compiled_leaves(plan, root)

    def no_source(leaf):
        if leaf in shelled:
            return UNREACHED if leaf in served else NO_UNIT
        return _no_source(plan, leaf)
    # How far the matrix is, for whoever asked to be told (PROGRESS): the leaves knocked out so far in the stage
    # that runs, the behavioral kills still to confirm alone, and when the budget ends. Told from the pool's
    # threads too, so under a lock.
    report, telling = PROGRESS.get(), threading.Lock()
    told = {"leaves": len(leaves), "leaves_done": 0, "kills_to_confirm": 0, "budget_ends": _ends(deadline)}

    def tell(*, stage=None, done=0, confirm=0):
        if report is None:
            return
        with telling:
            if stage is not None:
                told.update(pairs=stage, leaves_done=0, kills_to_confirm=0)
            told.update(leaves_done=told["leaves_done"] + done, kills_to_confirm=told["kills_to_confirm"] + confirm)
            report(**told)
    skipped = {}
    for name, targets in pairs.items():
        result = results.get(name, {})
        skipped[name] = ("no_git_commit" if plan["git_head"] is None else  # nothing frozen to export
                         "original_repository_reference" if _bound(root, checks[name]) else
                         # It declares GPUs and its batch got none, in the baseline or for this matrix: not that it fails.
                         NO_GPU if result.get("status") == "not_run" and result.get("reason") == NO_GPU else
                         "baseline_not_passed" if result.get("status") != "passed" or result.get("exit_code") != 0
                         else "heavy_check" if core.weight_seconds(result) > policy["light_seconds"]
                         else None) if targets else "outside_knockout_scope"
    eligible = [name for name in pairs if skipped[name] is None]
    # For a leaf with nothing to knock out (nothing_to_knock_out) a check counts as it passed on the original,
    # heavy or not: no knockout of it will run, so neither its weight nor a pristine export says anything.
    counted = [name for name in pairs if skipped[name] in (None, "heavy_check")]
    # The control is what a knockout is measured against: a check none of whose leaves can be knocked out has none.
    # (A pair of the compiled toolkit has its control in the kept export of its language, not here.)
    # (A check of a leaf with an extension module needs it too: its knockout there replaces nothing in a file.)
    exported = [name for name in eligible if any(
        (leaf not in inert or leaf in extensions and extensions[leaf]["items"] and name in pythons)
        and not toolkit_pair(name, leaf) for leaf in pairs[name])]
    source = frozenset(name for name in plan["inventory"] if name.endswith(".py"))  # the project's own modules
    declared = {check["name"]: set(check["capabilities"]) for check in plan["checks"]["retained"]}
    commit = plan["git_head"]
    columns, unguarded = {leaf: {} for leaf in leaves}, set()
    kept, kept_control, kept_columns = {}, {}, {leaf: {} for leaf in leaves}  # the compiled toolkit's pairs
    from . import check_sandbox, confinement
    # Exports of the original, with its tests: in the job's own directory for them, which no session reads.
    with tempfile.TemporaryDirectory(prefix="nanolize-knockout-", dir=confinement.scratch()) as directory:
        def runs(name, knocked, names, guarded=True, without=None, own=(), hook=None):
            # Where a cache directory is declared: a knocked-out export is no side's tree and has a directory
            # of its own, so no check passes there with what the intact original compiled; the control is
            # the original's source and has the original's (check_sandbox.sided). An export that is not lent
            # what a preparation built (``without``) is a knockout as well, with nothing rewritten.
            from . import check_sandbox
            # So is one in which the functions of a built extension module raise (``hook``: _tree_runs).
            with check_sandbox.sided("knockout" if knocked or without is not None or hook is not None else "original",
                                     plan.get("manifest")):
                return _tree_runs(root, commit, snapshot, Path(directory) / name, knocked, names, checks, results,
                                  inputs, deadline, guarded=guarded, source=source, prepared=prepared, without=without,
                                  own=own, hook=hook)

        # Which of the candidate modules a knocked run can replace anything of, asked once for each, in an export
        # of its own (extension_knockout.probe): ``via``, how each leaf with such a module is knocked out through
        # it; ``unprobed``, why a leaf with candidates is not. Nothing is asked where no leaf has a module.
        via, unprobed = {}, {}
        if extensions:
            asked = Path(directory) / "extension-probe"
            try:
                with check_sandbox.sided("original", plan.get("manifest")):
                    made = any(entry["items"] for entry in extensions.values()) \
                        and export(root, commit, snapshot, asked, deadline, prepared=prepared) is None
                    answers = extension_knockout.probe(asked, extensions, checks, eligible, declared, deadline) if made else {}
                    via, unprobed = extension_knockout.judged(extensions, answers, asked if made else None)
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
                via, unprobed = extension_knockout.judged(extensions, {}, None)
            finally:
                shutil.rmtree(asked, ignore_errors=True)
        # The leaves that are judged so. Each is one of which the knockout of Python functions replaces
        # nothing (a candidate is no other leaf's): it owns no Python file alone, or its Python files define no
        # function and only hand the built module's names on, so no export is made to find that out again.
        through = frozenset(via)

        # A check must first reproduce its baseline in a pristine export, so what an export lacks
        # (untracked files, the checkout's history) never becomes a synthetic kill. Every export
        # is a repository of its own with one clean commit and the checkout's built native
        # binaries, the control and the knocked ones alike, so a check that asks Git for its files
        # or head, or imports a built extension, finds the same kind of repository in both (each
        # export has a head of its own: no check passes by naming one).
        width = max(1, min(policy["max_workers"], len(exported)))
        if width > 1:
            # Beside each other, in exports of their own; what did not reproduce so runs once more alone.
            shares = [exported[index::width] for index in range(width)]
            with ThreadPoolExecutor(max_workers=width) as pool:
                parts = list(pool.map(inheriting(lambda item: runs("control-%d" % item[0], [], item[1])),
                                      enumerate(shares)))
            control = {name: item for part in parts for name, item in part.items()}
            control.update(runs("control", [], [name for name in exported
                                                if control[name]["outcome"] != "control_passed"]))
        else:
            control = runs("control", [], exported) if exported else {}  # no export where no check needs one
        reproduced = [name for name in exported if control[name]["outcome"] == "control_passed"]
        hookable = pythons & set(reproduced)  # the checks a leaf's extension is knocked out under
        # The checks of each compiled language that are knocked out against a leaf of it: one export that is
        # kept for them, in which they first have to reproduce their baseline, as every check has to in its control.
        for language in sorted({entry["language"] for entry in served.values()}):
            names = [name for name in eligible if spoken[name] == language
                     and any(toolkit_pair(name, leaf) and unserved(leaf) is None for leaf in pairs[name])]
            if names:
                kept[language] = _Kept(root, commit, snapshot, Path(directory) / ("kept-" + language), language, names,
                                       checks, results, inputs, deadline, source=source, prepared=prepared)
                with check_sandbox.sided("original", plan.get("manifest")):
                    kept_control.update(kept[language].runs([], names))
        # The checks whose kills may be confirmed beside others: the baseline saw them observe the same there.
        safe = {name for name in reproduced if (results.get(name) or {}).get("parallel_safe") is True} \
            if policy["max_workers"] > 1 else set()
        for stage in ("declared", "undeclared"):
            due = {leaf: [name for name in (counted if leaf in inert else reproduced) if leaf in pairs[name]
                          and (leaf in declared[name]) == (stage == "declared") and not toolkit_pair(name, leaf)]
                   for leaf in leaves}
            # The same for the compiled toolkit's pairs: the checks that reproduced in their language's kept export.
            kept_due = {leaf: [name for name in (kept[served[leaf]["language"]].names if leaf in served
                                                 and served[leaf]["language"] in kept and unserved(leaf) is None else ())
                               if leaf in pairs[name] and (leaf in declared[name]) == (stage == "declared")
                               and kept_control[name]["outcome"] == "control_passed"] for leaf in leaves}

            # A stage with no pair (the undeclared one of a matrix over declared pairs) is not told: nothing
            # is knocked out in it, and the last a matrix said would be a stage it never ran.
            staged = any(due.values()) or any(kept_due.values())
            if staged:
                tell(stage=stage)

            def column(index_leaf, staged=staged, kept_due=kept_due):
                """A leaf's outcomes in this stage, and the checks whose outcome is the plain knockout's."""
                try:
                    outcomes, plain = knocked(index_leaf)
                    # A leaf with a candidate module that was not knocked out says so on every pair that got
                    # no verdict, also where its Python files hold no function for a knockout to replace.
                    for item in outcomes.values() if index_leaf[1] in unprobed else ():
                        if item["outcome"] == "not_assessable":
                            item.setdefault(extension_knockout.UNPROBED, unprobed[index_leaf[1]])
                    return unbuilt(index_leaf, partly(index_leaf[1], outcomes), plain)
                finally:
                    if staged and not kept_due[index_leaf[1]]:  # a leaf with pairs of the toolkit is done after them
                        tell(done=1)

            def unbuilt(index_leaf, outcomes, plain, stage=stage):
                """A leaf's outcomes (knocked's), each with what its check showed once more in an export
                that was not lent what a preparation built from the leaf's own files (``built``:
                withheld) and in which nothing was rewritten, under ``unbuilt``. Asked only where the
                knockout of the leaf's functions found nothing to replace (NOTHING_TO_REPLACE): a leaf
                with Python functions of its own is judged by their knockout alone, and a check of it
                that survived that, or only broke importing, stays what it was. (Before, such a check
                was asked too, and one that fails without any built product, as every check does where
                the package needs one to be imported, became a valid test of a leaf whose functions it
                was shown not to watch.) Of the leaf's declared checks alone: a check nobody declared
                for the leaf says nothing of it by failing there. Kept: a verdict (the check passed
                there, or failed), and that the failure was the project's own import (UNIMPORTABLE).
                The budget, or an export that could not be made, changes nothing. What the function
                knockout showed stays beside it until the kills are confirmed (settled)."""
                index, leaf = index_leaf
                names = [name for name, item in outcomes.items()
                         if item["outcome"] == "not_assessable" and item.get("reason") in NOTHING_REPLACED] \
                    if stage == "declared" and leaf in built else []
                asked = runs(f"{stage}-{index}-withheld", [], names, without=built.get(leaf), own=sources[leaf])
                for name, item in asked.items():
                    if item["outcome"] in {"survived", "killed"} or item.get("reason") == UNIMPORTABLE:
                        outcomes[name] = {**outcomes[name], "unbuilt": item}
                return outcomes, plain

            def settled(index, leaf, outcomes):
                """What the runs without the built product (unbuilt) change of a leaf's ``outcomes``, once
                each kill there was found again in a second such export, alone, as a behavioral kill is
                confirmed: {check: its pair}.

                A check that failed both times is killed by that (WITHHELD). Every other check keeps
                what it had, counting without evidence as a check of a leaf with nothing to replace
                does (not_assessable): one whose kill was not found again (nothing is known of it),
                one that failed because the project itself cannot be imported without what was
                withheld (its pair says ``withheld_inconclusive``: UNIMPORTABLE), and one that passed
                without the product, whose pair then names what was withheld (``withheld``). With one
                exception: where a check of the leaf was killed here, the leaf's code is shown to be
                what was built, and a check of it that passes without that has survived. Where none
                was, nothing ties the leaf to the product (its files may lie below a path a recipe
                names for another reason), and its checks count as they did."""
                asked = {name: item.pop("unbuilt") for name, item in outcomes.items() if "unbuilt" in item}
                needed = [name for name, item in asked.items() if item.get("kill_kind") == WITHHELD]
                again = runs(f"{stage}-{index}-again-withheld", [], needed, without=built.get(leaf), own=sources[leaf])
                killed = {name: again[name] for name in needed if again[name].get("kill_kind") == WITHHELD}
                passed = {name: item for name, item in asked.items() if item["outcome"] == "survived"}
                unsure = {name: {**outcomes[name], "withheld_inconclusive": UNIMPORTABLE}
                          for name, item in asked.items() if item.get("reason") == UNIMPORTABLE}
                return {**unsure, **killed, **{
                    name: item if killed else
                    {**outcomes[name], **{key: item[key] for key in ("withheld", "withheld_more") if key in item}}
                    for name, item in passed.items()}}, len(needed)

            def unreplaced(leaf):
                """The pair of a check and ``leaf`` where nothing of the leaf was replaced under the check."""
                said = unprobed.get(leaf)  # a leaf with candidate modules of which none was knocked out: why
                return {"outcome": "not_assessable", "reason": "no_function_bodies" if sources[leaf] else no_source(leaf),
                        **({NOTHING_TO_KNOCK_OUT: True} if leaf in inert else {}),
                        **({extension_knockout.UNPROBED: said} if said else {})}

            def ran(tag, leaf, names, guarded=True):
                """One knockout of ``leaf`` under ``names``: its files rewritten or, for a leaf that is judged
                through its built extension (``through``), the functions of the extension's modules replaced
                (``hook``), under the checks among ``names`` that start a Python interpreter and reproduced in
                the control. Every other check of such a leaf keeps the pair it has without this knockout: a
                program that is no Python interpreter loads no startup file, and would only seem to survive."""
                if leaf not in through:
                    return runs(tag, sources[leaf], names, guarded)
                found = runs(tag, [], [name for name in names if name in hookable], guarded,
                             hook=(via[leaf]["paths"], guarded))
                for item in found.values():
                    if item["outcome"] in {"survived", "killed"}:
                        item[extension_knockout.PAIR] = list(via[leaf]["modules"])
                pair = unreplaced(leaf)
                # A check under which the module was not knocked out says which kind of check it is.
                return {**{name: {**pair, extension_knockout.UNPROBED: {"reason": (
                    extension_knockout.NO_COMMAND if name not in pythons else extension_knockout.HEAVY
                    if skipped.get(name) == "heavy_check" else extension_knockout.NO_CONTROL)}}
                    for name in names if name not in hookable}, **found}

            def partly(leaf, outcomes):
                """``outcomes`` of ``leaf``, where a check that passed with the functions of an extension
                replaced is no survivor because a knocked run left something of the leaf's modules as it is (a
                class that takes no other members, a callable object, a module of the leaf that was not knocked
                out): the check may reach the leaf through that, so its pair is the one it has without this
                knockout and says what was left (PARTLY, ``unreplaced``). A kill there is a kill."""
                left = via[leaf]["unreplaced"] if leaf in through else ()
                if not left:
                    return outcomes
                kept = {key: value for key, value in unreplaced(leaf).items() if key != NOTHING_TO_KNOCK_OUT}
                said = {PARTLY: True, "unreplaced": left[:extension_knockout.MAX_NAMED],
                        **({"unreplaced_more": len(left) - extension_knockout.MAX_NAMED}
                           if len(left) > extension_knockout.MAX_NAMED else {})}
                return {name: {**kept, **said, extension_knockout.PAIR: item[extension_knockout.PAIR]}
                        if item["outcome"] == "survived" and extension_knockout.PAIR in item else item
                        for name, item in outcomes.items()}

            def knocked(index_leaf):
                index, leaf = index_leaf
                if not sources[leaf] and leaf not in through:
                    pair = unreplaced(leaf)  # asked once for the column: it reads the plan
                    return {name: dict(pair) for name in due[leaf]}, set()
                if leaf in unguarded:  # its declared checks showed that the leaf cannot hold the guard
                    return ran(f"{stage}-{index}", leaf, due[leaf], False), set(due[leaf])
                outcomes = ran(f"{stage}-{index}", leaf, due[leaf])
                unsettled = [name for name, item in outcomes.items()
                             if item["outcome"] in {"survived", "killed"} and item.get("kill_kind") != "behavior"]
                if len(unsettled) < len([item for item in outcomes.values() if item["outcome"] in {"survived", "killed"}]) \
                        or not unsettled or stage == "undeclared" and not _import_only(outcomes):
                    return outcomes, set()  # a behavioral kill, nothing to run again, or pairs nobody declared
                plain = ran(f"{stage}-{index}-plain", leaf, unsettled, False)
                taken = {name for name in unsettled if _stands(outcomes[name], plain[name]) is plain[name]}
                if any(outcomes[name].get("kill_kind") == "import" and not outcomes[name].get("raised") for name in taken):
                    unguarded.add(leaf)  # importing broke before any knocked function raised: the guard itself did it
                return {**outcomes, **{name: plain[name] for name in taken}}, taken

            with ThreadPoolExecutor(max_workers=policy["max_workers"]) as pool:
                found = dict(zip(leaves, pool.map(inheriting(column), enumerate(leaves))))
            if staged:
                tell(confirm=sum(item.get("kill_kind") == "behavior"
                                 or (item.get("unbuilt") or {}).get("kill_kind") == WITHHELD
                                 for outcomes, _ in found.values() for item in outcomes.values()))
            def beside(index_leaf, found=found):
                """A leaf's behavioral kills of parallel-safe checks, run again beside the other leaves'."""
                index, leaf = index_leaf
                outcomes, plain = found[leaf]
                killed = [name for name, item in outcomes.items() if item.get("kill_kind") == "behavior" and name in safe]
                return {**ran(f"{stage}-{index}-beside", leaf, [name for name in killed if name not in plain]),
                        **ran(f"{stage}-{index}-beside-plain", leaf, [name for name in killed if name in plain], False)}

            confirmed = {leaf: {} for leaf in leaves}
            if safe:
                with ThreadPoolExecutor(max_workers=policy["max_workers"]) as pool:
                    confirmed = {leaf: {name: item for name, item in outcomes.items()
                                        if item.get("kill_kind") == "behavior"
                                        and item.get("failed_cases") == found[leaf][0][name].get("failed_cases")}
                                 for leaf, outcomes in zip(leaves, pool.map(inheriting(beside), enumerate(leaves)))}
            for index, leaf in enumerate(leaves):  # alone, so a clash with a parallel check fakes no kill or case
                outcomes, plain = found[leaf]
                killed = [name for name, item in outcomes.items() if item.get("kill_kind") == "behavior"]
                alone = [name for name in killed if name not in confirmed[leaf]]  # not reproduced beside others, or not safe
                again = {**confirmed[leaf],
                         **ran(f"{stage}-{index}-again", leaf, [name for name in alone if name not in plain]),
                         **ran(f"{stage}-{index}-again-plain", leaf, [name for name in alone if name in plain],
                               False)}  # each knocked out the way that found the kill
                changed, needed = settled(index, leaf, outcomes)  # before the outcomes are kept: it takes its part out
                columns[leaf].update(outcomes)
                columns[leaf].update({name: item if item.get("kill_kind") == "behavior" else {
                    "outcome": "unconfirmed_kill", "reason": item.get("reason", "kill_not_reproduced")}
                    for name, item in again.items()})
                columns[leaf].update(changed)
                if killed or needed:
                    tell(confirm=-len(killed) - needed)
            # The compiled toolkit's pairs of the stage, language after language and leaf after leaf in the kept
            # export: the leaf's files marked, its checks run, and each behavioral kill run once more with the
            # same marks (nothing is built again for it). There is one way to knock compiled code out: no plain run.
            def kept_runs(export_, marked, names):
                # Where a cache directory is declared, a knocked run has a directory of its own that goes with
                # it, as every knocked export has: what one leaf's run left there is not found by the next, nor
                # by a later matrix of the job. (The build directory of the export is the verifier's and stays.)
                with check_sandbox.sided("knockout", plan.get("manifest")):
                    return export_.runs(marked, names)

            for language, export_ in kept.items():
                for leaf in leaves:
                    if not kept_due[leaf] or served[leaf]["language"] != language:
                        continue
                    marked = _Knocked(served[leaf]["files"])
                    outcomes = kept_runs(export_, marked, kept_due[leaf])
                    killed = [name for name, item in outcomes.items() if item.get("kill_kind") == "behavior"]
                    tell(confirm=len(killed))
                    again = kept_runs(export_, marked, killed) if killed else {}
                    kept_columns[leaf].update(outcomes)
                    kept_columns[leaf].update({name: item if item.get("kill_kind") == "behavior" else {
                        "outcome": "unconfirmed_kill", "reason": item.get("reason", "kill_not_reproduced")}
                        for name, item in again.items()})
                    tell(done=1, confirm=-len(killed))
    for leaf, outcomes in columns.items():
        for item in outcomes.values():
            item.pop("raised", None)
        if _import_only(outcomes):
            # Knocked out either way, nothing imports any more: no behavior is measured.
            columns[leaf] = {name: {"outcome": "not_assessable", "reason": BREAKS_IMPORT} for name in outcomes}
    for leaf, outcomes in kept_columns.items():  # the same of the toolkit's pairs, by themselves: its programs never loaded
        if _import_only(outcomes):
            kept_columns[leaf] = {name: {"outcome": "not_assessable", "reason": BREAKS_IMPORT} for name in outcomes}

    def unassessed(name, leaf):
        if skipped[name]:
            return {"outcome": "not_assessed", "reason": skipped[name]}
        if toolkit_pair(name, leaf) and unserved(leaf) is not None:
            return {"outcome": "error", "reason": unserved(leaf)}
        found = (kept_control if toolkit_pair(name, leaf) else control)[name]
        return {"outcome": "not_assessed", "reason": found["reason"],
                **{key: found[key] for key in ("detail", "why") if key in found}}

    return {name: {leaf: (kept_columns if toolkit_pair(name, leaf) else columns)[leaf].get(name) or unassessed(name, leaf)
                   for leaf in targets}
            for name, targets in pairs.items()}


def _import_only(outcomes):
    """Whether every check of a knocked-out leaf failed while importing: no outcome shows behavior."""
    return bool(outcomes) and all(item.get("kill_kind") == "import" for item in outcomes.values())


def _stands(guarded, plain):
    """Which outcome of one check is kept, the guarded knockout's or the plain one's of the same leaf.

    The plain one when it is a behavioral kill: the check's own top level runs the leaf, which
    the guard lets through. For a check that failed while importing under the guard, also
    whatever else the plain knockout showed, since only two import failures say that the
    knockout breaks importing: it passed, the budget ran out before it ran, no export could be
    made. One exception: "nothing can be knocked out" (no_function_bodies: the leaf's own modules
    seem to run every function at import) is not kept when a knocked function did raise under
    the guard (``raised``), which shows that one can be. Else the guarded one.

    That exception is there so that the plain knockout's reading of the source (it keeps every
    function the leaf's modules seem to run at import, a class's methods for one instance made
    there) never makes a leaf count as covered without evidence while the guard does knock its
    functions out. A check that passed under the guard is the same case, and for the same
    reason it stays ``survived`` when the plain knockout found nothing to replace: every
    function of the leaf raised when called and the check did not notice. That holds for a
    leaf whose public behavior is data its modules make at import, too: no knockout of function
    bodies shows that a test of the data depends on the leaf, so such a test is no valid test
    (the test design may keep it as pinned, leaf_test_design.design_tests).
    """
    if plain.get("kill_kind") == "behavior":
        return plain
    if guarded.get("kill_kind") != "import" or plain.get("kill_kind") == "import" \
            or plain.get("reason") == "no_function_bodies" and guarded.get("raised"):
        return guarded
    return plain


def _tree_runs(root, commit, snapshot, tree, knocked, names, checks, results, inputs, deadline, guarded=True,
               source=(), prepared=None, without=None, own=(), hook=None):
    """Run ``names`` once in a fresh export of ``commit`` whose ``knocked`` files raise in every function:
    ``guarded``, unless a module is being imported; else the plain way (see _Knockout). ``source``: the
    project's Python source files, whose import a knocked function may break (_kill_kind). ``prepared``:
    what the export is lent of a preparation's entries (export). ``without`` (None: nothing): the entries a
    preparation left, by path, that this export is not lent (withheld). It is then a knockout of what was
    built, whatever ``knocked`` holds: a check that passes survived, and one that fails is killed by that
    (WITHHELD), where an export with nothing knocked out is otherwise the control. Either pair names the
    entries (``withheld``: at most MAX_WITHHELD, and ``withheld_more``). A check that fails there because a
    module of the project could not be imported, other than one of ``own`` (the Python files of the leaf this
    export is for), is no kill: the project needs what was withheld to be imported at all, so the failure says
    nothing of the leaf (not_assessed, UNIMPORTABLE; _project_import_failed).

    ``hook`` (None: none): (the repository-relative files of built extension modules, whether guarded). The
    export is then a knockout too, of those modules, though no file of it is rewritten: each check runs with
    a startup file of the verifier's before its ``PYTHONPATH`` (extension_knockout.write, hooked), which
    replaces the functions a module hands out when it is loaded from one of those files. A check that
    passes survived, one that fails is killed, and how is read as for a Python function that raised.

    An export lies at another path than the tree the baseline ran in. An output check whose output
    the baseline found to differ with the tree (its result's ``tree_dependent``, which a baseline
    marks that asked the check in a copy of the tree: verification._ask_of_the_tree)
    prints another path here whatever is knocked out, so that difference is no sign of anything:
    such a check is read by its exit status, its cases, the streams the original printed the same
    in both trees and, in the streams that differ, what is left once the baseline's tree is put
    where the export printed its own, where the baseline found that this reconciles the
    original's two outputs (repair_policy.differs_with_tree_alone; the two trees are the
    baseline's and this export, whatever the length of the export's path: the verifiers read so
    only in a tree as long as the one the baseline looked for, verification.trees_for, and a
    check this control does not reproduce is a test of no leaf, as it always was). Where it
    does not (the tree's base name, a line laid out by the path's length), nothing of those
    streams is a sign of anything. It is then reproduced in the control (before, it
    never was, and was a valid test of no leaf under a name that misled:
    check_not_reproduced_in_export), and a knockout that makes it fail, lose a case or print
    something else on such a stream kills it. A result without the mark is compared as it always
    was.

    A check that survives the knockout of a leaf with functions in a file it shares (``knocked``'s
    ``only``) is recorded with the functions that were replaced there (``replaced``:
    ``file:function``, at most MAX_REPLACED, and ``replaced_more``, how many more there are), as
    one that survives a plain knockout is with the functions it kept. Nothing else that the
    leaf's names reach in such a file is replaced (a method a class inherits, a name bound to a
    call), so a check that reaches the leaf through that passes for another reason than a weak
    assertion, and whoever reads the pair can tell. A validity record keeps this for the leaves
    a check is a test of (assess)."""
    from .repair_policy import tree_dependent_streams
    def every(outcome, reason, detail=""):
        said = {"detail": detail} if detail else {}
        return {name: {"outcome": outcome, "reason": reason, **said} for name in names}

    if not names:
        return {}
    if deadline <= time.monotonic():
        return every("not_assessed", EXHAUSTED)  # before exporting: queued leaves stop at once
    kept, replaced, unreplaced, startup = [], [], [], None
    # Where the functions of the leaf's ES modules are taken from: the structure index, the reader, or one
    # for some files and the other for the rest. None for a knockout of Python files alone.
    # Known once the files are rewritten (``mixed``: the files of the index in which the reader placed more).
    modules, mixed = [name for name in knocked if es_knockout.is_source(name)], []
    indexed = getattr(knocked, "placed", None) or {}

    def taken():
        return None if not modules else INDEXED if all(name in indexed for name in modules) and not mixed \
            else BOTH if any(name in indexed for name in modules) else READ
    # The checks among these whose output differs with the tree, by the baseline's own mark: {name: streams}.
    placed = tree_dependent_streams([results[name] for name in names if name in results], [])

    def usable(tree):
        frozen = {name: inputs[name] for name in names}
        return None if core._refresh_inputs(tree, frozen) == frozen else "frozen_inputs_unavailable"

    def knock(tree, modules):
        knockout = _Knockout(None if guarded else _runs_at_import(modules.values()))
        # In a file the leaf shares, only the functions that are the leaf's (``only``); None: every function.
        only = getattr(knocked, "only", None) or {}
        chosen = {name: _named_functions(module, only[name]) if name in only else None for name, module in modules.items()}
        # What a plain knockout leaves working: a check that passes may exercise nothing else.
        kept.extend(sorted({node.name for name, module in modules.items() for node in ast.walk(module)
                            if id(node) in (knockout.kept or ()) and (chosen[name] is None or id(node) in chosen[name])}))
        # What it replaces in the files the leaf shares: these functions, and nothing else the leaf's names reach there.
        # A function that several statements define (overloads, one of two under an ``if``) is named once.
        replaced.extend(dict.fromkeys(
            name + ":" + function for name, module in sorted(modules.items()) if chosen[name] is not None
            for function, node in sorted(_functions(module.body), key=lambda item: item[0])
            if id(node) in chosen[name] and id(node) not in (knockout.kept or ())))
        for name, module in modules.items():
            (tree / name).write_text(written(knockout.knock(module, chosen[name])), encoding="utf-8")
        # The leaf's ES modules: every function of them throws unless a module of the project is being loaded,
        # either way, and the project's other ES modules are marked as such (es_knockout).
        bodies = knockout.bodies + es_knockout.knock_out(
            tree, [name for name in knocked if name not in modules and es_knockout.is_source(name)],
            getattr(knocked, "beside", None) or (),
            getattr(knocked, "placed", None), unreplaced, getattr(knocked, "exports", None), replaced, mixed)
        return "no_function_bodies" if knocked and not bodies else None  # nothing that can be knocked out

    try:
        reason = export(root, commit, snapshot, tree, deadline, rewrite=knock, files=knocked, usable=usable,
                        prepared=prepared, without=without or ())
        if reason is not None:
            return every("not_assessable" if reason == "no_function_bodies" else "error", reason)
        if hook is not None:  # beside the export, which stays the commit's tree with what a build left
            startup = extension_knockout.write(tree.with_name(tree.name + "-startup"), tree, *hook)
            checks = {**checks, **{name: extension_knockout.hooked(checks[name], startup) for name in names}}
        before, held, outcomes = _signature(tree), _directories(tree), {}
        for name in names:
            ran = _ran(root, tree, name, checks, results, placed, deadline)
            if ran is None:
                outcomes[name] = {"outcome": "not_assessed", "reason": EXHAUSTED}  # the budget ran out, not the check
                continue
            observed, status = ran
            outcomes[name] = _outcome(status, observed, results[name], knocked, source, without is not None,
                                      checks[name].get("argv"), hooked=hook is not None)
            if outcomes[name].get("kill_kind") == WITHHELD and _project_import_failed(observed, source, own):
                outcomes[name] = {"outcome": "not_assessed", "reason": UNIMPORTABLE}
            if without is not None and outcomes[name]["outcome"] in {"survived", "killed"}:
                outcomes[name]["withheld"] = list(without[:MAX_WITHHELD])
                if len(without) > MAX_WITHHELD:
                    outcomes[name]["withheld_more"] = len(without) - MAX_WITHHELD
            if kept and outcomes[name]["outcome"] == "survived":
                outcomes[name]["kept"] = kept[:MAX_KEPT]
                if len(kept) > MAX_KEPT:
                    outcomes[name]["kept_more"] = len(kept) - MAX_KEPT
            if replaced and outcomes[name]["outcome"] == "survived":
                outcomes[name]["replaced"] = replaced[:MAX_REPLACED]
                if len(replaced) > MAX_REPLACED:
                    outcomes[name]["replaced_more"] = len(replaced) - MAX_REPLACED
            if taken() and outcomes[name]["outcome"] in {"survived", "killed"}:
                outcomes[name][FUNCTIONS] = taken()
            if unreplaced and outcomes[name]["outcome"] == "survived":
                if any(not item.endswith(("(overload)", "(declaration)")) for item in unreplaced):
                    outcomes[name][PARTLY] = True  # code of the leaf that could run was not knocked out
                outcomes[name]["unreplaced"] = unreplaced[:es_knockout.MAX_UNREPLACED]
                if len(unreplaced) > es_knockout.MAX_UNREPLACED:
                    outcomes[name]["unreplaced_more"] = len(unreplaced) - es_knockout.MAX_UNREPLACED
            if outcomes[name].get("kill_kind") == "import" and KNOCKED in (
                    str(observed.get("stderr", "")) + str(observed.get("stdout", ""))):
                outcomes[name]["raised"] = True  # for _stands; never part of the matrix
        # One altered export invalidates every observation made in it.
        return every("error", "checks_modified_inputs") if _altered(tree, before, held) else outcomes
    except subprocess.TimeoutExpired as error:
        # Where the export itself ran out of time over the files Git had to convert (ConversionExhausted), the
        # pair says so in ``why``: nanolize's own sentence, which a record keeps (a ``detail`` is captured
        # output, and a validity record takes it out of its pairs).
        said = getattr(error, "said", None)
        return {name: {"outcome": "not_assessed", "reason": EXHAUSTED, **({"why": said} if said else {})} for name in names}
    except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError) as error:
        return every("error", UNAVAILABLE, _line(type(error).__name__ + ": " + str(error)))
    finally:
        shutil.rmtree(tree, ignore_errors=True)  # one export at a time per worker
        if startup is not None:
            extension_knockout.remove(startup)


def _ran(root, tree, name, checks, results, placed, deadline):
    """One run of the check ``name`` in the export ``tree`` and how it compares with its baseline:
    (the run's result, "passed" | "regressed" | what else verification.compare_result says), or None
    where the budget ran out before the check ended (``deadline``), which is no statement about it.
    ``placed``: the checks whose output differs with the tree, by the baseline's own mark
    (_tree_runs); such a check that ended as on the original, with its cases, passed."""
    from . import scenarios
    from .repair_policy import TREE_DEPENDENT
    remaining = deadline - time.monotonic()
    # A scenario's cases are read against what the original showed, in a knockout as in a candidate.
    observed = remaining > 0 and core._run_check(tree, {**scenarios.expecting(checks[name], results[name]),
                                                        "timeout": min(checks[name]["timeout"], remaining),
                                                        "_until": deadline})
    if not observed or observed["status"] == "timed_out" and (
            remaining < checks[name]["timeout"] or _ended_by_budget(observed, checks[name]["timeout"], deadline)):
        return None
    status, why = core.compare_result(checks[name], results[name], observed, placed=placed, trees=(str(root), str(tree)))
    return observed, "passed" if why == TREE_DEPENDENT else status  # only where it ran shows


def _ended_by_budget(observed, limit, deadline):
    """Whether the budget, and not its own limit, ended the run ``observed`` of a compiled check that
    timed out. Such a check is built inside the call that runs it, and the build counts against the
    matrix's deadline: what was left before the call says nothing of what was left when the program
    started. The budget ended it where the deadline is over and either the build gave no program (it
    has a limit of its own, longer than the check's) or the program ran for less than the check's own
    ``limit``. For every other check the time left before the call says it, as it always did."""
    if not isinstance(observed.get("build"), dict) or deadline > time.monotonic():
        return False
    spent = observed.get("duration_seconds")
    return _no_program(observed) is not None or type(spent) in (int, float) and spent < limit


def _built_knocked(observed):
    """The files that the build of a compiled check really compiled knocked out, as the result ``observed``
    of the check's run names them (its ``build``, verification's record of the toolkit's answer); none
    for a result that names none."""
    build = observed.get("build")
    found = build.get("knocked") if isinstance(build, dict) else None
    return [name for name in found if isinstance(name, str)] if isinstance(found, list) else []


def _no_program(observed):
    """How the build of a compiled check ended where it gave no program to run ("failed", "timed_out",
    "unavailable"), by the result ``observed`` of the check's run; None for a run whose program was
    built, and for every check that is built by nobody (verification.build_outcome says it, the one
    place that knows the result of such a check)."""
    return core.build_outcome(observed)


def _state(tree, skip=()):
    """{path: what stands there} for every path below the directory ``tree`` but the names ``skip`` at
    its top: ("dir", mode), ("link", its text), ("file", mode, size, time in nanoseconds), or ("other",)
    for what is none of these. Nothing is read and no link is followed."""
    found = {}
    for directory, dirs, names in os.walk(tree):
        relative = os.path.relpath(directory, tree)
        prefix = "" if relative == os.curdir else relative.replace(os.sep, "/") + "/"
        if not prefix:
            dirs[:] = [name for name in dirs if name not in skip]
            names = [name for name in names if name not in skip]
        for name in (*dirs, *names):
            status = os.lstat(os.path.join(directory, name))
            mode = stat.S_IMODE(status.st_mode)
            found[prefix + name] = (("link", os.readlink(os.path.join(directory, name))) if stat.S_ISLNK(status.st_mode)
                                    else ("dir", mode) if stat.S_ISDIR(status.st_mode)
                                    else ("file", mode, status.st_size, status.st_mtime_ns) if stat.S_ISREG(status.st_mode)
                                    else ("other",))
    return found


class _Kept:
    """One export of the frozen commit that is kept for the checks of one compiled language that are
    knocked out through its toolkit (``names``), where every other knockout has a fresh export.

    A check of designed files is built before it runs, against the tree it runs in, into the
    verifier's directory of that tree (nanolize.compiled). A fresh export for each knocked leaf
    would build the whole project each time; in an export that stays, the first run builds it and a
    later one only what the tree's marks changed. So the control, each leaf's knockout and each
    kill's second run are runs in this one export, one after another (runs): only its marks differ
    (nanolize.compiled.mark), and no file of it is rewritten. A run counts as one with the leaf knocked
    out only where its build says that it compiled a file of the leaf so (NOT_APPLIED).

    The export is made by the first run that needs it, as every export is (export: the commit's
    files, a repository of its own, what a build and a preparation left; the frozen inputs of
    all its checks). It starts without a verifier's directory: marks or a build directory that
    were lent into it with something else are another tree's, and are taken out before the first
    run, so that no run of it is built by marks this export did not write. What makes an export
    unusable holds for every later run too (``refused``).

    A fresh export goes with its run, and so does whatever the run left in it. This one stays, so
    after EVERY run of a check it is put back to exactly what the export wrote, the verifier's
    directory alone excepted (_put_back): what is new is removed (a scratch file, a lock, a log, a
    directory a check made, whatever its kind and wherever it lies), and what changed or went is
    written again with its content, its mode and its time, so that a build after it compiles nothing
    that it would not have compiled without the run. A knocked case ends its process where it enters
    the leaf, so a knocked run is exactly the run that leaves things behind, and a later check that
    passes or fails by them would be judged by another leaf's knockout. What a check is said to have
    done is what main says of a fresh export: where it changed what the export's other checks read
    (_altered: a source, test or dependency file) its own pair is void (checks_modified_inputs);
    whatever else it left changes nothing of its verdict, and the pair says that the export was put
    back after it (PUT_BACK). The runs after it are clean either way.
    Where the export cannot be put back (a file it was lent after its commit changed, its own
    repository does not give a file back as it was), it is dropped and the next run makes a new
    one, in a directory of a new name: what could not be removed of the old one is not in its way."""

    def __init__(self, root, commit, snapshot, tree, language, names, checks, results, inputs, deadline,
                 source=(), prepared=None):
        self.root, self.commit, self.snapshot, self.base, self.language = root, commit, snapshot, Path(tree), language
        self.names, self.checks, self.results, self.inputs, self.deadline = list(names), checks, results, inputs, deadline
        self.source, self.prepared = source, prepared
        self.tree, self.standing, self.refused, self.exports, self.marks = self.base, False, None, 0, None

    def _usable(self, tree):
        frozen = {name: self.inputs[name] for name in self.names}
        return None if core._refresh_inputs(tree, frozen) == frozen else "frozen_inputs_unavailable"

    def _drop(self):
        shutil.rmtree(self.tree, ignore_errors=True)
        self.standing, self.marks = False, None

    def _stand(self, knocked):
        """Make the export where there is none and mark it for ``knocked``: None, or why no export of
        this commit can be used."""
        from . import compiled
        if self.refused is not None:
            return self.refused
        if not self.standing:
            self.exports += 1
            self.tree = self.base if self.exports == 1 else self.base.with_name(self.base.name + "-" + str(self.exports))
            reason = export(self.root, self.commit, self.snapshot, self.tree, self.deadline, usable=self._usable,
                            prepared=self.prepared)
            if reason is not None:
                self.refused = reason
                self._drop()
                return reason
            # The verifier's directory of an export is this export's own: marks and builds that came with
            # what the export was lent (a tree that was copied whole carries them) are another tree's.
            runtime = self.tree / compiled.RUNTIME
            if runtime.is_symlink() or runtime.is_file():
                runtime.unlink()
            elif runtime.exists():
                shutil.rmtree(runtime)
            self.skip = (".git", compiled.RUNTIME)
            self.state = _state(self.tree, self.skip)
            # What the export's own repository holds (its one commit: every file of the frozen commit) can be
            # given back by it; what the export was lent after that commit cannot.
            listed = run_git(self.tree, "ls-files", "-z", timeout=max(1.0, self.deadline - time.monotonic()))
            if listed.returncode != 0:
                raise RuntimeError("the export's own repository does not list its files")
            self.tracked = {name for name in listed.stdout.decode("utf-8", "surrogateescape").split("\0") if name}
            self.digests = {name: file_sha256(self.tree / name) for name, entry in self.state.items()
                            if entry[0] == "file" and name in self.tracked}
            self.times = {name: os.lstat(self.tree / name).st_mtime_ns
                          for name in ("", *(name for name, entry in self.state.items() if entry[0] == "dir"))}
            self.before, self.held, self.standing = _signature(self.tree), _directories(self.tree), True
        if self.marks != list(knocked):
            compiled.mark(self.tree, self.language, knock=list(knocked))
            self.marks = list(knocked)
        return None

    def _put_back(self):
        """Make the export what it was when it was made (but the verifier's directory and the export's
        own repository): whether anything had to be put back. Raises where it cannot be done."""
        now = _state(self.tree, self.skip)
        if now == self.state:
            return False
        for name in sorted((name for name in now if name not in self.state), key=lambda name: name.count("/")):
            target = self.tree / name
            if now[name][0] == "dir" and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)  # with all a check put below it
            elif os.path.lexists(target):
                target.unlink()
        for name in sorted(self.state, key=lambda name: name.count("/")):
            entry, found, target = self.state[name], now.get(name), self.tree / name
            if found == entry:
                continue
            if found is not None and (found[0] != entry[0] or entry[0] != "dir"):
                if found[0] == "dir":
                    shutil.rmtree(target)
                else:
                    target.unlink()
            if entry[0] == "dir":
                target.mkdir(exist_ok=True)
                os.chmod(target, entry[1])
            elif entry[0] == "link":
                os.symlink(entry[1], target)
            elif entry[0] == "file" and name in self.tracked:
                held = run_git(self.tree, "cat-file", "blob", "HEAD:" + name)
                if held.returncode != 0 or hashlib.sha256(held.stdout).hexdigest() != self.digests[name]:
                    raise RuntimeError("the export's own repository does not give " + name + " back as it was")
                target.write_bytes(held.stdout)
                os.chmod(target, entry[1])
                os.utime(target, ns=(entry[3], entry[3]))
            else:
                # What the export was lent after its commit (a built binary, what a preparation left) is in no
                # repository of the export's: it cannot be given back, and the export is no longer what it was.
                raise RuntimeError("a file the export was lent changed or went: " + name)
        for name, moment in self.times.items():
            if os.lstat(self.tree / name).st_mtime_ns != moment:
                os.utime(self.tree / name, ns=(moment, moment))
        if _state(self.tree, self.skip) != self.state:
            raise RuntimeError("the export could not be put back to what it was")
        return True

    def runs(self, knocked, names):
        """Run ``names`` once in the export with the files ``knocked`` marked as knocked out (none: the
        control): {check: its outcome}, as _tree_runs gives them for a fresh export. After each of them
        the export is put back to what it was (see the class)."""
        from .repair_policy import tree_dependent_streams
        placed = tree_dependent_streams([self.results[name] for name in names if name in self.results], [])
        outcomes = {}
        for position, name in enumerate(names):
            if self.deadline <= time.monotonic():
                outcomes[name] = {"outcome": "not_assessed", "reason": EXHAUSTED}  # before exporting, and between runs
                continue
            try:
                reason = self._stand(knocked)
            except subprocess.TimeoutExpired as error:
                # No export in the time that was left, or none at all: said of every check that was still to
                # run, as of a fresh export that could not be made. None of them asks for another one.
                self._drop()
                said = getattr(error, "said", None)
                outcomes.update({rest: {"outcome": "not_assessed", "reason": EXHAUSTED, **({"why": said} if said else {})}
                                 for rest in names[position:]})
                break
            except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError) as error:
                self._drop()
                outcomes.update({rest: {"outcome": "error", "reason": UNAVAILABLE,
                                        "detail": _line(type(error).__name__ + ": " + str(error))} for rest in names[position:]})
                break
            if reason is not None:
                outcomes[name] = {"outcome": "error", "reason": reason}
                continue
            try:
                ran = _ran(self.root, self.tree, name, self.checks, self.results, placed, self.deadline)
                outcomes[name] = {"outcome": "not_assessed", "reason": EXHAUSTED} if ran is None else _outcome(
                    ran[1], ran[0], self.results[name], knocked, self.source, False, self.checks[name].get("argv"))
                if knocked and outcomes[name]["outcome"] in {"survived", "killed"} \
                        and not set(knocked) & set(_built_knocked(ran[0])):
                    # The marks named the leaf's files and the build compiled none of them so: whatever the
                    # check did, it did not do it with the leaf knocked out.
                    outcomes[name] = {"outcome": "error", "reason": NOT_APPLIED}
                if _altered(self.tree, self.before, self.held):
                    outcomes[name] = {"outcome": "error", "reason": "checks_modified_inputs"}  # its own pair, as in a fresh export
            except subprocess.TimeoutExpired as error:
                self._drop()
                said = getattr(error, "said", None)
                outcomes[name] = {"outcome": "not_assessed", "reason": EXHAUSTED, **({"why": said} if said else {})}
                continue
            except (OSError, ValueError, RuntimeError, SyntaxError, RecursionError) as error:
                self._drop()
                outcomes[name] = {"outcome": "error", "reason": UNAVAILABLE,
                                  "detail": _line(type(error).__name__ + ": " + str(error))}
                continue
            try:
                if self._put_back() and outcomes[name].get("reason") != "checks_modified_inputs":
                    outcomes[name][PUT_BACK] = True  # said on the pair: this check leaves things behind
            except (OSError, ValueError, RuntimeError):
                self._drop()  # it is not what the export was any more: the next run gets a new one
        return outcomes


def written(module):
    """The text of a rewritten module (a knocked-out or a slowed one), as the project's interpreter
    reads it, which may be an older one than this.

    Python 3.12 lets an f-string use its own quote inside a replacement field, and its ``ast.unparse``
    writes f-strings so (``f'{row['name']}'``), which no earlier interpreter reads. A rewritten file
    keeps the bodies it does not change, so one such f-string anywhere in a leaf's file made the whole
    file unreadable where the verifier ran on 3.12 and the project's checks on 3.11: the import
    failed, and that read as a knockout that breaks importing, or as a benchmark that fails when its
    leaf is slowed. An f-string that would be written so is written as the same call of
    ``str.format`` on its template instead, which formats each value the same way (all its values
    are evaluated before the first is formatted, where the f-string formatted each before it
    evaluated the next: only a value whose formatting has side effects could tell). So is one whose
    replacement field would be written with a backslash: an unparser from 3.12 on writes a string
    in a field with its escapes (a tab as ``\\t``), which no earlier interpreter reads there either,
    also where it no longer reuses the quote (3.13 and later)."""
    return ast.unparse(ast.fix_missing_locations(_PlainStrings().visit(module))) + "\n"


class _PlainStrings(ast.NodeTransformer):
    """The f-strings that ``ast.unparse`` would write with their own quote inside a replacement
    field, each as ``"<template>".format(<values>)``. The others stay f-strings: on an interpreter
    whose unparser never writes one so, nothing changes."""

    def visit_JoinedStr(self, node):
        for value in node.values:  # the expressions first: an f-string inside one is rewritten by itself
            self._values(value)
        if not (_reuses_quote(ast.unparse(node)) or _writes_escapes() and _escape_in_field(node)):
            return node
        template, arguments = _template(node)
        if template is None:
            return node  # a format specification that str.format cannot say: left as it is
        return ast.copy_location(ast.Call(func=ast.Attribute(value=ast.Constant(template), attr="format", ctx=ast.Load()),
                                          args=arguments, keywords=[]), node)

    def _values(self, value):
        if isinstance(value, ast.FormattedValue):
            value.value = self.visit(value.value)
            for piece in value.format_spec.values if value.format_spec is not None else ():
                self._values(piece)  # a specification stays a specification; what it formats is visited


def _writes_escapes():
    """Whether this interpreter's unparser writes a string inside a replacement field with its
    escapes: from 3.12 on. An earlier one writes the character itself, which every interpreter reads."""
    return sys.version_info >= (3, 12)


def _escape_in_field(node):
    """Whether a replacement field of the f-string ``node`` holds an expression that is written with
    a backslash (a string with a tab, a newline or another escaped character in it)."""
    return any(isinstance(value, ast.FormattedValue) and "\\" in ast.unparse(value.value) for value in node.values)


def _reuses_quote(text):
    """Whether the text of an f-string, as ``ast.unparse`` wrote it, holds its own quote unescaped
    inside (for a triple-quoted one, the three in a row): only a replacement field can, and only
    an interpreter from 3.12 on reads that."""
    quote = text[1:4] if text[1:4] in ("'''", '"""') else text[1:2]
    body, position = text[1 + len(quote):len(text) - len(quote)], 0
    while position < len(body):
        if body[position] == "\\":
            position += 2
        elif body.startswith(quote, position):
            return True
        else:
            position += 1
    return False


def _template(node):
    """An f-string as a template of ``str.format`` and the values it formats, in order: (text,
    [expressions]), or (None, None) where a format specification holds what a template cannot (a
    brace of its own, a value with a conversion or a specification of its own)."""
    parts, arguments = [], []
    for value in node.values:
        if not isinstance(value, ast.FormattedValue):
            parts.append(str(value.value).replace("{", "{{").replace("}", "}}"))
            continue
        arguments.append(value.value)
        field = "{" + ("!" + chr(value.conversion) if value.conversion != -1 else "")
        if value.format_spec is not None:
            field += ":"
            for piece in value.format_spec.values:
                if isinstance(piece, ast.FormattedValue):
                    if piece.conversion != -1 or piece.format_spec is not None:
                        return None, None
                    arguments.append(piece.value)
                    field += "{}"
                elif "{" in str(piece.value) or "}" in str(piece.value):
                    return None, None
                else:
                    field += str(piece.value)
        parts.append(field + "}")
    return "".join(parts), arguments


def export(root, commit, snapshot, tree, deadline, rewrite=None, files=(), usable=None, prepared=None, without=(), lend=True):
    """Export ``commit`` of the repository at ``root`` into the new directory ``tree`` and make it a
    repository of its own, with one clean commit and what a build left in the checkout (_lend_built:
    its native binaries, its links to directories of the tree, and of ``prepared``, a baseline's
    record of what the owner's preparation left beside the source, what the checkout still holds;
    but nothing at a path of ``without``, for the knockout of what a preparation built: withheld):
    what a check is run in when it is not run in the checkout itself (a knockout, an arm of a
    performance measurement). None when the export stands, else why it does not:

    - ``symlink_escapes_export``: a check could write through a link, outside the export;
    - ``frozen_tree_mismatch``: a monitored file is not what ``snapshot`` recorded (None: not asked),
      also as a checkout of the commit writes it (_as_checked_out);
    - what ``usable(tree)`` says, when it says something (the caller's own condition);
    - ``symlinked_source``: one of ``files`` is a link, and writing would follow it out;
    - what ``rewrite(tree, modules)`` says: it is given the parsed Python files among ``files``
      ({name: module}; a file that is not named ``.py`` is of another language and is not parsed:
      ``rewrite`` reads its text itself, or leaves it) and writes what the export shall hold in
      their place, before the commit, so that the commit holds the tree as the checks find it.

    ``deadline`` is on the monotonic clock. A git command that runs out of it raises
    subprocess.TimeoutExpired (ConversionExhausted where Git was converting files to the form a
    checkout has of them), and an export that cannot be written raises as writing does."""
    tree.mkdir()
    write_commit_tree(root, commit, tree, timeout=max(1.0, deadline - time.monotonic()), project_only=True)
    if _escapes(tree):
        return "symlink_escapes_export"
    if snapshot is not None:
        other = [name for name, entry in snapshot["files"].items()
                 if entry["kind"] in core.MONITORED_KINDS and _fingerprint(tree / name) != entry["sha256"]]
        if other and _as_checked_out(root, commit, snapshot, tree, other, deadline):
            return "frozen_tree_mismatch"
    reason = usable(tree) if usable is not None else None
    if reason is not None:
        return reason
    if any((tree / name).is_symlink() for name in files):
        return "symlinked_source"
    if rewrite is not None:
        # The Python files, parsed. A file of another language among them has no tree here: ``rewrite`` reads the
        # text of an ES module (es_knockout), and a file of a compiled language is changed by its build, not here.
        reason = rewrite(tree, {name: ast.parse((tree / name).read_bytes()) for name in files if name.endswith(".py")})
        if reason is not None:
            return reason
    commit_plain_tree(tree, timeout=max(1.0, deadline - time.monotonic()))
    if lend:  # not into a tree whose own build is to make everything that is built (performance_commands: a built claim)
        _lend_built(root, tree, prepared, without)  # after the commit: untracked in the export, as in the checkout
    return None


# Added to a slowed file. The first function of the leaf on a thread's stack marks the thread and
# takes the time; a function of the leaf that is called below it sees the mark and does nothing else.
# When the first one returns, the time the call took is spent again, FACTOR times, by working: a slower
# function uses the processor, it does not sleep. The mark is kept in one place for every file of the
# leaf (an attribute of the sys module), so functions of the leaf that call each other, in whatever
# file, are slowed once and not once for each.
#
# The time is the processor time of the thread (time.thread_time; the seconds that pass, on an
# interpreter without it): what the call computed, and not how long the machine kept the process
# from running. Counted in seconds that pass, a call that was held up for a tenth of a second on a
# busy machine worked for another tenth afterwards, and the slowed project's processor time differed
# from run to run by as much as the machine was busy. A function that only waits is then not slowed.
#
# Marking and timing take time themselves, on every outermost call. Unpaid, a workload that calls
# small functions of the leaf very often would be slowed many times over, and a benchmark would seem
# to notice a leaf it hardly runs. So what an outermost call costs is measured once in the process
# and counted as part of the slowdown already paid: a call owes FACTOR times its own time less that.
# The time added to a call is then FACTOR times what it took, or what the marking costs where that is
# more (outermost calls that take less than a microsecond). Each call stands for itself: what a short
# call paid too much is not taken off a later one. (It was, at first. A benchmark of very many very
# short calls then left a debt of seconds, and the functions measured after it in the same process
# were not slowed at all.) A call below the outermost one pays for looking at the mark, some tens of
# nanoseconds, which count as the leaf's own time.
#
# A generator's body runs between its yields, and what runs meanwhile outside it is its consumer's
# time. So a generator of the leaf takes the time from being entered or resumed to its next yield:
# it pays and takes its mark off before it yields (pause), and marks the thread again when it is
# resumed (resume), unless a function of the leaf is on the stack by then. What it delegates to with
# ``yield from`` runs while it is paused: a generator of the leaf times itself.
#
# A process forked while a function of the leaf is on the stack starts with a copy of the mark, and
# would take every function of the leaf for one that is called below another: a leaf that hands
# its work to forked workers would not be slowed at all. The mark is taken off in the child.
_SLOW = """import os as _nanolize_os
import sys as _nanolize_sys
import threading as _nanolize_threading
import time as _nanolize_time


class _NanolizeSlowState(_nanolize_threading.local):
    active = False


_nanolize_slow_state = _nanolize_sys.__dict__.setdefault("_nanolize_slow_state", _NanolizeSlowState())
_nanolize_clock = getattr(_nanolize_time, "thread_time", None) or _nanolize_time.perf_counter


def _nanolize_slow_exit(started):
    now = _nanolize_clock()
    _nanolize_slow_state.active = False
    cost = _nanolize_sys.__dict__.get("_nanolize_slow_cost")
    if cost is None:  # while the cost itself is measured: nothing is spent again
        return
    until = now + FACTOR * (now - started) - cost
    while _nanolize_clock() < until:
        pass


def _nanolize_slow_pause(token, value):
    if token[0] is not None:
        started, token[0] = token[0], None
        _nanolize_slow_exit(started)
    return value


def _nanolize_slow_resume(token, sent):
    if not _nanolize_slow_state.active:
        _nanolize_slow_state.active = True
        token[0] = _nanolize_clock()
    return sent


def _nanolize_slow_measured():
    def plain():
        pass

    def marked():
        _nanolize_started = None
        if not _nanolize_slow_state.active:
            _nanolize_slow_state.active = True
            _nanolize_started = _nanolize_clock()
        try:
            pass
        finally:
            if _nanolize_started is not None:
                _nanolize_slow_exit(_nanolize_started)

    def took(function):
        best = None
        for _ in range(5):
            started = _nanolize_clock()
            for _ in range(2000):
                function()
            seconds = (_nanolize_clock() - started) / 2000
            best = seconds if best is None or seconds < best else best
        return best

    return max(0.0, took(marked) - took(plain))


def _nanolize_slow_forked():
    _nanolize_slow_state.active = False


if "_nanolize_slow_cost" not in _nanolize_sys.__dict__:
    _nanolize_sys.__dict__["_nanolize_slow_cost"] = None  # while it is measured: nothing is taken off
    _nanolize_sys.__dict__["_nanolize_slow_cost"] = _nanolize_slow_measured()
    if hasattr(_nanolize_os, "register_at_fork"):
        _nanolize_os.register_at_fork(after_in_child=_nanolize_slow_forked)
"""


class _Slowdown(ast.NodeTransformer):
    """Keep every function as written and make the time spent in the leaf's functions longer.

    Each plain function keeps its body, wrapped: the processor time the thread uses from entering
    the outermost function of the leaf on its stack to leaving it, callees included, is used again
    ``factor`` times before the function returns (_SLOW, added to the file). So the time a workload
    computes inside the leaf is multiplied by ``1 + factor``, whatever the number of calls, and what
    it spends elsewhere, or waiting, is not.

    A generator is slowed for the time its own body runs, from being entered or resumed to its
    next yield, and not for what its consumer does between two of its items (_Pauses).

    Left as they are: ``async`` functions (their body runs across suspensions that are the event
    loop's), and what a module runs at its top level or in a class body. ``bodies`` counts the
    wrapped functions: with none, the leaf has nothing that can be slowed. Docstrings stay first,
    and so do ``__future__`` imports.
    """

    def __init__(self, factor=1.0):
        self.factor, self.bodies, self.only = factor, 0, None

    def slow(self, module, only=None):
        """``module`` slowed, with the helper its functions call when it has any. ``only`` (ids of
        functions of the module, _named_functions): the functions that are slowed, where the
        others are not the leaf's (a file it shares); None: every one."""
        before, self.only = self.bodies, only
        self.visit(module)
        self.only = None
        if self.bodies > before:
            start = next((index for index, node in enumerate(module.body) if not (
                index == 0 and _docstring(node) or isinstance(node, ast.ImportFrom) and node.module == "__future__")),
                len(module.body))
            module.body[start:start] = ast.parse(_SLOW.replace("FACTOR", repr(float(self.factor)))).body
        return ast.fix_missing_locations(module)

    def visit_FunctionDef(self, node):
        if self.only is not None and id(node) not in self.only:
            return node  # not the leaf's: as it is written, with what it defines
        only, self.only = self.only, None
        self.generic_visit(node)  # the functions it defines are slowed as well
        self.only = only
        self.bodies += 1
        first = 1 if _docstring(node.body[0]) else 0
        body = node.body[first:] or [ast.Pass()]
        if _yields(node):
            body = [_Pauses().visit(statement) for statement in body]
        wrapped = ast.parse(_GENERATOR if _yields(node) else _WRAPPED).body
        wrapped[-1].body = body
        node.body[first:] = wrapped
        return node

    def visit_AsyncFunctionDef(self, node):
        if self.only is not None and id(node) not in self.only:
            return node
        only, self.only = self.only, None
        self.generic_visit(node)  # a plain function it defines is still one
        self.only = only
        return node


# What a slowed function's body becomes; the body itself goes where the ``pass`` is.
_WRAPPED = """_nanolize_started = None
if not _nanolize_slow_state.active:
    _nanolize_slow_state.active = True
    _nanolize_started = _nanolize_clock()
try:
    pass
finally:
    if _nanolize_started is not None:
        _nanolize_slow_exit(_nanolize_started)
"""


# What a slowed generator's body becomes: the time is kept where its yields can reach it.
_GENERATOR = """_nanolize_token = [None]
if not _nanolize_slow_state.active:
    _nanolize_slow_state.active = True
    _nanolize_token[0] = _nanolize_clock()
try:
    pass
finally:
    if _nanolize_token[0] is not None:
        _nanolize_slow_exit(_nanolize_token[0])
"""


class _Pauses(ast.NodeTransformer):
    """The yields of one generator's own body, each made to pause the generator's time before it
    yields and to take it up again when the generator is resumed. What is yielded is computed
    before the pause, and what is sent in comes back as the yield's value. A function, a lambda
    and a class the generator defines keep their own yields."""

    def visit_FunctionDef(self, node):
        return node

    visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = visit_FunctionDef

    @staticmethod
    def _call(name, argument):
        return ast.Call(func=ast.Name(id=name, ctx=ast.Load()),
                        args=[ast.Name(id="_nanolize_token", ctx=ast.Load()), argument], keywords=[])

    def visit_Yield(self, node):
        self.generic_visit(node)
        return self._call("_nanolize_slow_resume", ast.Yield(value=self._call(
            "_nanolize_slow_pause", node.value or ast.Constant(None))))

    def visit_YieldFrom(self, node):
        self.generic_visit(node)
        return self._call("_nanolize_slow_resume", ast.YieldFrom(value=self._call("_nanolize_slow_pause", node.value)))


def _yields(function):
    """Whether ``function`` is a generator: a ``yield`` in its own body, not in a function it defines."""
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def _outcome(status, observed, previous, knocked, source=(), unbuilt=False, argv=None, hooked=False):
    """What one run in an export says of a check: the control's outcome for an export in which nothing
    is knocked out, else the knockout's. ``unbuilt``: the export was not lent what a preparation built
    (_tree_runs' ``without``), which is a knockout too, and a failure there is a kill of that kind
    (WITHHELD) however the check failed: without the product it may not even import. ``hooked``: the
    functions of a built extension module raised in the run (_tree_runs' ``hook``), which is a knockout
    with no file rewritten; its failure is read as one under a knocked-out Python function.

    A check the compiled toolkit builds that got no program in a knocked export (its build failed,
    took too long, or had no toolchain: _no_program) ran no case, so it was not killed: an error with
    the reason of KNOCKED_BUILD, whatever status the result has (a failed build's is "failed", which
    would read as a kill here). In the control such a check did not reproduce, as any that fails there."""
    if (knocked or unbuilt) and _no_program(observed) is not None:
        return {"outcome": "error", "reason": KNOCKED_BUILD[_no_program(observed)]}
    if observed["status"] not in {"passed", "failed"} or status not in {"passed", "regressed"}:
        return {"outcome": "error", "reason": observed["status"] if status != "unverified" else "incomplete"}
    if not knocked and not unbuilt and not hooked:
        if status == "passed":
            return {"outcome": "control_passed"}
        detail = _last_line(observed)
        return {"outcome": "error", "reason": NOT_REPRODUCED, **({"detail": detail} if detail else {})}
    if status == "passed":
        return {"outcome": "survived"}
    killed = {"outcome": "killed",
              "kill_kind": WITHHELD if unbuilt else _kill_kind(observed, previous, knocked, source, argv)}
    if killed["kill_kind"] == "framework":  # what the runner ended on, for the owner (assess)
        detail = _line(_runner_failure(str(observed.get("stderr", "")) + "\n" + str(observed.get("stdout", ""))))
        killed.update({"detail": detail} if detail else {})
    if isinstance(previous.get("case_status"), dict) and isinstance(observed.get("case_status"), dict):
        # Which originally passing cases this leaf broke: per-case assignment evidence.
        killed["failed_cases"] = [case for case, value in previous["case_status"].items() if value == "passed"
                                  and observed["case_status"].get(case) != "passed"][:MAX_FAILED_CASES]
    if es_knockout.among(knocked) and isinstance(previous.get("case_status"), dict) and not observed.get("case_status"):
        # Said as that: the original's report held cases and this run's holds none, so no test was reached.
        killed["report"] = es_knockout.NO_CASES
    return killed


def _last_line(observed):
    """The last line a failed run printed, of its error stream or else of its output, bounded: what
    the owner needs to see why a check that passes on the original does not in an export."""
    return _line(str(observed.get("stderr") or "")) or _line(str(observed.get("stdout") or ""))


def _line(text):
    """The last nonblank line of ``text``, at most MAX_CONTROL_DETAIL characters; "" without one."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:MAX_CONTROL_DETAIL] if lines else ""


def _kill_kind(observed, previous, knocked, source=(), argv=None):
    """behavior, import, framework or unknown; never inferred from timing.

    A knocked module whose own top level fails cannot be imported at all, so then no
    failure shows behavior. Otherwise, with case reports, an originally passing case
    that now fails (not while importing) shows behavior; vanished cases do not. Without
    them, a run whose traceback ends in a knocked function's error while a module of the
    project (``source``) was being imported broke that import and shows none either: a
    program that only imports such a module measured no behavior of the leaf. A module that
    is not the project's (a test file whose top level runs the assertions) is the check itself.

    A failure of the test runner's own (pytest's INTERNALERROR) is told apart from all of these.
    Its traceback is read like any other for an import that failed. Cases that had failed by
    behavior before the runner broke still show behavior: the report holds them. Otherwise the
    runner broke before anything was measured: on the knockout itself (a hook of the project
    called a knocked function, so the session never ran its tests: import), or on something of
    its own (framework: no evidence about the test, and no sign that importing breaks).

    A check of a leaf with knocked ES modules (JavaScript, TypeScript: es_knockout) is read by its
    cases in the same way, whatever runner wrote the report: a case that passed and now failed is
    behavior, and a test file that no longer loads has lost its cases, which is an import failure.
    Where the run left no report of cases and no Python traceback, what it printed says the rest
    (es_knockout.kill_kind, with whether the check's command ``argv`` runs a plain program): never
    behavior unless it shows that a test case ran and failed, or the check is no test runner at all.
    For a knockout of Python files alone that is "unknown", as it was.
    """
    text = observed.get("stderr", "") + "\n" + observed.get("stdout", "")
    runner = _runner_failure(text)
    if _COLLECTION.search(text) or _imports_knocked(text + "\n" + runner, knocked):
        return "import"
    before, after = previous.get("case_status"), observed.get("case_status")
    if isinstance(before, dict) and isinstance(after, dict):
        importing = set(observed.get("module_failures", []))
        lost = [case for case, value in before.items() if value == "passed" and after.get(case) != "passed"]
        if any(after.get(case) in {"failed", "errors"} and case not in importing for case in lost):
            return "behavior"
        if runner:
            return "import" if KNOCKED in runner else "framework"
        return "import" if lost else "behavior" if observed["status"] == "passed" else "unknown"
    if _knocked_while_importing(text + "\n" + runner, source):
        return "import"
    if observed["status"] == "passed":
        return "behavior"  # a completed output comparison changed
    if runner:  # no case report says what ran before the runner broke
        return "import" if KNOCKED in runner else "framework"
    if _PYTHON_FRAME.search(text) or _PYTEST_FRAME.search(text):
        return "behavior"
    return es_knockout.kill_kind(text, isinstance(before, dict), es_knockout.plain_program(argv)) \
        if es_knockout.among(knocked) else "unknown"


def _project_import_failed(observed, source, own=()):
    """Whether the run ``observed`` failed while a module of the project was being imported (a
    traceback of it passes through the top level of a file of ``source``, the project's Python
    source files), other than one of ``own``. Asked of a check that failed in an export without
    what a preparation built: where the package itself imports a generated module or an extension,
    every check that imports the package fails there, a weak one and one of another capability
    alike, so the failure shows that the project needs the product and nothing of the leaf. Not
    so where the import that failed is the check's own (a test file that imports the built
    module is no file of the project), where a function of the project imports the product when
    it is called, or where the module that could not be imported is the leaf's own (``own``: a
    module of the leaf that only passes the built names on)."""
    text = str(observed.get("stderr", "")) + "\n" + str(observed.get("stdout", ""))
    others = [path for path in source if path not in own]
    return any(found == path or found.endswith("/" + path)
               for found in _module_frames(text + "\n" + _runner_failure(text)) for path in others)


def _runner_failure(text):
    """The traceback pytest printed for a failure of its own in ``text``, without the mark before
    each of its lines, so that it reads as a Python traceback; "" when there is none."""
    return "\n".join(line[len(_INTERNAL):].removeprefix(" ") for line in text.splitlines()
                     if line.startswith(_INTERNAL))


def _imports_knocked(text, knocked):
    """Whether a traceback shows a knocked file's top level failing while it was imported."""
    return any(found == path or found.endswith("/" + path) for found in _module_frames(text) for path in knocked)


def _knocked_while_importing(text, source):
    """Whether one Python traceback in ``text`` both ends in a knocked function's error and passes
    through the top level of a file of ``source`` being imported. Each traceback is read on its
    own, up to the line that names its error: a traceback a program logged for something else
    (an optional module it could not import) says nothing about the one that failed it."""
    for block in text.split("Traceback (most recent call last):")[1:]:
        lines = block.splitlines()
        end = next((index for index, line in enumerate(lines) if line and not line[0].isspace()), len(lines))
        if end < len(lines) and KNOCKED in lines[end] and any(
                found == path or found.endswith("/" + path)
                for found in _python_modules("\n".join(lines[:end])) for path in source):
            return True
    return False


def _module_frames(text):
    """Files whose top level a traceback in ``text`` shows initializing as an import.

    A Python traceback starts at the program's entry (a script, ``-c`` text, or the
    module runpy's ``_run_code`` runs), which is not an import; exec'd text (``<...>``)
    is no module file. pytest's frames start inside a test, so its ``<module>`` frames are
    imports, but for the program a test runs with runpy (_pytest_modules).
    """
    found = _pytest_modules(text)
    for block in text.split("Traceback (most recent call last):")[1:]:
        found |= _python_modules(block)
    return found


def _pytest_modules(text):
    """_module_frames for the frames pytest prints in its short format.

    A test that runs a program (``runpy.run_path(..., run_name="__main__")``, ``run_module``)
    has the program's top level below runpy's ``_run_code``: its entry, as in a Python
    traceback, and no import, so a failure there is one of a case that ran. It is told by the
    frame printed right before it, with nothing but that frame's source line between the two;
    every other ``<module>`` frame of a file is an import (a test that imports lazily, a module
    the program itself imports).
    """
    found, previous = set(), None
    for entry in _PYTEST_ENTRY.finditer(text):
        path, name = entry.groups()
        entered = (previous is not None and previous.group(2) == "_run_code"
                   and previous.group(1).replace("\\", "/").rsplit("/", 1)[-1] in ("<frozen runpy>", "runpy.py")
                   and all(line[:1].isspace() for line in text[previous.end():entry.start()].splitlines()))
        if name == "<module>" and not path.startswith("<") and not entered:
            found.add(path)
        previous = entry
    return found


def _python_modules(block):
    """_module_frames for the frames of one Python traceback."""
    frames = _PYTHON_FRAME.findall(block)
    return {path for (_, caller), (path, name) in zip(frames, frames[1:])
            if name == "<module>" and caller != "_run_code" and not path.startswith("<")}


class _Knockout(ast.NodeTransformer):
    """Keep modules, classes and signatures; every function raises.

    Guarded (``kept`` None): a function raises unless the top level of a module is running
    somewhere up the stack (_GUARD, added to the file). What a module runs of the leaf while it
    is imported or loaded (a decorator, a class it instantiates, a table it builds), in the
    knocked file or in any other, a test module included, however it is loaded, runs as written,
    so importing still works; called from a
    test, a program's entry or anything else that is no import, every function raises: the ones
    an import ran too, and the functions they defined. Docstrings stay (an import may read them).
    A check whose assertions run while a module is imported therefore measures nothing here.

    Plain (``kept``: ids of the functions that keep their bodies, see _runs_at_import): every
    other body is the raise alone. A check that survives it is recorded with the names kept
    (``kept``, at most MAX_KEPT, and ``kept_more``, how many more there are): a test that
    exercises only those could not fail.
    """

    def __init__(self, kept=None):
        self.kept, self.bodies, self.only = kept, 0, None

    def knock(self, module, only=None):
        """``module`` knocked out; guarded, with the guard its functions ask, when it has any.
        ``only`` (ids of functions of the module, _named_functions): the functions that are
        knocked out, where the others are not the leaf's (a file it shares); None: every one."""
        before, self.only = self.bodies, only
        self.visit(module)
        self.only = None
        if self.kept is None and self.bodies > before:
            # After the docstring and the __future__ imports, which must stay first.
            start = next((index for index, node in enumerate(module.body) if not (
                index == 0 and _docstring(node) or isinstance(node, ast.ImportFrom) and node.module == "__future__")),
                len(module.body))
            module.body[start:start] = ast.parse(_GUARD).body
        return module

    def visit_FunctionDef(self, node):
        if self.only is not None and id(node) not in self.only:
            return node  # not the leaf's: as it is written, with what it defines
        raising = ast.Raise(exc=ast.Call(func=ast.Name(id="NotImplementedError", ctx=ast.Load()),
                                         args=[ast.Constant(KNOCKED)], keywords=[]), cause=None)
        if self.kept is None:
            only, self.only = self.only, None
            self.generic_visit(node)  # the functions it defines are knocked out as well
            self.only = only
            self.bodies += 1
            asked = ast.UnaryOp(op=ast.Not(), operand=ast.Call(
                func=ast.Name(id="_nanolize_importing", ctx=ast.Load()), args=[], keywords=[]))
            node.body.insert(1 if _docstring(node.body[0]) else 0, ast.If(test=asked, body=[raising], orelse=[]))
        elif id(node) not in self.kept:
            self.bodies += 1
            node.body = [raising]
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def _docstring(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _runs_at_import(modules):
    """ids of the knocked modules' functions that run while they are imported, and all they call:
    what a plain knockout keeps (a guarded one needs no such reading, see _Knockout).

    Module and class bodies, decorators and defaults run at import (a ``__main__``
    guard does not), and so do the methods of a class they instantiate. A call
    reaches a function by its bare name, or a class's method as ``Class.method``.
    Knocking those out would only break importing, so they keep their bodies.
    """
    classes = {}
    for module in modules:
        for node in ast.walk(module):
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, []).extend(
                    item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)))
    methods = {id(method) for found in classes.values() for method in found}
    functions = {}
    for module in modules:
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(node) not in methods:
                functions.setdefault(node.name, []).append(node)

    def reach(expression):
        if isinstance(expression, ast.Name):
            return functions.get(expression.id, []) + classes.get(expression.id, [])
        if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
            return [method for method in classes.get(expression.value.id, []) if method.name == expression.attr]
        return []

    pending = [node for module in modules for expression in _import_calls(module) for node in reach(expression)]
    kept = set()
    while pending:
        node = pending.pop()
        if id(node) not in kept:
            kept.add(id(node))
            pending += [found for call in ast.walk(node) if isinstance(call, ast.Call) for found in reach(call.func)]
    return kept


def _import_calls(node):
    """Expressions called, or applied as decorators, while ``node`` runs at import."""
    decorators = getattr(node, "decorator_list", [])
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        parts = [*decorators, *node.args.defaults, *filter(None, node.args.kw_defaults)]
        return [*decorators, *(found for part in parts for found in _import_calls(part))]
    if isinstance(node, ast.If) and ast.unparse(node.test).replace("'", '"') == '__name__ == "__main__"':
        return [found for child in node.orelse for found in _import_calls(child)]
    return [*decorators, *([node.func] if isinstance(node, ast.Call) else []),
            *(found for child in ast.iter_child_nodes(node) for found in _import_calls(child))]


def _bound(root, check):
    """A check naming the checkout itself would observe it, not the export."""
    texts = [*check["argv"], check.get("stdin", ""), *check.get("env", {}).values(),
             *check.get("runtime", {}).get("allowed_roots", [])]
    return any(str(root) in text for text in texts)


def _lend_built(root, tree, prepared=None, without=()):
    """Copy into the export ``tree`` the native binaries the checkout ``root`` holds and its commit
    does not, each where the checkout has it: what a build left beside the source (an extension
    module, a library), which the original's checks ran with and a knockout does not change. And
    make there each link a build left in the checkout to a directory of the tree (a package's data
    directory linked to the directory of the checkout that holds the data), as a link to the
    export's own directory of that name: what a check reads through it is the export's, a
    knocked-out file included, never the checkout's.

    Both are found as the baseline's fingerprint finds them (baseline_guard._native: the binaries by
    name, outside environments and tool state, and a directory link where the fingerprint binds what
    it leads to: a directory of the tree that is measured where it is, reached with no other link on
    the way), and only regular files are read. Not lent: a directory link the fingerprint does not
    measure (out of the tree, through another link, into Git's own store) or whose directory the
    export does not hold as one; a binary or a link whose place in the export is taken or lies
    behind a link; an extension module Python would import instead of a source file beside it in the
    commit (a compiled copy of the module: the knockout rewrites the source, so the export keeps
    running the source); a binary that cannot be read or written; every binary when what is copied
    is more than MAX_BUILT_BYTES together (the links, which cost nothing, are made all the same);
    and anything at all when a part of the checkout cannot be walked. A check that needs what was
    not lent fails its control and is reported (NOT_REPRODUCED), as before any was lent.

    ``prepared``: what a baseline recorded of the entries the owner's preparation recipes left
    beside the source (baseline_guard._prepared: a module a build generated, a link to a file, a
    directory made for what a check writes), for the checkout that baseline observed or for a tree
    that was lent them from it. No name is guessed and the checkout is not walked for them: only
    what the record names is lent, each entry where the checkout has it. A file is copied, with its
    mode, while the checkout's is a regular file of the recorded size and digest: one that was
    written again since is none the baseline recorded. A directory is made, empty: what a check
    writes there is its output, and no other check's changed input (_directories). A link is made
    as a link to the export's own regular file of the recorded name, once everything else is lent
    (it may lead to a file that is lent itself). The same places are refused as above (taken, behind
    a link, out of the export, in Git's store), the files count toward MAX_BUILT_BYTES with the
    binaries, and a link to a file that no record names is not lent, as before. None, or a record
    of nothing: what an export was lent before there was such a record.

    ``without``: repository-relative paths at which nothing is lent, whatever would be (a native
    binary, a directory link, an entry of the record): what a preparation built from the files of
    the leaf this export knocks out (withheld). Only such an export names any.
    """
    from .baseline_guard import _native  # here: baseline_guard imports execution, which imports this module
    home, lent, copied, made, links, total = tree.resolve(), [], [], [], [], 0
    without = frozenset(without)

    def free(target):
        """Whether the export has nothing at ``target`` and no link on the way to it."""
        return not os.path.lexists(target) and target.parent.resolve() == target.parent

    def under(base, name):
        """A name of a record as a path below ``base``, or None for one that is none (it leaves the tree,
        or lies in Git's store: no baseline records such a name, and a record is read from a file)."""
        parts = Path(name).parts if isinstance(name, str) else ()
        return None if not parts or Path(name).is_absolute() or {"..", ".git"} & set(parts) else base.joinpath(*parts)

    try:
        found = _native(root)
    except OSError:
        return
    for name in sorted(found):
        if name in without:
            continue
        source, target = Path(root, name), home / name
        if found[name].get("kind") == "directory_link":
            links.append((target, home / found[name]["target"], os.path.isdir))
            continue
        module = target.name.split(".", 1)[0]
        try:
            compiled = target.name.lower().endswith((".so", ".pyd")) and (
                (target.parent / (module + ".py")).exists() or (target.parent / module / "__init__.py").exists())
            if compiled or source.is_symlink() or not source.is_file() or not free(target):
                continue
            lent.append((source, target))
            total += source.stat().st_size
        except OSError:
            continue
    checkout = Path(os.path.realpath(root))
    for entry in prepared or ():
        try:
            kind, target = entry["kind"], under(home, entry["path"])
            if target is None or entry["path"] in without:
                continue
            if kind == "file":
                # The checkout's own file: a regular one, reached through no link (what lies behind a link
                # is not the checkout's), of the size the baseline recorded. Its bytes are compared when it
                # is read, below.
                source = under(checkout, entry["path"])
                if (source.is_symlink() or not source.is_file() or os.path.realpath(source) != str(source)
                        or source.stat().st_size != entry["bytes"] or not free(target)):
                    continue
                copied.append((source, target, entry["sha256"]))
                total += entry["bytes"]
            elif kind == "directory":
                made.append(target)
            elif kind == "link" and under(home, entry["target"]) is not None:
                links.append((target, under(home, entry["target"]), os.path.isfile))
        except (OSError, KeyError, TypeError, RuntimeError):  # RuntimeError: a loop of links on the way
            continue
    if total > MAX_BUILT_BYTES:
        lent, copied = [], []
    for source, target in lent:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        except OSError:  # unreadable, or its place cannot be made: the export goes without it
            with contextlib.suppress(OSError):
                target.unlink()
    for source, target, digest in copied:
        try:
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                continue  # other bytes than the baseline recorded: what wrote them was no preparation it knew
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            shutil.copymode(source, target)
        except OSError:
            with contextlib.suppress(OSError):
                target.unlink()
    for target in made:
        with contextlib.suppress(OSError):
            if free(target):
                target.mkdir(parents=True)
    # After everything that is copied: a directory that holds nothing but what a build left is in the export
    # once that is, and so is a file a link leads to.
    for target, leads, kind in links:
        try:
            # What the link leads to as the export holds it: itself, no link on the way to it (the commit may hold
            # one where the checkout has a directory now), so that the link made here leads nowhere else.
            if not free(target) or os.path.realpath(leads) != str(leads) or not kind(leads):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # By a relative text: a tree that is lent so is copied too (the one test designers get their
            # workspaces from, execution's design), and a copy's link must lead into the copy.
            os.symlink(os.path.relpath(leads, target.parent), target)
        except OSError:
            continue


MAX_CONVERTED_BYTES = 32 * 1024 * 1024  # of one file that Git converts for an export (_as_checked_out); a larger one stays as stored


class ConversionExhausted(subprocess.TimeoutExpired):
    """The files of an export could not be given the form a checkout has of them before the export's
    deadline (_as_checked_out). A timeout, as a Git command of an export that runs out of time is one:
    who makes the export records that it was not made in time, with ``said`` for why."""

    def __init__(self, files):
        super().__init__("git cat-file --batch --filters", 0)  # the words of the command; Git itself is run by repository.run_git
        self.said = ("The time for this export ran out while Git converted %d of the original's files to the form "
                     "a checkout has of them (the repository's attributes give them other line endings or another "
                     "encoding than the commit stores)." % files)


def _as_checked_out(root, commit, snapshot, tree, names, deadline):
    """Give the files ``names`` of the export ``tree`` the bytes a checkout of ``commit`` has of them,
    where those are the bytes ``snapshot`` froze; returns the names that are still not what was frozen.

    A commit stores a file as Git normalised it, and a checkout writes it as the repository's
    attributes and settings say (``text``, ``eol``, ``working-tree-encoding``, ``ident``,
    core.autocrlf). A file under ``*.cmd text eol=crlf`` has other bytes in the checkout that was
    frozen than in the commit, and nobody changed it: an export of the commit's bytes was no
    export of the frozen tree, and no knockout could be made in such a repository. Git converts
    the commit's file itself, with the repository's own attributes and settings (cat-file
    --filters), and what it gives is written into the export only where it is byte for byte what
    was frozen: the checks of the export then read what they read on the original.

    Nothing else passes. A file that is not what a checkout of the commit holds (changed since,
    by a step or by hand) stays a mismatch. So does a file with a filter driver (``filter=lfs``):
    what a checkout holds of it was written by a program that the repository's configuration
    names, and no such program is run here. And so does a link, and a file of more than
    MAX_CONVERTED_BYTES.

    The files are converted by one Git process for as many as BATCH_BYTES hold (cat-file --batch
    --filters), whatever their number: a repository that has every text file written with CRLF
    has thousands of them, in every export. In that mode Git states the stored size of a file
    and writes the converted one, so where a file ends is told by a name that Git answers as
    missing, asked after each file and made anew for every call. A path that mode cannot name (a
    line break in it, a blank at its start) is converted by a call of its own. No Git command
    is started after ``deadline`` (monotonic) or runs past it: ConversionExhausted, a timeout."""
    import secrets

    from .repository import BATCH_BYTES

    def git(*args, data=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ConversionExhausted(len(names))
        try:
            return run_git(Path(root), *args, timeout=remaining, input=data)
        except subprocess.TimeoutExpired:
            raise ConversionExhausted(len(names)) from None

    sizes = {name: (tree / name).stat().st_size for name in names
             if "\x00" not in name and (tree / name).is_file() and not (tree / name).is_symlink()}
    files = [name for name in names if sizes.get(name, MAX_CONVERTED_BYTES + 1) <= MAX_CONVERTED_BYTES]
    if not files:
        return list(names)
    asked = git("check-attr", "--stdin", "-z", "filter", data=b"".join(os.fsencode(name) + b"\0" for name in files))
    listed = git("ls-tree", "-r", "-z", commit) if asked.returncode == 0 else asked
    if listed.returncode:
        return list(names)
    fields = asked.stdout.split(b"\0")
    driven = {os.fsdecode(fields[index]) for index in range(0, len(fields) - 2, 3)
              if fields[index + 2] not in (b"unspecified", b"unset", b"set")}
    stored = {}
    for entry in listed.stdout.split(b"\0"):
        meta, _, name = entry.partition(b"\t")
        if name and meta.split()[1] == b"blob" and meta.split()[0] != b"120000":
            stored[os.fsdecode(name)] = meta.split()[2]
    wanted = [name for name in files if name not in driven and name in stored]
    prefix = git("rev-parse", "--show-prefix").stdout.removesuffix(b"\n") if wanted else b""
    project_prefix = os.fsdecode(prefix)
    converted, batch, held = {}, [], 0

    def flush():
        # Each file's answer is followed by the answer to a name that is no object: "<name> missing".
        ending = b"nanolize-end-" + secrets.token_hex(16).encode()
        result = git("cat-file", "--batch", "--filters", data=b"".join(
            stored[name] + b" " + prefix + os.fsencode(name) + b"\n" + ending + b"\n" for name in batch))
        answers = result.stdout.split(b"\n" + ending + b" missing\n")[:-1]  # after the last ending: nothing, or what a failure left
        for name, answer in zip(batch, answers):
            header, line, content = answer.partition(b"\n")
            if line and header.split()[:2] == [stored[name], b"blob"]:
                converted[name] = content

    for name in wanted:
        path = project_prefix + name
        if "\n" in path or path[:1].isspace():
            result = git("cat-file", "--filters", f"{commit}:{path}")
            if result.returncode == 0:
                converted[name] = result.stdout
            continue
        if batch and held + sizes[name] > BATCH_BYTES:
            flush()
            batch, held = [], 0
        batch.append(name)
        held += sizes[name]
    if batch:
        flush()
    left = []
    for name in names:
        if name in converted and fingerprint(converted[name]) == snapshot["files"][name]["sha256"]:
            (tree / name).write_bytes(converted.pop(name))  # the file's mode stays what the commit gave it
        else:
            left.append(name)
    return left


def _escapes(tree):
    """Whether a symlink in the export resolves outside it."""
    base = os.path.realpath(tree)
    for directory, dirs, names in os.walk(tree):
        for name in dirs + names:
            path = os.path.join(directory, name)
            if os.path.islink(path) and os.path.commonpath([base, os.path.realpath(path)]) != base:
                return True
    return False


def _fingerprint(path):
    """The snapshot's fingerprint of ``path``; None when absent."""
    link = os.readlink(path) if path.is_symlink() else None
    if link is None and not path.is_file():
        return None
    # A link to a directory has no bytes: its text is all the snapshot binds (collect_snapshot).
    return fingerprint(path.read_bytes() if path.is_file() else b"", link)


def _altered(tree, before, directories):
    """Whether the checks of an export changed what its other checks read. That is so when a
    monitored file the export held before they ran (``before``: _signature) is gone or has other
    bytes, when a directory it had (``directories``: _directories) is one no longer, or when a new
    monitored file stands in such a directory: there a test runner, an import or a reader of
    settings finds it (a conftest.py, a module beside the others, a pytest.ini), so a later check
    may have run on it, and a check that needs it fails in an export where its maker did not run.

    A new file in a directory the checks made themselves is their output and is not asked about,
    and neither is one in a directory the export was lent empty for what checks write (_directories).
    The export is enumerated without Git, so no ignore rule tells output from input there, and the
    scripts and style sheets a documentation build writes below its sources (docs/_build) were
    taken for changed inputs, which voided every pair of the batch. The job's own tree is held to
    its snapshot, where such a directory is ignored (verification._capture_issues)."""
    if any(_fingerprint(Path(tree, name)) != held for name, held in before.items()):
        return True
    if any(Path(tree, name).is_symlink() or not Path(tree, name).is_dir() for name in directories):
        return True
    return any(name not in before and os.path.dirname(name) in directories for name in _signature(tree))


def _directories(tree):
    """The directories of an export that _signature looks into, by their paths in it ("" is the
    export itself), but one that holds nothing: no file and no link, in it or below it, and no
    directory that is not looked into. No commit makes such a directory. An export has one where it
    was lent a directory that the owner's preparation made for what checks write (_lend_built), and
    what a check writes there is its output, as in a directory the check made itself: an export
    without the directory would have had the check make it, or fail for want of it. Held like the
    others, it made a source file a check wrote there a changed input (_altered), which voided
    every other check of the export."""
    found, filled = set(), {""}
    for directory, dirs, names in os.walk(tree):
        relative = os.path.relpath(directory, tree)
        relative = "" if relative == os.curdir else relative.replace(os.sep, "/")
        found.add(relative)
        if names or any(is_skipped_dir(name) or os.path.islink(os.path.join(directory, name)) for name in dirs):
            while relative not in filled:  # it holds something, and so does every directory above it
                filled.add(relative)
                relative = os.path.dirname(relative)
        dirs[:] = [name for name in dirs if not is_skipped_dir(name)]
    return found & filled


def _signature(tree):
    """Monitored files of an export, enumerated without Git (so no ignore rules apply)."""
    found = {}
    for directory, dirs, names in os.walk(tree):
        dirs[:] = [name for name in dirs if not is_skipped_dir(name)]
        for name in names:
            relative = Path(directory, name).relative_to(tree).as_posix()
            if classify(relative) in core.MONITORED_KINDS:
                found[relative] = _fingerprint(Path(directory, name))
    return found
