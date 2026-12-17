# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small trial of a job's checks before its review is submitted.

A job learns late what its test environment and its scheduler cannot do: that the code of a
selected capability does not import (in one run 6 of 8 features got no valid test for it), that a
check fails on the original for a module that is not there, that a partition of GPU nodes refuses
every batch that asks for no GPU (one job was cancelled and submitted again for that), that the
default batch is too small for a check (a GPU check that nearly ran out of 32 GB and took three
times its time). The host of one run found three such failures by hand, in 25 runs of its own.

The trial is that, by rule and bounded, as a mode of the tool that captures a baseline before any
job (capability_verification.capture_capability_baseline; mcp_server passes ``trial``). It samples:

- one import probe for each selected capability that has Python files: its modules are imported
  by the interpreter of the capability's checks, with their environment and with the runtime audit
  on, so a module that only imports from outside the tree is found as well;
- one retained check for each selected capability (a check that covers several counts for each);
- one retained check for each number of GPUs that checks of the selection declare and no check
  sampled so far does (MAX_GPU_SAMPLED of them at most), so that a batch that asks the scheduler
  for GPUs is sent before any job sends one;
- the owner's delivery checks, installation checks and preparation recipes.

Everything runs on a private copy of the original, never in the checkout. The recipes run first,
on this machine, where a job's worker runs them (check_executor: "the owner's preparation recipes
run where the worker runs"); the probes, the checks and the delivery checks then run where the job
will run its checks, on a compute node or here (check_executor.detect decides, by the job's own
setting); the installation checks run last, here, as a job runs them. On nodes they go as a job
sends its checks, by need: the items that declare no GPU as one batch, and those that declare
some as a batch for each number, which the executor sends where and how it sends the job's (the
partition for such batches, the form of the request, the least it asks for). What became of
those batches is the trial's answer about the route of a GPU batch (``gpu_route``): accepted,
refused in the scheduler's own words, or not started within the trial's wait. An item of a batch
that was refused or did not start is not tried, never failed, and says that it went that way
(``route``), so a request the site does not take is told from a queue that is busy.

And everything runs as a job's worker runs it, not as the server that was asked for the trial
(_as_job): from a worker's environment, which has none of what the host's shell exported (a
library path, an import path, a token), with the scheduler's commands given what a worker's are
given, and with what a job keeps from its checks out of their sight (the review's state, the
original checkout). A check that passes only by one of those passes here and fails in the job,
which is the failure a trial is made to find.

Two limits, each the owner's: the trial waits ``queue_seconds`` for a node in all, and its items
run ``run_seconds`` in all. Nothing that was cut short is a failure: an item that did not run, or
ran into the trial's limit and not its own, is ``not_tried`` with the reason, and a trial that
reached no node says so and returns. A trial never stops a submission.

Where the job's checks declare GPUs and its owner asks for none for every batch, the job's other
batches (the trials of designed tests, the probe) ask the scheduler for no GPU. Whether the
partition takes such a batch is asked once here, by an empty one (``gpu_less_batch``).

Each item says how it ended, how long it took, the largest resident set of one of its processes
(``peak_rss_mb``: a check that runs several processes at once uses more than that), and the last
lines it printed. Those lines, the reasons of skipped cases and the names of modules are what the
project printed: data for the caller, kept in the private record of the trial
(``<state>/jobs/trials/<id>/trial.json``), which no session of a job can read.

A trial waits for a node and then runs, for up to its two limits together: longer than a client
waits for one tool call (one host's client gave up after 300 seconds, three times, and could not
know whether calling again would send a second batch). So the tool that is asked for a trial
(call) does not run it: a detached worker does (_work), as a test environment's installation has
one, and the call waits ``wait_seconds`` for it and then answers that the trial runs, with its id.
The same call with that id (``trial_id``) reads on and sends nothing. ``run`` is the trial itself,
for a caller that waits for all of it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

QUEUE_SECONDS = 600  # the most a trial waits for a compute node, in all
RUN_SECONDS = 900  # the most a trial's items run, in all
LIMITS = {"queue_seconds": (10, 3600), "run_seconds": (30, 3600)}
WAIT_SECONDS = 100  # what a call waits for its trial before it answers that the trial still runs (call)
MAX_WAIT = 3600  # the longest wait a call may name; 0 waits until the trial has ended
# Of a call, not of the trial it asks for: how long it waits, and the trial it reads on.
CALL_SETTINGS = ("wait_seconds", "trial_id")
SETTINGS = {"state_root", "check_executor", "prepare_checks", "candidate_checks", "installation_checks",
            "installation_python", "python", *LIMITS, *CALL_SETTINGS}
DIRECTORY, RECORD = "trials", "trial.json"  # under a controller's state directory: one folder for each trial
# In a trial's folder while a worker runs it (call): what the worker was asked, what it has done so far, what
# it printed. And beside the folders, the lock under which a trial is claimed and a lost one is closed.
REQUEST, STATE, LOG, CLAIM = "request.json", "state.json", "worker.log", ".claim"
LAUNCH_SECONDS = 30  # a claimed trial whose worker has not put its name on the state by then is lost
LOCK_SECONDS = 30  # the most a caller waits for the lock, which is held for a few file operations
ELSEWHERE_SECONDS = 600  # past a trial's two limits, before a reader on another machine calls it lost
POLL_SECONDS = 0.2
_ID = re.compile(r"[0-9a-f]{32}\Z")
GPU_LESS_WAIT = 60  # seconds the empty batch without a GPU may wait: the scheduler's answer is what is asked for
PROBE_TIMEOUT = 120  # seconds one import probe may take
MAX_MODULES = 20  # modules one import probe of a candidate's carried modules imports (carried_imports)
PROBE_MODULES = 200  # modules the import probe of one capability imports in a trial; those beyond are said to be left out
MAX_SAMPLED = 60  # import probes and retained checks of one trial; capabilities beyond them are not tried
MAX_GPU_SAMPLED = 3  # checks sampled beside those, one for each number of GPUs no sampled check declares (sample)
GPU_ROUTE = "gpu"  # an item's ``route``: it went, or would have gone, in a batch that asks the scheduler for GPUs
MIN_ITEM_SECONDS = 5  # an item is not started with less of the trial's time left
RUNNER_MARGIN = 60  # seconds the process that runs an item may take beside the item
TAIL_LINES, TAIL_LINE = 12, 240  # what an item keeps of its output
MAX_LISTED = 20  # names a summary lists of each kind; it counts the rest
MAX_TRIALS = 200  # records looked at for the latest trial of a commit
MARK = "NANOLIZE-TRIAL-IMPORTS "
REST = "+rest"  # after a probe's name: the item of the capability's modules beyond PROBE_MODULES (no capability id holds a "+")
# A sampled check that is run a second time, in the reduced tree (the original without what the selection removes:
# _reduced): its ``kind``, and how much of what it printed there is kept until it is read for what it names as
# missing (scope_baseline.missing). The trial's ``scope`` holds these runs, never its ``items``.
SCOPE, SCOPE_OUTPUT = "scope_check", 60_000
CHANGED_TREE = "recipe_changed_the_tree"  # why a reduced tree is not prepared although its recipes passed (the freeze's reason)
# What an import probe takes of the check it imports as: that check's environment, and where and with what it runs.
# Not its ``gpus``: importing a module needs no device, and a probe that waits for one finds nothing where there is none.
PROBE_AS = ("env", "env_allowlist", "sandbox", "network", "assets", "caches")
# Why an item was not tried.
TIME_ENDED = "trial_time_ended"  # the trial's run time was over before it ran, or ended it
UNSTEADY = "unstable_baseline_output"  # an output check printed something else in two runs on the original (a job's word for it)
NOT_REPEATED = "original_not_run_again"  # the second run on the original, which says whether its output is steady, was not made
NO_NODE = "no_node"  # the batch it was in reached no node (the item says what the scheduler did)
EARLIER_FAILED = "earlier_step_failed"  # a recipe or an installation step before it did not pass
NEEDS_GPU = "needs_gpu_here"  # it declares GPUs and would run on this machine, which has none
JOB_FILE = "names_job_file"  # it names a file of the job ({job_dir} and the like), which no trial has
NO_INTERPRETER = "no_interpreter"  # no check of the capability starts a Python interpreter the probe could use
NO_MODULE = "no_importable_module"  # none of the capability's files is a module its checks can import
NOT_SAMPLED = "not_sampled"  # more capabilities than a trial samples, or more modules than one probe imports
NO_CASE = "no_case_ran"  # it ended as a pass, and its report says that no case ran: each was skipped (the item says why)
# Also what the steps of an installation say whose environment could not be made. Their ``message`` then says why,
# but in one case: a creation that ended as a pass and left no interpreter (a setting that names a program which
# exits with 0). The installation's record holds no reason for that, so those steps say this code alone.
RUNNER_FAILED = "trial_runner_failed"  # the process that runs an item ended without its result
NOT_NEEDED = "not_needed"  # it is run only where an item before it did not pass (``_unless``), and that item passed
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_PROBE = (
    "import importlib, json, sys\n"
    "found = []\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "        found.append({'module': name, 'imported': True})\n"
    "    except BaseException as error:\n"
    "        found.append({'module': name, 'imported': False, 'error': type(error).__name__,\n"
    "                      'missing': getattr(error, 'name', None) if isinstance(error, ImportError) else None,\n"
    "                      'message': str(error)[:200]})\n"
    "print(" + repr(MARK) + " + json.dumps(found))\n"
    "sys.exit(0 if all(item['imported'] for item in found) else 1)\n")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _client():
    """The scheduler's commands as a job's worker starts them: with the environment this context's
    children inherit, which a trial makes a worker's (_as_job), never this process's own. A client
    can work in the one and not in the other (the server's shell exports a library path or an
    account that the owner's ``client_environment`` does not name), so the start of a review asks
    the scheduler the same way (check_executor.preflight). A test's scheduler stays in the
    scheduler's place."""
    from . import check_executor, runtime_guard
    environment = dict(runtime_guard.inherited())
    return lambda argv: (check_executor._command(argv) if check_executor._command is not check_executor._REAL_COMMAND
                         else check_executor._REAL_COMMAND(argv, environment))


def _executor(config):
    """The executor that sends the trial's batches (a test puts its scheduler here)."""
    from .check_executor import SlurmExecutor
    return SlurmExecutor(config, command=_client())


# ---- what is sampled ---------------------------------------------------------------------------------

def _python(check):
    """The interpreter a check starts, when its command starts one; None otherwise."""
    from .runtime_guard import PYTHON_NAME
    first = check["argv"][0]
    return first if PYTHON_NAME.fullmatch(re.sub(r"(?i)\.exe$", "", Path(first).name)) else None


def _import_roots(check):
    """The directories of the tree a check imports from, as paths relative to it: what its
    PYTHONPATH names inside the tree, the longest first, and the tree itself."""
    named = [entry.strip("/") for entry in str((check.get("env") or {}).get("PYTHONPATH") or "").split(os.pathsep)
             if entry and not os.path.isabs(entry) and ".." not in Path(entry).parts]
    return sorted({entry for entry in named if entry not in ("", ".")}, key=len, reverse=True) + [""]


def module_of(path, roots, tree):
    """The dotted name ``path`` (a file of the tree) is imported by from one of ``roots``, or None
    where it is no module: not a Python file, a name no import can spell, a file that only runs
    (``__main__``, setup.py, conftest.py), or one in a directory that is no package below every
    root. A file directly in a root is a module of its own."""
    parts = Path(path).parts
    if not parts or not parts[-1].endswith(".py") or parts[-1] in ("__main__.py", "setup.py", "conftest.py"):
        return None
    for root in roots:
        below = parts[len(Path(root).parts):] if root else parts
        if root and parts[:len(Path(root).parts)] != Path(root).parts or not below:
            continue
        names = [*below[:-1], below[-1][:-3]]
        if not all(name.isidentifier() for name in names):
            continue
        base = Path(tree, root) if root else Path(tree)
        if all((base.joinpath(*below[:depth]) / "__init__.py").is_file() for depth in range(1, len(below))):
            return ".".join(names[:-1] if names[-1] == "__init__" else names)
    return None


def sample(plan, tree, python=None):
    """What a trial of ``plan`` runs where the job's checks run, by rule: for each selected
    capability, in the plan's order, an import probe of its modules (as checks, each named
    ``trial-import-<capability>``) and its first retained check, unless a check sampled before
    covers the capability; then, for each number of GPUs that retained checks declare and none
    of those does, the retained check with the shortest declared time that declares it
    (MAX_GPU_SAMPLED at most). Returns the checks to run and the items that are known not to be
    tried (a capability without a module its checks can import, one without an interpreter,
    capabilities beyond MAX_SAMPLED, the modules of a capability beyond PROBE_MODULES, a number
    of GPUs beyond MAX_GPU_SAMPLED). ``python``: the interpreter of a probe whose capability has
    no check that starts one.

    A check is sampled as a capture of the plan runs it (capability_verification._all_checks), not
    as the plan lists it: with the directories the manifest declares for all its checks (its
    ``assets`` and ``caches``). Without them a check that reads an asset under a temporary
    directory, or writes its cache, fails in a trial and nowhere else. A probe takes them too,
    with whatever else says where the capability's check runs (PROBE_AS). Whose side of a cache
    directory they write is said where they are run (run: check_sandbox.sided)."""
    from . import capability_verification, verification
    kept = set(plan["selection"]["kept"])
    runs = {check["name"]: check for check in capability_verification._all_checks(plan)}
    retained = [{**runs[check["name"]], "capabilities": list(check.get("capabilities") or [])}
                for check in plan["checks"]["retained"] if check["name"] in runs]
    # How a capability without a check of its own imports: as the plan's other checks do (the first that starts an
    # interpreter, else the first). Such capabilities are the ones tests will be designed for, and under a ``src``
    # layout nothing of them is a module from the tree's top: without this their probe was never tried.
    other = next((check for check in retained if _python(check)), retained[0] if retained else None)
    fallback = python or (_python(other) if other else None)
    probes, chosen, untried, covered = [], [], [], set()
    for node in plan["capabilities"]:
        capability = node["id"]
        if capability not in kept:
            continue
        own = [check for check in retained if capability in check["capabilities"]]
        files = [name for name in node.get("files") or [] if name.endswith(".py")]
        if files:
            # As the capability's own check imports: its interpreter, its environment and where it runs (of a check
            # that starts no interpreter itself, such as a pytest command, those and the caller's interpreter).
            mine = next((check for check in own if _python(check)), own[0] if own else None)
            like = mine or other
            interpreter = (_python(mine) if mine else None) or fallback
            roots = _import_roots(like or {})
            modules = list(dict.fromkeys(filter(None, (module_of(name, roots, tree) for name in files))))
            name = "trial-import-" + capability
            if not modules or interpreter is None:
                untried.append({"kind": "import_probe", "name": name, "capabilities": [capability],
                                "outcome": "not_tried", "reason": NO_MODULE if not modules else NO_INTERPRETER})
            elif len(probes) + len(chosen) >= MAX_SAMPLED:
                untried.append({"kind": "import_probe", "name": name, "capabilities": [capability],
                                "outcome": "not_tried", "reason": NOT_SAMPLED})
            else:
                # Every module of the capability in one process, which imports what they share once. One that has
                # more than a probe takes says so in an item of its own: the probe's pass is of what it imported.
                taken = modules[:PROBE_MODULES]
                if len(modules) > len(taken):
                    untried.append({"kind": "import_probe", "name": name + REST, "capabilities": [capability],
                                    "outcome": "not_tried", "reason": NOT_SAMPLED, "modules": len(modules) - len(taken)})
                probes.append({"kind": "import_probe", "capabilities": [capability], "modules": len(taken), **verification._checks([{
                    "name": name, "argv": [interpreter, "-c", _PROBE, *taken], "timeout": PROBE_TIMEOUT,
                    **{key: like[key] for key in PROBE_AS if like and key in like},
                    # The audit: a module of these namespaces that is imported from outside the tree (the
                    # project installed into the environment) is a violation, not a pass.
                    "runtime": {"python": True, "modules": sorted({module.split(".")[0] for module in taken})},
                }])[0]})
        if capability in covered or not own:
            continue
        if len(probes) + len(chosen) >= MAX_SAMPLED:
            # Once for a check, with every capability it would have been the sample of.
            left = next((item for item in untried if item["kind"] == "check" and item["name"] == own[0]["name"]), None)
            if left is None:
                untried.append({"kind": "check", "name": own[0]["name"], "capabilities": [capability],
                                "outcome": "not_tried", "reason": NOT_SAMPLED})
            else:
                left["capabilities"].append(capability)
            continue
        covered.update(own[0]["capabilities"])
        # With a case report where the check is pytest's, as a baseline runs it: its cases say what was skipped.
        chosen.append({"kind": "check", **verification.with_case_report(own[0])})
    # The route of a batch that asks for GPUs. A capability's first check may declare none while another of its
    # checks declares some: the job then sends a batch no trial sent, to a partition and in a form no trial asked
    # the scheduler about, and one site refused it inside the job. So for each number of GPUs that checks of the
    # selection declare and no sampled check does, the one that is cheapest by its declared time is sampled too,
    # the fewest GPUs first, beside what MAX_SAMPLED allows: a job sends a batch for each number.
    asked = {check.get("gpus") or 0 for check in chosen}
    numbers = sorted({check["gpus"] for check in retained if check.get("gpus")} - asked)
    for position, number in enumerate(numbers):
        cheapest = min((check for check in retained if check.get("gpus") == number), key=lambda check: check["timeout"])
        left = [item for item in untried if item["kind"] == "check" and item["name"] == cheapest["name"]]
        if position < MAX_GPU_SAMPLED:
            untried[:] = [item for item in untried if item not in left]  # it is sampled after all
            chosen.append({"kind": "check", **verification.with_case_report(cheapest)})
        elif not left:
            untried.append({"kind": "check", "name": cheapest["name"], "capabilities": list(cheapest["capabilities"]),
                            "gpus": number, "outcome": "not_tried", "reason": NOT_SAMPLED})
    return probes + chosen, untried


# ---- running the items ---------------------------------------------------------------------------------

def _tail(*texts):
    """The last lines of what an item printed: TAIL_LINES lines of TAIL_LINE characters at most,
    without control characters. What the project's code printed: data."""
    lines = [" ".join(_CONTROL.sub(" ", line).split()) for text in texts for line in str(text or "").splitlines()]
    return [line if len(line) <= TAIL_LINE else line[:TAIL_LINE - 1] + "…" for line in lines if line][-TAIL_LINES:]


def _megabytes(maxrss):
    """A resident set as getrusage counts it (kilobytes; bytes on macOS), in megabytes."""
    return round(maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _stated(entry):
    """What an import probe says of one module it could not import, as a trial keeps it: the
    texts it states (the module, the error's type, the module the error names as missing, its
    message), each bounded, and nothing else. The modules run in the probe's process, and any
    check may print the probe's mark, so the line is the project's to write: an error's
    ``name`` is whatever the code that raised it put there (a list of two back ends, in one
    project), and a record must hold whatever it is."""
    return {key: entry[key][:TAIL_LINE] for key in ("module", "error", "missing", "message") if isinstance(entry.get(key), str)}


def brief(check, result, peak=None):
    """What a trial keeps of one item's result: how it ended, its time and memory, its cases and why
    some were skipped (leaf_test_validity.parse_junit's ``case_skips``), the modules its errors say
    are missing (failure_digest's ``missing`` of an import error), what the runtime audit said, the
    modules an import probe could not import, and the last lines it printed. The check's whole
    output and its cases by name are not kept."""
    from .failure_digest import _IMPORT_ERRORS
    item = {"name": result["name"], "status": result["status"], "exit_code": result.get("exit_code"),
            "duration_seconds": round(result.get("duration_seconds") or 0.0, 3)}
    if type(result.get("staging_seconds")) in (int, float):
        # Beside the command's own time: what putting the check's places in order took before and after it (an
        # install that is lent to it, verification._run_check). A batch of the job spends it for each check as well.
        item["staging_seconds"] = round(result["staging_seconds"], 3)
    if isinstance(result.get("dependencies_lent"), str):
        # How the install that is lent to the check stood in its tree (check_sandbox.lending): mounted by a sandbox
        # program or in a namespace of the check's own, which takes no time, or copied, which on a large install
        # takes longer than the check. A host reads here what each check of the job will pay.
        item["dependencies_lent"] = result["dependencies_lent"]
    for key in ("reason", "error", "cases", "case_skips"):
        if result.get(key) is not None:
            item[key] = result[key]
    if peak is not None:
        item["peak_rss_mb"] = peak
    if isinstance(result.get("runtime"), dict):
        item["runtime_audit"] = result["runtime"].get("status")
    errors = [*(result["case_errors"].values() if isinstance(result.get("case_errors"), dict) else []),
              *(result["output_errors"] if isinstance(result.get("output_errors"), list) else [])]
    absent = [error for error in errors if isinstance(error, dict) and error.get("type") in _IMPORT_ERRORS]
    if absent and result["status"] != "passed":
        item["import_errors"] = len(absent)
        item["missing_modules"] = sorted({error["missing"] for error in absent if isinstance(error.get("missing"), str)})[:MAX_LISTED]
    printed = str(result.get("stdout") or "").splitlines()
    said = next((line[len(MARK):] for line in reversed(printed) if line.startswith(MARK)), None)
    if said is not None:
        try:
            found = [entry for entry in (_stated(entry) for entry in json.loads(said) if not entry["imported"])
                     if "module" in entry]
            item["not_imported"] = found[:MAX_LISTED]
            if len(found) > MAX_LISTED:
                item["not_imported_count"] = len(found)  # the item lists the first; the probe took up to PROBE_MODULES
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
    item["output_tail"] = _tail("\n".join(line for line in printed if not line.startswith(MARK)), result.get("stderr"))
    if check.get("_keep_cases") and isinstance(result.get("case_status"), dict):
        # A sampled check of a plan with a reduced tree, on either tree: its cases by name, so that those the
        # reduced tree loses are found as the freeze finds them (scope_baseline.lost_cases). Not kept in the record.
        item["scope_cases"] = result["case_status"]
    if check.get("_keep_cases"):
        # The same two runs, for what a comparison reads where no case decides (verification.compare_result): how
        # many tests the runner says it ran, and what a check that is compared by its output printed.
        if type(result.get("tests_ran")) is int:
            item["scope_ran"] = result["tests_ran"]
        if check.get("compare") == "output" and not check.get("scenario") and not result.get("output_truncated"):
            item["scope_printed"] = _printed(result, check.get("_trees"))
    if check.get("_keep_output"):
        # A run in the reduced tree: what it said, as a job's scope baseline reads it for what the tree lacks
        # (scope_baseline._said), cut to its end. The trial reads it and does not keep it.
        from .scope_baseline import _said as said_of
        item["scope_output"] = said_of(result)[-check["_keep_output"]:]
    if result["status"] == "timed_out" and check["timeout"] < check.get("_declared_timeout", check["timeout"]):
        # It ran into what was left of the trial's time, not into its own limit: nothing was learned of it.
        item.update(status="not_run", reason=TIME_ENDED)
    return item


def _printed(result, trees=None):
    """What an output check printed in a run, as the two digests ([stdout, stderr]) a trial holds
    against the same check's run in the other tree; None where the run kept no text. An object's
    address is masked, and the run in the reduced tree (``trees``: that tree, the copy of the
    original the first run was made in) is read with the copy's path where it printed its own
    (assertion_feedback.rerooted, as a job reads an output that names its tree,
    repair_policy.differs_with_tree_alone): the two then differ in what the check did and not in
    where its tree lay."""
    from .assertion_feedback import rerooted, unaddressed
    texts = [result.get("stdout"), result.get("stderr")]
    if not all(isinstance(text, str) for text in texts):
        return None
    return [hashlib.sha256((rerooted(text, *trees) if trees else unaddressed(text)).encode("utf-8", "surrogateescape")).hexdigest()
            for text in texts]


def _streams(first, second):
    """The streams in which two runs of an output check printed something else, by their digests (_printed);
    none where one of the runs kept none."""
    if not first or not second:
        return []
    return [stream for stream, was, now in zip(("stdout", "stderr"), first, second) if was != now]


def _item(request_path):
    """In a process of its own (_measured): run the one check of the request, and write what the
    trial keeps of it beside the request. The process has no other children, so the largest
    resident set among them is the check's."""
    import resource
    from . import verification
    path = Path(request_path)
    request = json.loads(path.read_text())
    result = verification._run_check(Path(request["root"]), request["check"])
    peak = _megabytes(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    temporary = path.with_name("result.json.tmp")
    temporary.write_text(json.dumps(brief(request["check"], result, peak)))
    os.replace(temporary, path.with_name("result.json"))


def _measured(root, check):
    """One item's brief result, run in a process of its own so that its memory is its own
    (_item). The process inherits what a check inherits here (runtime_guard.inherited): in a
    trial a job worker's environment (_as_job), on this machine and on a node alike."""
    from . import confinement, runtime_guard
    launch = ("import sys; sys.path.insert(0, sys.argv[1]); from nanolize.check_trial import _item; _item(sys.argv[2])")
    with tempfile.TemporaryDirectory(prefix="nanolize-trial-", dir=confinement.scratch()) as directory:
        request = Path(directory) / "request.json"
        request.write_text(json.dumps({"root": str(root), "check": check}))
        try:
            subprocess.run([sys.executable, "-P", "-c", launch, str(Path(__file__).resolve().parent.parent), str(request)],
                           cwd=directory, env=dict(runtime_guard.inherited()), stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=check["timeout"] + RUNNER_MARGIN)
            return json.loads((Path(directory) / "result.json").read_text())
        except (OSError, ValueError, subprocess.SubprocessError):
            return {"name": check["name"], "status": "not_run", "exit_code": None, "reason": RUNNER_FAILED}


def _took(result):
    """What an item took of the trial's time: its command (``duration_seconds``) and the staging
    around it (``staging_seconds``), which is no part of that figure."""
    return (result.get("duration_seconds") or 0.0) + (result.get("staging_seconds") or 0.0)


def _git_says(root):
    """What Git says of the tree ``root`` now: {path: its two status letters} of every tracked file
    that differs from the commit and every file Git neither tracks nor ignores, but for nanolize's
    own records and the caches a run leaves, which no job binds (execution._private_or_cache); None
    where Git gives no answer (no checkout, a time limit). One process."""
    from .execution import _private_or_cache
    from .repository import run_git
    try:
        answer = run_git(Path(root), "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames",
                         timeout=120, contained=True)
    except (OSError, subprocess.SubprocessError):
        return None
    if answer.returncode != 0:
        return None
    return {entry[3:]: entry[:2] for entry in answer.stdout.decode("utf-8", "surrogateescape").split("\0")
            if len(entry) > 3 and not _private_or_cache(entry[3:])}


def trial_items(root, checks, limit):
    """Run ``checks`` one after another in the tree ``root``, each once (no comparison, no repeat),
    for ``limit`` seconds in all, and return what a trial keeps of each (brief). A batch on a
    compute node calls this (check_worker.FUNCTIONS), and a trial whose checks run on this
    machine calls it here. An item that would start with less than MIN_ITEM_SECONDS left did not
    run, and one that the limit ended is said to have not run either: neither is a failure.

    Checks that say ``_watch`` (the trial's own batch on the original: run) are watched for what
    they do to the tree: Git is asked once before the first and once after each, and an item after
    which a tracked file differs otherwise than before, or a file is there that Git neither
    tracks nor ignores, names those files (``tree_changes``, at most MAX_LISTED, and their number).
    The trial holds that against its own comparison of the tree (tree_changes)."""
    deadline, results = time.monotonic() + limit, []
    said = None
    if any(check.get("_watch") for check in checks):
        # The copy's index knows no file's time yet: brought up to date once, so that each later question is
        # answered from the files' times and reads none of them.
        from .repository import run_git
        try:
            run_git(Path(root), "update-index", "-q", "--refresh", timeout=300, contained=True)
        except (OSError, subprocess.SubprocessError):
            pass
        said = _git_says(root)
    for check in checks:
        watched, check = said is not None and check.get("_watch"), {key: value for key, value in check.items() if key != "_watch"}
        left = deadline - time.monotonic()
        if left < MIN_ITEM_SECONDS:
            results.append({"name": check["name"], "status": "not_run", "exit_code": None, "reason": TIME_ENDED})
            continue
        # An item that is needed only where an earlier one of the batch did not pass with a case (``_unless``,
        # that item's name: a further place for a designed test file, leaf_test_design.trial_probes) is not run
        # where it did (NOT_NEEDED).
        unless, check = check.get("_unless"), {key: value for key, value in check.items() if key != "_unless"}
        if unless is not None and any(done["name"] == unless and done["status"] == "passed"
                                      and isinstance(done.get("cases"), dict) and done["cases"].get("executed")
                                      for done in results):
            results.append({"name": check["name"], "status": "not_run", "exit_code": None, "reason": NOT_NEEDED})
            continue
        results.append(_measured(root, {**check, "_declared_timeout": check["timeout"],
                                        "timeout": min(check["timeout"], max(1, int(left))), "_until": deadline}))
        now = _git_says(root) if watched else None
        if now is not None:
            changed = sorted(path for path in set(now) | set(said) if now.get(path) != said.get(path))
            if changed:
                results[-1].update(tree_changes=changed[:MAX_LISTED], tree_changes_count=len(changed))
            said = now
    return results


def _outcome(kind, check, result):
    """An item of the trial's record from a brief result: passed, failed, or not tried. A check that
    ended as a pass and whose report says that no case ran (each was skipped: a file of GPU tests
    where no device is) tried nothing of its capability. A job calls it a check that executes no
    case, a gap (leaf_test_validity); here it is not tried (NO_CASE), with its cases and the
    reasons they were skipped."""
    cases = result.get("cases")
    empty = (result["status"] == "passed" and isinstance(cases, dict) and type(cases.get("executed")) is int
             and not cases["executed"])
    tried = result["status"] != "not_run" and not empty
    return {"kind": kind, **({"capabilities": check["capabilities"]} if check.get("capabilities") else {}),
            **({"gpus": check["gpus"]} if check.get("gpus") else {}),
            **({"modules": check["modules"]} if check.get("modules") else {}),  # how many an import probe imported
            "outcome": "not_tried" if not tried else "passed" if result["status"] == "passed" else "failed", **result,
            **({"reason": NO_CASE} if empty else {})}


def _untried(kind, check, reason, **more):
    return {"kind": kind, "name": check["name"], **({"capabilities": check["capabilities"]} if check.get("capabilities") else {}),
            "outcome": "not_tried", "reason": reason, **more}


# ---- where the job's checks run ------------------------------------------------------------------------

def _said(error):
    """What the scheduler, or the executor, said of a batch that did not run: one bounded line."""
    return (_tail(str(error)) or [type(error).__name__])[-1]


def _gpu_less(settings, directory, tree, wait):
    """Whether the job's partition takes a batch that asks for no GPU, by sending an empty one (the
    job's probe, without what makes a batch ask for GPUs): ``accepted`` (it ran, or the scheduler
    took it and it waited: ``started``), ``refused`` with the scheduler's message, or
    ``not_tried`` where neither can be said. A refusal is of a batch without GPUs only while the
    batch that asks for some is not refused as well: the trial takes it back then (run), since a
    wrong account or partition is refused in the same way."""
    from . import check_executor
    config = {"job_dir": str(directory / "gpu-less"), "root": str(tree), "manifest": {"checks": []},
              "check_executor": {**{key: value for key, value in settings.items() if key not in ("gpus", "time_minutes")},
                                 "kind": "slurm", "keep_alive": 0, "queue_timeout": wait}}
    Path(config["job_dir"]).mkdir(parents=True, exist_ok=True)
    try:
        _executor(config)._submit({"function": "probe", "arguments": {}}, check_executor.PROBE_SECONDS, probe=True)
    except check_executor.CheckExecutorUnavailable as error:
        if error.cause == check_executor.QUEUE_LIMIT:
            return {"status": "accepted", "started": False, "message": _said(error)}
        taken = isinstance(error, check_executor._NotStarted) and not isinstance(error, check_executor._Unanswered)
        return {"status": "refused" if taken else "not_tried", "cause": error.cause, "message": _said(error)}
    return {"status": "accepted", "started": True}


def _on_node(settings, found, directory, tree, checks, queue, run, heard=None, measure=None, rounds=None):
    """The brief results of ``checks`` from one batch on a compute node, and the node; or what kept
    the batch from running (``unavailable``: the cause and what was said). With ``measure`` (the
    arguments of a measurement of command claims, performance.measure's, whose checks ``checks``
    are) the batch is that measurement and its answer is the measurement's. With ``rounds`` (the
    arguments of leaf_test_design.edition_rounds beside its checks, which ``checks`` are) it is the
    builds of a designed file in a candidate's tree, and its answer is theirs. The batch is the first
    of a job of its own in ``directory``: it waits ``queue`` seconds for its node (a job's later
    batch waits LATER_QUEUE_FACTOR times its queue_timeout) and no empty probe goes before it.

    Either way the answer says what the executor asked the scheduler for and where, by its own
    rules for a job's batch of these checks (SlurmExecutor._gpus, _apart): ``asked``, the GPUs,
    and ``partition``. A batch that did not run also says how the scheduler answered, where it
    did: ``answer`` is ``refused`` (it took nothing of the request, in whatever words) or
    ``timed_out`` (it took the batch and did not start it within ``queue``).

    ``heard``: told what becomes of the batch while it waits and once it runs, as a job's worker
    is told of its batches (check_executor.told: "queued", "started" and the others, with the
    scheduler's job)."""
    from . import check_executor
    config = {"job_dir": str(directory), "root": str(tree), "manifest": {"checks": checks},
              "check_executor": {**{key: value for key, value in settings.items() if key != "time_minutes"},
                                 "kind": "slurm", "keep_alive": 0,
                                 "queue_timeout": max(1, queue / check_executor.LATER_QUEUE_FACTOR)}}
    check_executor._save(directory / check_executor.STATE, {**found, "requested": settings["kind"], "confirmed": False})
    executor = _executor(config)
    request = {"function": "measure" if measure is not None else "edition_rounds" if rounds is not None else "trial_items",
               "arguments": {"checks": checks}}
    sent = {"asked": executor._gpus(request),
            "partition": executor.settings["gpu_partition"] if executor._apart(request) else executor.settings.get("partition")}
    try:
        with check_executor.told(config, heard) if heard is not None else contextlib.nullcontext():
            value = (executor.call("measure", run, checks=checks, **measure) if measure is not None else
                     executor.call("edition_rounds", run, checks=checks, **rounds) if rounds is not None else
                     executor.call("trial_items", run, root=str(tree), checks=checks, limit=run))
    except check_executor.CheckExecutorUnavailable as error:
        answer = ("timed_out" if error.cause == check_executor.QUEUE_LIMIT else
                  "refused" if isinstance(error, check_executor._NotStarted)
                  and not isinstance(error, check_executor._Unanswered) else None)
        return None, {"cause": error.cause, "message": _said(error), **sent, **({"answer": answer} if answer else {})}
    if value is None:  # this process keeps every check local (check_executor.ENVIRONMENT), whatever was detected
        return None, {"cause": None, "message": "the checks of this process do not run on a node", **sent}
    try:
        # What the node of the batch said it is. A batch that holds a check that declares GPUs is held to a
        # kind of node of its own, which the executor keeps apart (``gpu_node``).
        state = json.loads((directory / check_executor.STATE).read_text())
        node = state.get("node") or state.get("gpu_node")
    except (OSError, ValueError, AttributeError):
        node = None
    return value, {"node": node, **sent}


MAX_LENT = 2000  # entries a trial's preparation left beside the source that a candidate's tree is lent


def _left_beside(tree):
    """What the trial's preparation left beside the source of its copy ``tree``, as a baseline records such
    entries (baseline_guard._prepared): the files, links and empty directories of the copy that its commit
    does not hold (those Git ignores too), but nothing of the verifier's own (its directories, the files of
    the trial's own runs where designed files stand). None where Git gives no answer."""
    from . import baseline_guard
    from .leaf_assignment import DESIGNED_TESTS
    from .repository import is_private_state, run_git
    try:
        listed = run_git(Path(tree), "ls-files", "--others", "-z", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if listed.returncode:
        return None
    names = [name for name in listed.stdout.decode("utf-8", "surrogateescape").split("\0")
             if name and not name.startswith(DESIGNED_TESTS) and not any(is_private_state(part) for part in name.split("/"))]
    return baseline_guard._prepared(Path(tree), sorted(names)[:MAX_LENT])[0]


def _edition(plan, root, tree, head, directory, probe, place, settings, found, queue, run):
    """What a trial finds for one compiled language in a tree that holds what a candidate of ``plan`` holds
    (leaf_test_design.edition_rounds' answer), asked once the file with one passing case (``probe``) built
    against the original: whether it builds there too, and which files of the original had to be added
    until it did. The tree is made beside the trial's own (``directory``/edition) of the commit ``head`` of
    the repository ``root``, by the step that makes a job's candidate (leaf_test_design._edition_tree: the
    repository has the commit whole, which the trial's copy ``tree`` need not have); what is added is taken
    from that copy. The builds run in one batch where the trial's items run (``place``), within ``run``
    seconds.

    ``{"tried": False, "reason"}`` where nothing was asked: no such tree can be made of this plan
    (``no_candidate_tree``), the batch did not run where the checks run (``no_node``, with what was said),
    or the trial's time was over (``time_ended``). A tree that holds every file of the original is not
    asked either, and says that the file builds there: it is the original's."""
    from . import leaf_test_design
    if run < MIN_ITEM_SECONDS:
        return {"tried": False, "reason": TIME_ENDED}, 0.0, 0.0
    edition = directory / "edition" / probe["language"] / tree.name
    try:
        edition.parent.mkdir(parents=True, exist_ok=True)
        lacking = leaf_test_design._edition_tree(root, head, plan, edition)
    except OSError:
        lacking = None
    if lacking is None:
        return {"tried": False, "reason": "no_candidate_tree"}, 0.0, 0.0
    if not lacking:
        return {"built": True, "added": [], "rounds": 0, "seconds": 0.0}, 0.0, 0.0
    # What the trial's own preparation left beside the source of its copy (a generated header, a built table) is
    # lent to the tree, as a job's design lends its tree what the original's preparation left: a candidate's own
    # preparation makes such a file, and it is none the manifest carries.
    try:
        leaf_test_design.lend_edition(tree, edition, _left_beside(tree) if found["prepare_checks"] else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return {"tried": False, "reason": "no_candidate_tree"}, 0.0, 0.0
    asked = {"root": str(edition), "original": str(tree), "path": probe["path"], "text": probe["text"],
             "lacking": sorted(lacking), "limit": run}
    if place["kind"] == "slurm":
        began = time.monotonic()
        value, said = _on_node(settings, place, directory, tree, [probe["check"]], queue, run, rounds=asked)
        if value is None:
            return ({"tried": False, "reason": NO_NODE, **({"message": said["message"]} if said.get("message") else {})},
                    0.0, time.monotonic() - began)
        spent = float(value.get("seconds") or 0.0)
        return value, spent, max(0.0, time.monotonic() - began - spent)
    if place["kind"] == "local":
        value = leaf_test_design.edition_rounds(checks=[probe["check"]], **asked)
        return value, float(value.get("seconds") or 0.0), 0.0
    return {"tried": False, "reason": NO_NODE, "message": place.get("reason")}, 0.0, 0.0


def _unsent(checks, message):
    """The batches that ask for GPUs of a trial that sent none of them (``checks``: its items):
    one for each number of GPUs they declare, not tried, for the reason ``message``."""
    numbers = sorted({check["gpus"] for check in checks if check.get("gpus")})
    return [{"gpus": number, "items": sum(check.get("gpus") == number for check in checks), "status": "not_tried",
             "message": message} for number in numbers]


def _gpu_route(batches):
    """What a trial says of the route of a batch that asks for GPUs (the partition for such
    batches, the form of the request, what the site's policy takes), from what became of each such
    batch of the trial (``batches``, one for each number of GPUs its items declare): ``accepted``
    (it ran on a node), ``refused`` (the scheduler took nothing of the request: its words are the
    ``message``), ``timed_out`` (it did not start within what the trial may wait: busy, no
    refusal), ``not_tried`` (it was not sent, or nothing can be said of it). The status is the
    worst of them, in that order from ``refused``, with the number of GPUs, the partition and
    the scheduler's words of the first batch that has it. None for a trial without such a batch."""
    for status in ("refused", "timed_out", "not_tried", "accepted"):
        first = next((batch for batch in batches if batch["status"] == status), None)
        if first is not None:
            return {"status": status, **{key: first[key] for key in ("gpus", "partition", "cause", "message")
                                         if first.get(key) is not None}, "batches": batches[:MAX_LISTED]}
    return None


# ---- the project's own benchmark commands ----------------------------------------------------------------

COMMAND_MARGIN = 300  # seconds a batch of command claims has beside its claims' own limits: its exports


@contextlib.contextmanager
def _lending(manifest):
    """For the block: what the checks started from this context are told of the directories an install
    left outside the repository (the manifest's ``dependency_directories``), where the context does not
    tell it already. A job's process tells them to every check it starts (check_sandbox.declaring), a
    command claim's runs and build steps among them. A trial's items are the manifest's own checks,
    which carry the entries themselves, and its context tells them only together with a cache or an
    asset directory (check_sandbox.sided); so a command claim, which is no check of the manifest, ran
    in the trial without the project's install, and a benchmark that imports a dependency failed
    there on the original and in the reduced tree while the job measured it. What is told travels to
    a compute node with the batch's request, as the context's environment does."""
    from . import check_sandbox, dependencies, runtime_guard
    inherited = dict(runtime_guard.inherited())
    lent = check_sandbox._lent(manifest).get(dependencies.ON_CHECK)
    if not lent or check_sandbox._now(inherited) is not None:
        yield  # nothing to lend, or the context tells what it has (sided adds the manifest's entries to it)
        return
    inherited[check_sandbox.TOLD] = json.dumps({"scope": "call-" + uuid.uuid4().hex, "side": None, "caches": [], "assets": [],
                                                dependencies.ON_CHECK: lent}, sort_keys=True)
    with runtime_guard.inheriting_environment(inherited):
        yield


def _commands(plan, found, settings, place, directory, tree, head, reduced, absent, queue):
    """What the trial says of the command claims of the plan's manifest (performance_commands), or
    None for a manifest that declares none: its record's ``performance_commands``.

    Each claim is run once, with its build where it has one, where the job's measurements will
    run (``place``: a node as one batch, or here): on the original (an export of the commit
    ``head`` of the trial's copy ``tree``, as a freeze makes one) and, where the plan's selection
    removes source and the trial made that tree, on the reduced tree in a candidate's place
    (``reduced``: the copy, whose head is the reduced tree's commit; ``absent``: why there is
    none), with the original's scripts and the claim's files written into it. It is the batch a
    job's comparison sends, with one run of each side (performance_commands.tried reads it).

    The batch has the claims' own limits: the time limits of the steps of each build and of one
    run on each side, and COMMAND_MARGIN. Nothing of it counts against the trial's run time, which
    is the checks': a claim that builds for ten minutes is tried whatever the checks left, and
    takes none of their time. ``queue``: what the batch may wait for a node.

    The answer is {"status": "tried" or "not_tried" (no claim's batch ran), "where", "reduced":
    {"status": "tried"} or why that tree was not (``not_needed``: the selection removes no source,
    so a candidate holds what the original holds; else ``not_tried`` with the reason), the claims
    with both sides, the counts and what one comparison will take (performance_commands.tried),
    "duration_seconds"}. A claim whose build is the job's preparation recipes is built with the
    trial's ``prepare_checks``; where one of those names a file of the job, which no trial has,
    such a claim is not tried (``build_not_configured``)."""
    from . import check_executor, performance_commands, scope_baseline
    claimed = performance_commands.declared(plan.get("manifest"))
    if not claimed:
        return None
    began = time.monotonic()
    recipes = None if any(_job_file(recipe) for recipe in found["prepare_checks"]) else found["prepare_checks"]
    rows = performance_commands.pending(claimed, plan["manifest"], 20, tree, recipes=recipes or None)
    third = None
    if reduced is not None:
        try:
            third = {"commit": scope_baseline._git(reduced, "rev-parse", "HEAD").stdout.decode("ascii").strip()}
        except (OSError, ValueError, subprocess.SubprocessError):
            third, absent = None, {"status": "not_tried", "reason": "not_made"}
    original, measured, why = {"root": str(tree), "commit": head}, {}, None
    runnable = [row for row in rows if row.get("build") != performance_commands.PREPARE]
    with _lending(plan.get("manifest")):  # the claims' runs have the project's install, as a job's have
        measured, why, error = _measured_commands(runnable, third, original, settings, place, directory, tree, head, reduced, queue)
    said = performance_commands.tried(rows, measured, reduced=third is not None, why=why, error=error)
    ran = any(item.get("reason") is None for item in measured.values())
    return {"status": "tried" if ran else "not_tried", "where": place["kind"],
            "reduced": {"status": "tried"} if third is not None else absent, **said,
            "duration_seconds": round(time.monotonic() - began, 1)}


def _measured_commands(runnable, third, original, settings, place, directory, tree, head, reduced, queue):
    """The batches of _commands, one for the claims without GPUs and one for those that declare them:
    ({path: what the batch found of the claim, or {"reason"}}, the first reason a batch did not run, and
    where a tree could not be exported the words of what kept it, ``export_error``)."""
    from . import performance_commands
    measured, why, error = {}, None, None
    for gpu in (False, True):  # a batch is one machine: the claims that declare GPUs are a batch of their own
        # One run of each side, and each side for itself: one that does not build or run does not end the other.
        files = [performance_commands.asked({**row, "repeats": 1}, third is None, apart=True)
                 for row in runnable if bool(row["gpus"]) == gpu]
        if not files:
            continue
        seconds = COMMAND_MARGIN + performance_commands.batch_seconds(files)
        value, reason = None, None
        if not head:
            reason = "export_unavailable"  # the copy is no Git checkout: there is no commit to export
        elif place["kind"] == "slurm":
            arguments = {"root": str(reduced if third else tree), "original": original, "third": third or {}, "files": files,
                         "sources": {}, "settings": {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 0},
                         "budget": seconds - 120, "calibrate": third is None, "snapshot": None}
            value, said = _on_node(settings, place, directory, tree, [item["check"] for item in files], queue, seconds,
                                   measure=arguments)
            reason = None if value is not None else NO_NODE
        elif place["kind"] == "local":
            value = performance_commands.measure_here(Path(reduced if third else tree), original, third or {}, files,
                                                      time.monotonic() + seconds, third is None, None)
        else:
            reason = NO_NODE
        if value is not None and value.get("reason") is not None:
            reason = value["reason"]
            error = error or value.get("export_error")
        if reason is not None:
            why = why or reason
            measured.update({item["path"]: {"reason": reason} for item in files})
        else:
            measured.update(value["files"])
    return measured, why, error


# ---- the trial -------------------------------------------------------------------------------------------

def _as_job(state, identifier, root, settings):
    """The environment a job of this review starts its checks from, which a trial's items, the
    request of its batch and its scheduler's commands get in place of this process's: a job
    worker's own (execution._worker_environment: the system's names and what the owner's
    ``client_environment`` gives the scheduler's commands; no token, library path or import path
    of the shell the server was started from), naming what such a job keeps from its checks
    (codex_boundary.private_paths: the review's state, the original checkout, the directory of the
    job's temporary trees), as a tool called by hand on a job has it (job_debug._as_worker).

    ``state``: the ``jobs`` directory of the review's state, or None for a trial that keeps
    nothing. It is named as a review registers it (codex_boundary.state_paths), whether or not
    one was started in it yet. ``settings``: the job's check executor setting."""
    from . import codex_boundary, confinement, execution
    config = {"root": str(root), **({"job_dir": str(state / "jobs" / identifier)} if state is not None else {})}
    private = [*(codex_boundary.state_paths(state) if state is not None else []), *codex_boundary.private_paths(config)]
    return {**execution._worker_environment(settings=settings), **confinement.told(list(dict.fromkeys(private)))}


def _own_objects(tree, head):
    """Give the copy ``tree`` of the original, made at the commit ``head``, the Git objects a check
    may read of the original's repository, as the copy's own. The copy borrows the checkout's
    whole object store (workflow._installation_copy), and a trial's items see nothing of the
    checkout, as a job's checks do not. What a job shows its checks in its place (git_view.store:
    every commit and tag, the directories of the commit the tree is at, and of its files those
    the tree holds) is made once here, by this process, and put into the copy, where every item
    finds it, on a node too. Made for each item instead (a check's ``_borrowed``), Git's own
    processes would be counted with the item's time and memory.

    A copy that is no Git checkout stays as it is, and so does one whose view cannot be made: its
    items then find no objects, and what they ask Git fails."""
    from . import git_view, workflow
    borrowed, packs = [Path(objects) for objects in workflow._shared_objects(tree)], Path(tree) / ".git" / "objects" / "pack"
    if not borrowed or not head:
        return
    for objects in borrowed:
        made = git_view.store(objects.parent, tree, head=head) if objects.name == "objects" else None
        if made is None:
            return
        try:
            packs.mkdir(exist_ok=True)
            for pack in (made / "objects" / "pack").iterdir():
                shutil.copyfile(pack, packs / pack.name)
        finally:
            git_view.release([made])
            shutil.rmtree(made, ignore_errors=True)
    (packs.parent / "info" / "alternates").unlink(missing_ok=True)


def _whole_objects(root, tree, head):
    """Give the copy ``tree`` every Git object of the commit ``head`` of the checkout ``root``: the commit,
    its directories and every file of it, as the checkout's repository keeps them. Whether the copy has them.

    The copy has the objects a check may read (_own_objects): of the commit's files those the copy holds byte
    for byte. A file that a checkout writes otherwise than the repository keeps it is none of them (one under
    ``text eol=crlf`` in .gitattributes, one a filter writes), nor is one that was changed since the commit.
    So the commit could not be exported from the copy's own store, and no command claim of such a project was
    tried: a batch of command claims exports the original from its commit, as a job's does. A job exports
    from the original's own repository, which holds the commit whole; the trial's copy is made whole here,
    when its items have run and before its command claims are measured.

    The objects are those of that one commit, not of the history. Git packs them inside the checkout's
    repository and writes the pack beside the copy's other ones, under the name Git gives a pack; nothing is
    written into the checkout's repository, and Git is not run in the copy. False where that cannot be done
    (the copy is no Git checkout, Git fails): the copy stays as it was, and an export that then fails says
    what kept it."""
    from .repository import run_git
    packs = Path(tree) / ".git" / "objects" / "pack"
    if not head:
        return False
    if (packs.parent / "info" / "alternates").exists():
        return True  # no store of the copy's own was made (_own_objects): it borrows the checkout's, which is whole
    pack = packs / "whole.pack"

    def git(*arguments, data=None, output=None):
        result = run_git(Path(root), *arguments, timeout=600, input=data, output=output)
        if result.returncode:
            raise RuntimeError("Git operation failed: " + result.stderr.decode("utf-8", errors="replace"))
        return result.stdout
    try:
        listed = git("rev-list", "--objects", "--no-walk", head)  # the commit, and each directory and file of it
        with pack.open("wb") as stream:
            git("pack-objects", "--stdout", "-q", data=listed, output=stream)
        name = git("index-pack", str(pack)).decode("ascii", errors="replace").split()[-1]
        for made in sorted(packs.glob("whole.*")):  # the pack, its index and what else Git wrote for it
            made.rename(made.with_name("pack-" + name + made.suffix))
    except (OSError, RuntimeError, IndexError, subprocess.SubprocessError):
        for left in packs.glob("whole.*"):
            left.unlink(missing_ok=True)
        return False
    return True


def _settings(value):
    """The trial's settings, validated: the review's own arguments by their names, and the two limits."""
    from . import check_executor, execution
    value = {} if value is None or value is True else value
    if not isinstance(value, dict) or set(value) - SETTINGS:
        raise ValueError("trial is true or an object with " + ", ".join(sorted(SETTINGS)))
    found = {"queue_seconds": QUEUE_SECONDS, "run_seconds": RUN_SECONDS, **value}
    for name, (low, high) in LIMITS.items():
        if type(found[name]) not in (int, float) or not low <= found[name] <= high:
            raise ValueError("trial " + name + " must be a number of seconds from " + str(low) + " to " + str(high))
    for name in ("state_root", "installation_python", "python"):
        if found.get(name) is not None and (not isinstance(found[name], str) or not found[name] or "\x00" in found[name]):
            raise ValueError("trial " + name + " must be a path")
    wait = found.setdefault("wait_seconds", WAIT_SECONDS)
    if type(wait) not in (int, float) or not 0 <= wait <= MAX_WAIT:
        raise ValueError("trial wait_seconds must be a number of seconds from 0 (until the trial has ended) to "
                         + str(MAX_WAIT))
    if found.get("trial_id") is not None and (not isinstance(found["trial_id"], str) or not _ID.match(found["trial_id"])):
        raise ValueError("trial trial_id must be the id an earlier call of the trial answered (trial_id)")
    found["check_executor"] = check_executor.normalize(found.get("check_executor"))
    for name in ("prepare_checks", "candidate_checks"):
        found[name] = execution.checks_api._checks(found[name]) if found.get(name) else []
    found["installation_checks"] = execution._installation_checks(found.get("installation_checks"))
    return found


INPUTS_REFUSED = "check_inputs_unavailable_after_preparation"  # the readiness issue of a check the finding below names
CHANGES_ORIGINAL = "check_changes_original"  # the readiness issue of a check that changed the tree it ran in (tree_changes)
ENDS_CAPTURE = ("A check changed the tree it ran in. A job binds the original's tree before and after the checks of its "
                "baseline capture (every tracked file, every file Git does not ignore, every native binary) and ends "
                "that capture, and with it the job, for such a change: \"The original's inputs or environment changed "
                "during its baseline capture\". Make the check leave the tree as it finds it (write below a temporary "
                "directory or a directory Git ignores, and set no option that rewrites a file of the project), or "
                "drop it.")


def _guarded(tree):
    """What the reuse guard of a job's baseline binds of a tree that its checks may change
    (baseline_guard.fingerprint's ``tree`` and ``native``): every tracked file and every file Git
    does not ignore (execution._candidate_tree), and every native binary, ignored build outputs
    among them (baseline_guard._native). None where the tree cannot be bound (no Git checkout)."""
    from . import baseline_guard
    bound = _bound(tree)
    if bound is None:
        return None
    try:
        return {"tree": bound["files"], "native": baseline_guard._native(Path(tree).resolve())}
    except (OSError, ValueError, RuntimeError):
        return None


def tree_changes(before, after, items):
    """What a trial's checks did to the tree they ran in: ``{"status": "unchanged" | "changed",
    "files": [{"path", "kind": "tree" | "native", "checks"}], "files_count", "checks", "detail"}``.

    ``before`` and ``after``: what the guard of a job's baseline binds of the tree (_guarded),
    read before the trial's batch of checks and after it: the same comparison a job's capture
    makes of its original, which ends the capture, and the job, where a check changed the tree
    (baseline_guard.OriginalChanged). A trial ran the same checks and said nothing: one project's
    host set an option of the toolchain in its checks' environment, the first check rewrote a
    tracked file of the project, and the job was lost two minutes into its capture. ``files``:
    each file that is another before and after (changed, new or gone), with its kind and the
    checks after whose run Git first said something else of it (``items``: the trial's items,
    whose ``tree_changes`` trial_items wrote; none where no single check can be named, as for a
    native binary a check rebuilt). ``checks``: every check so named. ``detail``, where anything
    changed: what a job's capture does."""
    files = []
    for kind in ("tree", "native"):
        for path in sorted(set(before[kind]) | set(after[kind])):
            if before[kind].get(path) != after[kind].get(path):
                files.append({"path": path, "kind": kind,
                              "checks": [item["name"] for item in items if path in (item.get("tree_changes") or ())]})
    checks = sorted({name for entry in files for name in entry["checks"]})
    changed = bool(files)
    return {"status": "changed" if changed else "unchanged", "files": files[:MAX_LISTED], "files_count": len(files),
            "checks": checks[:MAX_LISTED], **({"detail": ENDS_CAPTURE} if changed else {})}


def readiness_issues(tried):
    """The issues that the readiness of a review's main job has for what the latest trial of its
    commit found (``tried``: latest's answer, or None): each check whose inputs a job's capture
    would refuse in the prepared tree (INPUTS_REFUSED) and each check that changed the tree it ran
    in (CHANGES_ORIGINAL; one issue without a check where files changed and no check can be
    named). Each is ``{"code", "check"}``, as the audit's own issues are."""
    tried = tried if isinstance(tried, dict) else {}
    refused = [entry.get("check") for entry in (tried.get("prepared_inputs") or {}).get("refused") or [] if isinstance(entry, dict)]
    changes = tried.get("tree_changes") if isinstance(tried.get("tree_changes"), dict) else {}
    changing = [name for name in changes.get("checks") or [] if isinstance(name, str)]
    return [*({"code": INPUTS_REFUSED, "check": name} for name in refused if isinstance(name, str)),
            *({"code": CHANGES_ORIGINAL, "check": name} for name in changing),
            *([{"code": CHANGES_ORIGINAL}] if changes.get("status") == "changed" and not changing else [])]


def prepared_inputs(tree, plan):
    """What the capture of a job's baseline would refuse of the checks' inputs in ``tree``, the copy
    of the original that the trial's recipes have prepared: ``{"status": "read" | "refused" |
    "not_tried", "checks", "refused": [{"check", "paths", "detail"}], "refused_count"}``.

    A job lists and fingerprints what every check of its plan reads in the original's tree once
    its recipes have run there, and a check whose inputs cannot be read ends that capture, and
    the job with it: a link among the files a command names, a declared input the build replaced
    by a link, an input that is gone after the build, one too large to fingerprint. The readiness
    audit of a review reads the checkout, where no recipe has run and the link is not there. A
    trial has the prepared tree, so it asks of every check of the plan, sampled or not, and says
    each refusal as a finding: the check, the links that decide it (``paths``; none where it is
    no link) and the capture's own sentence (``detail``, which names the word). Two runs of one
    project each lost their first job to this, one second into the capture, after a trial in
    which every check had passed.

    It is one question, asked in one place (verification.unread_inputs, with the word of a job
    whose own preparation builds its trees: verification.job_programs): the capture stops where
    it names a check, and the readiness audit that such a job makes of the same tree after its
    preparation asks it too (execution_readiness.audit_execution_readiness with ``built``). So
    a trial that names no check here is followed by no refusal of the same checks' inputs in
    the same tree: a third run lost its job to an audit that asked otherwise. The inputs are
    opened and fingerprinted, as a capture does, once for the whole plan.

    The word is that of a job with recipes and a worktree for each tree, which is what a review's
    Submit starts unless its owner chose the fixed strategy: a fixed job builds no tree again,
    says no such word and refuses every link among a command's files, at its capture and in its
    audit alike.

    ``not_tried`` (with ``reason``) where the tree is no Git checkout: what the build left there
    cannot be told from what the commit holds, and a refusal would be said of a link a job takes."""
    from . import capability_verification, verification
    checks = capability_verification._all_checks(plan)
    if not (Path(tree) / ".git").exists():
        return {"status": "not_tried", "reason": "no_git_checkout", "checks": len(checks), "refused": [], "refused_count": 0}
    unread = verification.unread_inputs(Path(tree), checks, verification.job_programs(Path(tree), checks, True))
    refused = [{"check": name, "paths": sorted({str(link) for link in getattr(error, "links", ()) or ()}),
                "detail": _said(error)} for name, error in unread.items()]
    return {"status": "refused" if refused else "read", "checks": len(checks), "refused": refused[:MAX_LISTED],
            "refused_count": len(refused)}


def _job_file(check):
    """Whether an owner's check names a file of the job it would run in (execution.JOB_PRIVATE)."""
    from .execution import JOB_PRIVATE
    return any(mark in json.dumps(check) for mark in JOB_PRIVATE)


def _gpus_beyond(item):
    """Whether the trial's ``item`` (a check that was not tried) asks for more GPUs than can be had
    at all where the job's checks run: on this machine, which has none (NEEDS_GPU), or in a batch
    the scheduler refused because no node can give what it asks (its words, as check_executor
    reads them for a job's batches). A batch that did not start in time, or that was refused for
    anything else, says nothing of the kind."""
    from .check_executor import _NO_SUCH_GPUS, _OTHER_RESOURCE, REFUSED
    if item.get("outcome") != "not_tried":
        return False
    message = str(item.get("message") or "")
    return item.get("reason") == NEEDS_GPU or (
        item.get("reason") == NO_NODE and item.get("cause") == REFUSED
        and bool(_NO_SUCH_GPUS.search(message)) and not _OTHER_RESOURCE.search(message))


def checks_of(plan):
    """For each selected capability of ``plan``, the names of its retained checks: what a summary
    needs to say of a capability only what every check of it showed (summarize)."""
    kept, found = set(plan["selection"]["kept"]), {}
    for check in plan["checks"]["retained"]:
        for capability in check.get("capabilities") or ():
            if capability in kept:
                found.setdefault(capability, []).append(check["name"])
    return found


def _says(item):
    """What the trial's ``item`` of one check says of whether its capability can be verified here:
    a reason of capabilities.REASONS where it says that it cannot (it ran and skipped every case
    it has: capabilities.skipped_cause's reason; it asks for GPUs that cannot be had at all:
    gpus_beyond_node), "ran" where it executed cases or has no case report, and None where the
    trial did not try it (not sampled, the trial's time, a batch that did not start in time or was
    refused for something else): nothing is known of it."""
    from . import capabilities
    if item is None:
        return None
    cases = item.get("cases") if isinstance(item.get("cases"), dict) else {}
    if item.get("status") == "passed" and cases.get("skipped") and not cases.get("executed"):
        return capabilities.skipped_cause(cases, item.get("case_skips"), item.get("gpus") or 0)
    if _gpus_beyond(item):
        return "gpus_beyond_node"
    return None if item.get("outcome") == "not_tried" else "ran"


WITHOUT_PYTHON = ("None of the selected capabilities owns Python source. The trial imports the modules of a capability "
                  "and counts the checks without a runtime audit for Python alone: here it made no import, since "
                  "the checks themselves load the code they test, and a runtime audit is asked only of a check "
                  "that starts a Python interpreter.")


def without_python(plan, items):
    """What a trial's summary says where no selected capability owns Python source, to stand over
    what summarize counted; {} for a selection with any Python source, whose summary is as it was.

    Two of a summary's notions are Python's: the import of each capability's modules, which is made
    for ``.py`` files alone, and ``checks_without_runtime_audit``, which counted every check of such
    a project though none of them can declare one. For such a selection the count is of the checks
    that start a Python interpreter (runtime_guard.is_python_check), and ``without_python`` says
    how many capabilities with source no import was made for, how many checks were tried, and in
    one sentence what that means."""
    from . import capability_verification, ecosystems, runtime_guard
    kept = set(plan["selection"]["kept"])
    owned = [node.get("files") or [] for node in plan["capabilities"] if node["id"] in kept]
    with_source = [files for files in owned if ecosystems.found_in(files)]
    if not with_source or ecosystems.has_python([name for files in owned for name in files]):
        return {}
    declared = {check["name"]: check for check in capability_verification._all_checks(plan)}
    tried = [item for item in items if item["kind"] == "check" and item["outcome"] != "not_tried"]
    return {"checks_without_runtime_audit": sum(
                "runtime_audit" not in item and item["name"] in declared
                and runtime_guard.is_python_check(declared[item["name"]]) for item in tried),
            "without_python": {"capabilities": len(with_source), "checks_tried": len(tried), "note": WITHOUT_PYTHON}}


def summarize(items, gpu_less=None, gpu_batches=(), checks=None):
    """What a trial found, in counts and bounded lists: the modules the import probes could not
    import and the modules that errors of failed checks say are missing, the checks that failed for
    one, the cases that were skipped with their reasons (the reason of most cases first), and the
    largest memory and the longest time one item took, with the item. ``batch_memory_mb`` is what
    the largest item needs of a batch by that measurement: twice its largest process, in whole
    gigabytes, for the processes beside it and for what a candidate may add. ``gpu_batches``:
    what became of the trial's batches that ask for GPUs, which the summary says in one answer
    (``gpu_route``, _gpu_route).

    And, for a host that applies the owner's policy for what cannot be verified here before the
    review (capabilities.UNTESTED), the capabilities of which the trial can say so. ``checks``
    (checks_of the trial's plan) names every retained check of each capability, and a capability
    is in one of the first three lists only where the trial tried EVERY one of them and each says
    it (a trial samples one check of a capability, so most capabilities with several are in none):

    - ``capabilities_all_cases_skipped``: each check ran and skipped every case it has with
      reasons that name a device (the reason all_cases_skipped);
    - ``capabilities_gpus_beyond``: each check asks for more GPUs than any node of the partition,
      or this machine, has (the reason gpus_beyond_node; a batch that only waited too long is
      busy, not beyond). These two are of this machine's hardware, which the policy decides;
    - ``capabilities_skipped_for_environment``, each ``{"capability", "reason"}``: each check ran
      and skipped every case, and not for a device alone: for a package that is not installed
      (skipped_for_missing_package) or for a cause that cannot be read (cause_not_readable). The
      environment's: kept whatever the policy, never left out;
    - ``capabilities_not_known``, each ``{"capability", "checks", "tried"}``: what the trial tried
      of it says one of the above, and it did not try every check of the capability (how many it
      has, and how many of them were tried; ``checks`` null where the caller named none). Not
      known from this trial: a host leaves no such capability out on the trial's word."""
    tried = [item for item in items if item["outcome"] != "not_tried"]
    not_imported = [{"capability": (item.get("capabilities") or [None])[0], **entry}
                    for item in tried for entry in item.get("not_imported") or []]
    missing = sorted({entry["missing"] for entry in not_imported if isinstance(entry.get("missing"), str)}
                     | {name for item in tried for name in item.get("missing_modules") or [] if isinstance(name, str)})
    for_module = [item["name"] for item in tried if item["kind"] != "import_probe" and item.get("import_errors")]
    reasons, skipped, skipping = {}, 0, 0
    for item in items:  # also of a check that ran and tried nothing: every case of it was skipped (NO_CASE)
        count = (item.get("cases") or {}).get("skipped") or 0
        skipped, skipping = skipped + count, skipping + bool(count)
        for entry in item.get("case_skips") or []:
            reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + entry["cases"]
    violations = [item["name"] for item in tried if item["status"] in ("runtime_violation", "runtime_audit_failed")]
    measured = [item for item in tried if item.get("peak_rss_mb") is not None]
    largest = max(measured, key=lambda item: item["peak_rss_mb"], default=None)
    longest = max(tried, key=lambda item: item.get("duration_seconds") or 0, default=None)
    staged = max(tried, key=lambda item: item.get("staging_seconds") or 0, default=None)
    why = {}
    for item in items:
        if item["outcome"] == "not_tried":
            why[item["reason"]] = why.get(item["reason"], 0) + 1
    sampled = {item["name"]: item for item in items if item["kind"] == "check"}
    named = sorted({capability for item in sampled.values() for capability in item.get("capabilities") or ()})
    all_skipped, beyond, environment, unknown = [], [], [], []
    for capability in named:
        # Every retained check of the capability, where the caller says which they are; else only what the
        # trial has an item of, which is then never all of them.
        own = (checks or {}).get(capability)
        names = own if own else [name for name, item in sampled.items() if capability in (item.get("capabilities") or ())]
        said = [_says(sampled.get(name)) for name in names]
        told = [reason for reason in said if reason is not None]
        if not told or "ran" in told:
            continue  # nothing of it was tried, or a check of it executed cases here: its code runs here
        if not own or len(told) < len(said):
            unknown.append({"capability": capability, "checks": len(own) if own else None, "tried": len(told)})
        elif set(told) == {"all_cases_skipped"}:
            all_skipped.append(capability)
        elif set(told) == {"gpus_beyond_node"}:
            beyond.append(capability)
        elif "gpus_beyond_node" not in told:
            environment.append({"capability": capability, "reason": "skipped_for_missing_package"
                                if "skipped_for_missing_package" in told else "cause_not_readable"})
    return {
        "items": len(items), "passed": sum(item["outcome"] == "passed" for item in items),
        "failed": sum(item["outcome"] == "failed" for item in items), "not_tried": len(items) - len(tried),
        "not_tried_reasons": why,
        "failed_items": [item["name"] for item in items if item["outcome"] == "failed"][:MAX_LISTED],
        "modules_not_imported": not_imported[:MAX_LISTED],
        "modules_not_imported_count": sum(item.get("not_imported_count") or len(item.get("not_imported") or []) for item in tried),
        "missing_modules": missing[:MAX_LISTED], "missing_module_count": len(missing),
        "checks_failed_for_missing_module": for_module[:MAX_LISTED],
        "checks_failed_for_missing_module_count": len(for_module),
        "runtime_audit_not_passed": violations[:MAX_LISTED],
        # Retained checks that declare no runtime audit: a pass of one does not say where its imports came from.
        "checks_without_runtime_audit": sum(item["kind"] == "check" and "runtime_audit" not in item for item in tried),
        "skipped_cases": {"cases": skipped, "checks": skipping,
                          "reasons": sorted(({"reason": reason, "cases": count} for reason, count in reasons.items()),
                                            key=lambda entry: (-entry["cases"], entry["reason"]))[:MAX_LISTED]},
        **({"largest_peak_rss_mb": largest["peak_rss_mb"], "largest_peak_item": largest["name"],
            "batch_memory_mb": 1024 * max(1, int(-(-2 * largest["peak_rss_mb"] // 1024)))} if largest else {}),
        **({"longest_duration_seconds": longest.get("duration_seconds") or 0.0, "longest_item": longest["name"]}
           if longest else {}),
        # How the items' installs were lent (brief), where a result states it: "copy" among them is what to look at.
        **({"dependencies_lent": sorted({item["dependencies_lent"] for item in tried if item.get("dependencies_lent")})}
           if any(item.get("dependencies_lent") for item in tried) else {}),
        # What the items' staging took beside their commands (brief), in all and for the item it took longest for:
        # a batch of the job needs its checks' own time and this. Only where a result states it.
        **({"staging_seconds": round(sum(item.get("staging_seconds") or 0.0 for item in tried), 1),
            "longest_staging_seconds": staged["staging_seconds"], "longest_staging_item": staged["name"]}
           if staged is not None and staged.get("staging_seconds") is not None else {}),
        "capabilities_all_cases_skipped": all_skipped[:MAX_LISTED], "capabilities_all_cases_skipped_count": len(all_skipped),
        "capabilities_gpus_beyond": beyond[:MAX_LISTED], "capabilities_gpus_beyond_count": len(beyond),
        "capabilities_skipped_for_environment": environment[:MAX_LISTED],
        "capabilities_skipped_for_environment_count": len(environment),
        "capabilities_not_known": unknown[:MAX_LISTED], "capabilities_not_known_count": len(unknown),
        **({"gpu_less_batch": gpu_less["status"]} if gpu_less else {}),
        # Taken and not started within its short wait is also what a partition gives that never runs such a batch.
        **({"gpu_less_batch_started": gpu_less["started"]} if gpu_less and "started" in gpu_less else {}),
        # Whether a batch that asks for GPUs was taken as the job will send it (_gpu_route).
        **({"gpu_route": _gpu_route(list(gpu_batches))} if gpu_batches else {}),
    }


# ---- the reduced tree ------------------------------------------------------------------------------------

def _sealed(root, plan):
    """The files every candidate of ``plan`` holds as the seal decides it, read as _reduced reads
    them (execution_readiness._held over the checkout): for scope_baseline.applies, which asks for
    them only where they decide whether a tree is made. () where they cannot be said: the tree is
    then tried, and _reduced says in the seal's own words why none can be made."""
    from . import capability_verification
    from .execution_readiness import _held, _input_names
    executable = {check["name"]: check for check in capability_verification._all_checks(plan)}
    return _held(root, plan, list(executable.values()), _input_names(root, executable.values())) or ()


def _reduced(root, copy, plan):
    """Make ``copy`` (a private copy of the original, as the trial's own tree is one) the reduced
    tree of ``plan``: the original without what the selection removes, made with the stripper of
    a job's scope baseline (scope_baseline.strip, as build calls it), with the files every
    candidate holds left as they are. Those are read as the scope check reads them before any
    baseline exists (execution_readiness._held over the checkout: what the seal would protect for
    the plan's checks and what the manifest carries); the freeze reads them from its baseline, and
    the copy holds the working tree's files where the freeze's tree holds the commit's.
    A job learns from that tree which kept checks fail for the scope, an hour into it and after
    the Submit; the trial makes the same tree before one.

    The tree is no worktree of the repository (build's is one of the job's): the files the
    selection removes are taken out of the copy, the imports that only bring removed code in are
    stripped (scope_baseline.strip, the same reader), and where the copy is a Git checkout the
    result is committed there, as build commits it, so that a check that asks Git sees a clean
    tree. Returns ``(the lists, the report, the project)`` of ``strip``. ValueError where the
    files every candidate holds cannot be said of this plan."""
    from . import capability_verification, scope_baseline
    from .execution_readiness import _held, _input_names
    executable = {check["name"]: check for check in capability_verification._all_checks(plan)}
    names = _input_names(root, executable.values())
    held = _held(root, plan, list(executable.values()), names)
    if held is None:
        # No job of this plan passes its seal as it stands, so there is no tree to make; the host is told why, in
        # the seal's own words, which the readiness audit of a review gives it only after the review is up.
        raise ValueError(_unsealed(root, plan, list(executable.values()), names))
    copy, git = Path(copy), (Path(copy) / ".git").exists()
    if git:
        files = [name for name in scope_baseline._git(copy, "ls-files", "-z").stdout.decode("utf-8", "surrogateescape").split("\0")
                 if name]
    else:
        files = sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*") if path.is_file() or path.is_symlink())
    found, edits, report, project = scope_baseline.strip(copy, files, plan, held)
    for name in found["remove"]:
        path = copy / name
        if path.is_symlink() or path.is_file():
            path.unlink()
            for parent in path.parents:
                if parent == copy or any(parent.iterdir()):
                    break
                parent.rmdir()
    for name, data in edits.items():
        (copy / name).write_bytes(data)
    if git:
        scope_baseline._git(copy, "add", "--all")
        if scope_baseline._git(copy, "diff", "--cached", "--quiet", check=False).returncode:
            scope_baseline._git(copy, "commit", "--quiet", "--no-verify", "-m", "Leave out what the selection removes")
    return found, report, project


def _bound(tree):
    """What a job binds of a tree before and after its recipes (execution._candidate_tree: every
    tracked byte and every file Git does not ignore), or None where the tree cannot be bound (no
    Git checkout, a submodule with files in it): a recipe that changes it prepared no tree a job
    judges (CHANGED_TREE)."""
    from . import execution
    try:
        return execution._candidate_tree(tree) if (Path(tree) / ".git").exists() else None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None


def _unsealed(root, plan, checks, names):
    """Why the files every candidate holds cannot be said of ``plan`` (execution_readiness._held gave none): the
    sentence with which the seal of the contract refuses it (rewrite.protected_files, asked as _held asks it), or
    that the tree's files could not be listed."""
    from . import rewrite
    from .capabilities import carried_paths
    from .repository import collect_snapshot, unlisted
    try:
        taken = collect_snapshot(root, analyze=False)
        if unlisted(taken):
            return "The tree's files could not be listed (Git gave no answer in time): the reduced tree was not made"
        rewrite.protected_files(root, None, plan["inventory"], carried=carried_paths(plan),
                                original={"snapshot": taken, "checks": checks, "verification_inputs": names})
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return ("The contract of this plan would not be sealed, so no job of it passes its freeze and no reduced tree "
                "is made: " + " ".join(str(error).split()))
    return "The files every candidate holds could not be said of this plan: the reduced tree was not made"


def _scope(plan, made, items, there, shown):
    """What a trial says of the reduced tree (its record's ``scope``): the tree as the stripper
    reports it, and each sampled check that ran in it (``there``: its items) beside what the same
    check showed on the original (``items``; ``shown``: for each what a comparison reads of that
    run, its ``cases`` by name where it reported cases, the number of tests its runner said it
    ``ran``, and for an output check the digests of what it ``printed``, _printed).

    ``sound`` is the scope baseline's own: whether a check that fails in the tree can be said to
    fail for the scope (no kept file is left that cannot be imported there, and every kept file
    was read), with ``unread`` (the files, MAX_LISTED of them) and the boundary violations in
    counts. ``checks``: for each sampled check its outcome ``on_original`` and ``in_reduced_tree``:
    ``passed``, ``failed``, ``not_tried``, or what the freeze of a job counts as failing for the
    scope in a run that ended as a pass (verification.compare_result, in its order):
    ``lost_cases``, cases that passed on the original did not pass or did not run (``lost_cases``,
    the first MAX_LISTED, and ``lost_cases_count``; scope_baseline.lost_cases is asked, as its
    ``failing`` asks it); ``fewer_tests``, the runner itself says that it ran fewer tests than on
    the original (``tests_ran``: the two numbers); ``output_differs``, a check that is compared by
    its output printed something else (``streams``: which of stdout and stderr), the tree's own
    path and addresses apart (_printed), and printed the same in a second run on the original
    (``scope_steady`` on its item, which ``run`` sets). A check that passed on the original and
    failed or showed one of these there is ``fails_for_scope`` and says what its output names as
    missing and which removed capabilities own that (scope_baseline.missing, the job's own
    reader; None where it names nothing the selection removed), with its last lines.

    An output that differs is the scope's only where the original's own output is steady: a
    check that prints a time, its process's number, a port the system chose or a directory it
    made prints something else in any two runs, and a job sets such a check aside
    (``unstable_baseline_output``) and never calls it failing for the scope. Such a row stays as
    its run ended (``passed``) with ``streams`` and ``output_not_judged``: UNSTEADY where the
    original's second run printed something else or did not pass, NOT_REPEATED where that run
    was not made (the trial's time was over, no node). It is no finding and is in no list. Not
    compared at all: an output that was cut, and a scenario's (its cases are).
    ``capabilities`` is the union of those capabilities and ``locked`` the plan's own pins with
    them: what a plan takes as ``locked`` to keep them (the shape of the scope check's
    ``closing``). It decides nothing and stops no submission."""
    from . import scope_baseline
    found, report, project = made
    totals, original = report["totals"], {item["name"]: item for item in items if item["kind"] == "check"}
    rows, named = [], set()
    for item in there:
        name, before = item["name"], original.get(item["name"]) or {}
        output, now = item.pop("scope_output", None), item.pop("scope_cases", None)
        ran, printed = item.pop("scope_ran", None), item.pop("scope_printed", None)
        then, passed_before = shown.get(name) or {}, before.get("outcome") == "passed"
        # A run that ended as a pass (also one of which no case ran: _outcome calls that not tried) may still show
        # less than the original's did: what a job's comparison then calls a regression, in the order it asks.
        both = passed_before and item.get("status") == "passed"
        lost = (scope_baseline.lost_cases({"baseline": {"case_status": then.get("cases")}, "current": {"case_status": now}})
                if both else None) or []
        fewer = both and not lost and type(ran) is int and type(then.get("ran")) is int and ran < then["ran"]
        steady = item.pop("scope_steady", None)
        streams = _streams(then.get("printed"), printed) if both and not lost and not fewer else []
        outcome = ("lost_cases" if lost else "fewer_tests" if fewer else "output_differs" if streams and steady
                   else item["outcome"])
        less = outcome in ("lost_cases", "fewer_tests", "output_differs")
        row = {"name": name, **({"capabilities": item["capabilities"]} if item.get("capabilities") else {}),
               "on_original": before.get("outcome"), "in_reduced_tree": outcome,
               **{key: item[key] for key in ("reason", "cause", "message", "duration_seconds", "exit_code")
                  if item.get(key) is not None and not (less and key == "reason")},
               **({"lost_cases": lost[:MAX_LISTED], "lost_cases_count": len(lost)} if lost else {}),
               **({"tests_ran": {"on_original": then["ran"], "in_reduced_tree": ran}} if fewer else {}),
               **({"streams": streams} if streams else {}),
               # It printed something else there, and that is no finding: the original's own second run printed
               # something else too (the word of a job's comparison for such a check), or there was none to ask.
               **({"output_not_judged": UNSTEADY if steady is False else NOT_REPEATED} if streams and not steady else {})}
        if passed_before and (outcome == "failed" or less):
            missing = scope_baseline.missing(output or "", project, found, plan)
            row.update(fails_for_scope=True, missing=missing, output_tail=item.get("output_tail") or [])
            named.update((missing or {}).get("capabilities") or ())
        rows.append(row)
    failing = [row["name"] for row in rows if row.get("fails_for_scope")]
    pins = [name for name in plan.get("locked") or [] if isinstance(name, str)]
    return {
        "status": "tried" if any(row["in_reduced_tree"] != "not_tried" for row in rows) else "not_tried",
        "sound": report["sound"], "unread": report["unread"][:MAX_LISTED], "unread_count": len(report["unread"]),
        "tree": {key: totals[key] for key in ("removed_source", "removed_resources", "files_changed", "violations",
                                              "violations_at_import") if key in totals} | {"blocking": len(report["blocking"])},
        "checks": rows, "failing": failing[:MAX_LISTED], "failing_count": len(failing),
        "capabilities": sorted(named), "locked": [*pins, *(name for name in sorted(named) if name not in pins)],
    }


def _checked(path, plan, output, found):
    """What a trial is asked for, checked before anything runs or is made (run's refusals): the
    repository's root, its commit, the ``jobs`` directory of the review's state (None for a trial
    that keeps nothing) and where the record is written too (None without ``output``)."""
    from . import capability_verification, workflow
    root = Path(path).expanduser().resolve(strict=True)
    if not isinstance(plan, dict) or not isinstance((plan.get("checks") or {}).get("retained"), list) \
            or not isinstance((plan.get("selection") or {}).get("kept"), list) \
            or not isinstance((plan.get("manifest") or {}).get("checks"), list):  # the checks as a capture runs them (sample)
        raise ValueError("plan must be a capability plan (plan_capabilities)")
    head = workflow._git_head(root)
    if plan.get("git_head") and head and plan["git_head"] != head:
        raise ValueError("The plan was made for commit " + str(plan["git_head"])[:12] + ", and the checkout is at "
                         + head[:12] + ": make the plan again")
    state = Path(found["state_root"]).expanduser().resolve() / "jobs" if found.get("state_root") else None
    if state is not None and state.parent.is_relative_to(root):
        # A trial keeps its copy, its batches and its record there: in the checkout they would be files of the
        # original to the next plan and to the review's snapshot. The review's own refusal (execution.ExecutionController).
        raise ValueError("Execution state must be outside the original repository")
    destination = capability_verification._destination(root, output) if output is not None else None
    return root, head, state, destination


def run(path, plan, *, output=None, allow_execution=False, settings=None, identifier=None, tell=None):
    """Try the checks of ``plan`` (a capability plan of the repository ``path``) before a job is
    submitted, and return the trial's record (see the module docstring). ``settings``: the
    review's own arguments by their names (``check_executor``, ``prepare_checks``,
    ``candidate_checks``, ``installation_checks``, ``installation_python``), ``state_root`` (the
    review's: the record is kept in it, and without it nothing runs on a node), ``python`` (the
    interpreter of an import probe whose capability has no check that starts one) and the two
    limits ``queue_seconds`` and ``run_seconds``.

    ``output``: where the record is written too, by the rule of the tool's other mode
    (capability_verification._destination): a new ``.json`` file, no link, a relative path from
    the repository's root. It replaces nothing.

    Refused (ValueError) only for what the caller named wrongly, before anything runs or is made:
    also a ``state_root`` inside the repository, which a review refuses as well, and an
    ``output`` that is there already. From then on nothing fails the trial: what could not be
    tried says so.

    This waits for all of the trial. The tool a host calls does not (call): its worker runs this
    with the ``identifier`` the call claimed (the trial's id; a new one without) and with
    ``tell``, which is told what the trial has done so far: ``tell(stage, items, **facts)`` with
    the stage it is in ("preparation", "checks", "installation"), the items that have ended, and
    ``where`` its checks run or the ``batch`` that was sent to a node, once they are known."""
    from . import check_executor, check_sandbox, confinement, records, runtime_guard, verification, workflow
    verification._require_execution(allow_execution)
    found = _settings(settings)
    root, head, state, destination = _checked(path, plan, output, found)
    began, identifier = time.monotonic(), identifier or uuid.uuid4().hex
    directory = (state / DIRECTORY / identifier) if state else Path(tempfile.mkdtemp(prefix="nanolize-trial-"))
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings_of = found["check_executor"]
    items, where, gpu_less, queued, ran, broke = [], {}, None, 0.0, 0.0, None

    def say(stage, ended=None, **facts):
        """Tell whoever reads on what the trial has done so far (``tell``). What cannot be told
        (a state that cannot be written) changes nothing of the trial."""
        if tell is not None:
            try:
                tell(stage, items if ended is None else ended, **facts)
            except (OSError, ValueError):
                pass
    gpu_batches = []  # what became of each batch that asks for GPUs (the summary's gpu_route)
    trees = None  # where the items make their temporary trees, as a job's checks do (confinement.scratch)
    # The reduced tree (_reduced), where the plan's selection removes source: what the stripper made of it
    # (``stripped``), and what the trial says of it (``scope``: set here only where the sampled checks do not run in it).
    scope, stripped = None, None
    there, prepared = [], []  # the sampled checks' runs in it, and the recipes' that prepared it
    repeated = []  # the second runs on the original of output checks that printed something else in the reduced tree
    designed, probed = None, []  # what the trial says of designed test files (leaf_test_design.trial_answer), and its runs
    commands = None  # what it says of the manifest's command claims (_commands)
    inputs = None  # what a job's capture would refuse of the checks' inputs in the prepared tree (prepared_inputs)
    bound, altered = None, None  # what a job's guard binds of the tree before the checks (_guarded), and what they changed
    try:
        # From here on as a job's worker: what the items inherit, what the batch's request carries to its node,
        # what the scheduler's commands get and what the items are kept from are a job's, not this server's.
        # And as what runs on the original (check_sandbox.sided): everything the trial starts finds, in a cache
        # directory the manifest declares, the directory of that side, one for all its items (what one compiled
        # the next finds, as the captures of one job do), which is this trial's alone and goes with it.
        with runtime_guard.inheriting_environment(_as_job(state, identifier, root, settings_of)), \
                check_sandbox.sided("original", plan["manifest"]):
            trees = confinement.scratch()
            tree, _, made_at = workflow._installation_copy(root, directory)
            _own_objects(tree, made_at)
            checks, untried = sample(plan, tree, found.get("python"))
            from . import scope_baseline
            # Asked once, with the seal's files where they decide it: a file beside kept code that every candidate
            # holds anyway makes no tree, and no second run of the sampled checks.
            scoped = scope_baseline.applies(plan, lambda: _sealed(root, plan))
            again = [check for check in checks if check["kind"] == "check"] if scoped else []
            reduced = directory / "reduced" / tree.name
            if again:
                # A second copy, taken before a recipe writes into the first: the reduced tree is prepared by
                # the recipes themselves, as a job prepares its scope baseline, not by what they built of the whole.
                try:
                    shutil.copytree(tree, reduced, symlinks=True)
                except (OSError, shutil.Error) as error:  # the trial of the original goes on without it
                    again, scope = [], {"status": "not_made", "message": _said(error)}
            from .capability_verification import with_directories
            delivery = [{"kind": "delivery", **with_directories(plan.get("manifest"), check)} for check in found["candidate_checks"]]
            items.extend(untried)
            say("preparation", sampled=len(untried) + len(checks) + len(delivery) + len(found["prepare_checks"])
                + len(found["installation_checks"]))
            # The recipes, where a job's worker runs them: here, in order, until one does not pass.
            stopped = False
            for recipe in found["prepare_checks"]:
                left = found["run_seconds"] - ran
                if stopped or _job_file(recipe) or left < MIN_ITEM_SECONDS:
                    items.append(_untried("preparation", recipe, EARLIER_FAILED if stopped else JOB_FILE
                                          if _job_file(recipe) else TIME_ENDED))
                    continue
                # A recipe may fetch what the project needs: it keeps the network, as in a job (execution._checks_phase).
                result = trial_items(tree, [{"network": True, **recipe}], left)[0]
                ran += _took(result)
                items.append(_outcome("preparation", recipe, result))
                stopped = items[-1]["outcome"] == "failed"
                say("preparation")
            if found["prepare_checks"] and all(item["outcome"] == "passed" for item in items if item["kind"] == "preparation"):
                # Every recipe ran and passed: the tree is what a job's original is when its baseline is captured.
                # What that capture would refuse of the checks' inputs is asked now, before a check runs here.
                try:
                    inputs = prepared_inputs(tree, plan)
                except (OSError, ValueError, RuntimeError, LookupError, TypeError, subprocess.SubprocessError) as error:
                    inputs = {"status": "not_tried", "reason": type(error).__name__, "refused": [], "refused_count": 0}
            # The probes, the checks and the delivery checks, where the job's checks will run. A sampled check that
            # will run in the reduced tree too keeps its cases by name until the two runs are held together (brief).
            batch = [*({**check, "_keep_cases": True} if check in again else check for check in checks),
                     *(check for check in delivery if not _job_file(check))]
            items.extend(_untried("delivery", check, JOB_FILE) for check in delivery if _job_file(check))
            try:
                # Asked of what a job asks about: its state and the checkout (a checkout on this machine's own disk
                # keeps a job's checks here, whatever storage the state is on), and of the copy the items run in.
                place = check_executor.detect(settings_of, [directory, tree, root], command=_client())
            except check_executor.CheckExecutorUnavailable as error:
                place = {"kind": "unavailable", "reason": _said(error)}
            where = {"kind": place["kind"], "reason": place.get("reason")}
            say("checks", where=where)
            declares = any(check.get("gpus") for check in [*plan["checks"]["retained"], *found["candidate_checks"]])
            if place["kind"] == "slurm" and declares:
                if settings_of.get("gpus"):
                    gpu_less = {"status": "not_needed", "message": "every batch of the job asks for "
                                + str(settings_of["gpus"]) + " GPUs (check_executor gpus)"}
                else:
                    asked = time.monotonic()
                    gpu_less = _gpu_less(settings_of, directory, tree, min(GPU_LESS_WAIT, found["queue_seconds"]))
                    queued += time.monotonic() - asked
            left = found["run_seconds"] - ran
            # Each is watched for what it does to the tree (trial_items), and the tree is bound before them as a
            # job's capture binds its original (_guarded): what they changed is said below (tree_changes).
            bound = _guarded(tree) if batch else None
            plain = [{**{key: value for key, value in check.items() if key not in ("kind", "modules")},
                      **({"_watch": True} if bound is not None else {})} for check in batch]
            silent = (check_executor.UNANSWERED, check_executor.SCHEDULER_SILENT, check_executor.SEVERAL_JOBS)
            if not batch:
                pass
            elif left < MIN_ITEM_SECONDS:
                items.extend(_untried(check["kind"], check, TIME_ENDED) for check in batch)
                gpu_batches = _unsent(plain, "the trial's run time was over before a batch was sent")
            elif place["kind"] == "slurm" and (gpu_less or {}).get("cause") in silent:
                # The scheduler left the empty batch's submission unanswered. The trial's batch would wait as long
                # again for the same, beyond the time the trial may wait in all: it is not sent.
                where["unavailable"] = {"cause": gpu_less["cause"], "message": gpu_less.get("message")}
                items.extend(_untried(check["kind"], check, NO_NODE, **where["unavailable"]) for check in batch)
                gpu_batches = _unsent(plain, gpu_less.get("message"))
            elif place["kind"] == "slurm":
                # As a job sends its checks: by need (check_executor.SlurmExecutor._by_need, asked as for a batch
                # of a job's checks). The items that declare no GPU are one batch, which goes where the job's
                # batches without GPUs go; those that declare some are a batch for each number, the fewest first,
                # which the executor sends as it sends the job's (SlurmExecutor.call: the partition for such
                # batches, the form of the request and the least it asks for, the QOS). Before, a trial was one
                # batch that asked for the most any of its items declares, on the job's partition, and a sample
                # without a check that declares GPUs sent no such batch at all.
                order = sorted(range(len(plain)), key=lambda position: plain[position].get("gpus") or 0)
                parts = check_executor.SlurmExecutor._by_need(check_executor.BY_NEED[0],
                                                              {"checks": [plain[position] for position in order]})
                placed, unanswered = {}, None
                for number, part in enumerate(parts):
                    positions = [order[position] for position in part]
                    needs, left = plain[positions[0]].get("gpus") or 0, found["run_seconds"] - ran
                    results, said = None, None  # ``said``: what the executor answered of a batch that was sent
                    if unanswered is None and left >= MIN_ITEM_SECONDS:
                        asked = time.monotonic()
                        # What a call that reads on is told of this batch: that it was sent, and then what the
                        # executor says of its wait (queued, started), with the scheduler's job.
                        sent = {"number": number + 1, "of": len(parts), "items": len(positions), "gpus": needs}

                        def heard(state, sent=sent, **facts):
                            say("checks", [*items, *placed.values()],
                                batch={**sent, "state": state, **{key: facts[key] for key in ("job", "partition", "waited")
                                                                  if facts.get(key) is not None}})
                        heard("sent")
                        results, said = _on_node(settings_of, place, directory, tree, [plain[position] for position in positions],
                                                 max(10, found["queue_seconds"] - queued), left, heard)
                        spent = sum(_took(result) for result in results or ())
                        ran, queued = ran + spent, queued + max(0.0, time.monotonic() - asked - spent)
                    if results is not None:
                        placed.update((position, _outcome(batch[position]["kind"], batch[position], result))
                                      for position, result in zip(positions, results))
                    elif said is None and unanswered is None:  # the trial's run time was over before this batch
                        placed.update((position, _untried(batch[position]["kind"], batch[position], TIME_ENDED))
                                      for position in positions)
                    else:  # it reached no node, or was not sent to a scheduler that left the batch before it unanswered
                        kept = {key: (said or unanswered).get(key) for key in ("cause", "message")}
                        placed.update((position, _untried(batch[position]["kind"], batch[position], NO_NODE, **kept))
                                      for position in positions)
                    if number == 0 and said is not None:
                        # ``where`` is of the trial's first batch: the one without GPUs where it has one, which
                        # goes where most of the job's batches go. The others are said under ``gpu_route``.
                        where.update({"node": said.get("node")} if results is not None else
                                     {"unavailable": {"cause": said.get("cause"), "message": said.get("message")}})
                    if needs:
                        for position in positions:
                            placed[position]["route"] = GPU_ROUTE
                        gpu_batches.append({
                            "gpus": needs, "items": len(positions),
                            "status": "accepted" if results is not None else (said or {}).get("answer") or "not_tried",
                            **{key: said[key] for key in ("asked", "partition", "cause", "node") if said and said.get(key) is not None},
                            **({} if results is not None else {"message": (said or unanswered or {}).get("message")
                                                               or "the trial's run time was over before this batch"})})
                        if ((gpu_less or {}).get("status") == "refused" and said and said.get("cause") == check_executor.REFUSED
                                and said.get("partition") == settings_of.get("partition")):
                            # The scheduler refused a batch that asks for GPUs on the same partition as well: what it
                            # does not take is something else than a batch without one (an account, a partition, a
                            # QOS), and the question stays open.
                            gpu_less = {**gpu_less, "status": "not_tried", "with_gpus": said["message"]}
                    if results is None and said is not None and said.get("cause") in silent:
                        unanswered = said  # nothing more is sent to a scheduler that leaves a submission unanswered
                    say("checks", [*items, *placed.values()], where=where)
                items.extend(placed[position] for position in range(len(batch)))
            elif place["kind"] == "local":
                # As in a job whose checks run here: one that asks for GPUs does not run on a machine without any.
                here = check_executor.gpu_here()
                runs = [here or not (check.get("gpus") or settings_of.get("gpus")) for check in plain]
                results = iter(trial_items(tree, [check for check, runnable in zip(plain, runs) if runnable], left))
                for check, runnable in zip(batch, runs):
                    items.append(_outcome(check["kind"], check, next(results)) if runnable
                                 else _untried(check["kind"], check, NEEDS_GPU))
                ran += sum(_took(item) for item in items[-len(batch):])
                say("checks")
                gpu_batches = _unsent(plain, "the job's checks run on this machine (" + str(place.get("reason"))
                                      + "): no batch asks a scheduler for GPUs")
            else:
                items.extend(_untried(check["kind"], check, NO_NODE, message=place["reason"]) for check in batch)
                gpu_batches = _unsent(plain, place["reason"])
            if bound is not None:
                after = _guarded(tree)
                if after is not None:
                    altered = tree_changes(bound, after, items)
            # The installation checks, where a job runs them: here, in an environment of their own.
            installation = found["installation_checks"]
            left = found["run_seconds"] - ran
            say("installation" if installation else "checks")
            if installation and left < MIN_ITEM_SECONDS:
                items.extend(_untried("installation", check, TIME_ENDED) for check in installation)
            elif installation:
                # What is left of the trial's time is for the environment's creation and all the steps together
                # (check_installation's ``limit``), not for each step: given it each, three steps ran three times it.
                try:
                    report = workflow.check_installation(root, installation, python_executable=found.get("installation_python"),
                                                         allow_execution=True, manifest=plan.get("manifest"), plan=plan,
                                                         limit=left)
                    rows = {row["name"]: row for row in report.get("results") or []}
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    rows, report = {}, {"error": _said(error)}
                made = report.get("environment_creation") or {}
                ran += made.get("duration_seconds") or 0.0
                ended = made.get("reason") == workflow.TIME_LIMIT  # the trial's time ended at this step, or before it
                said = report.get("error")
                if said is None and made.get("status") not in (None, "passed", "not_run"):
                    # The environment was not made, so no step began and none has a row. What is known of its
                    # creation says why, as one bounded line (_said). The reason its result holds, where it was
                    # never started or did not end by itself (``error``: an interpreter that is not there, a
                    # launcher's refusal; whatever was printed is not the cause then). Else the error it printed:
                    # the last line of its error stream, of its output only where that stream is empty. And where
                    # there is none of these, how it ended.
                    said = _said(next((made[key] for key in ("error", "stderr", "stdout") if _tail(made.get(key))),
                                      "%s: %s, exit code %s" % (made.get("name"), made["status"], made.get("exit_code"))))
                for check in installation:
                    row = rows.get(check["name"])
                    ran += (row or {}).get("duration_seconds") or 0.0
                    ended = ended or (row or {}).get("reason") == workflow.TIME_LIMIT
                    if ended:
                        items.append(_untried("installation", check, TIME_ENDED))
                    elif row is None or row["status"] == "not_run":
                        items.append(_untried("installation", check, EARLIER_FAILED if row else RUNNER_FAILED,
                                              **({"message": said} if said and row is None else {})))
                    else:
                        items.append(_outcome("installation", check, brief(check, row)))
            # The reduced tree, after everything of the original: made with the scope baseline's stripper, prepared
            # by the same recipes, and then the sampled checks in it. All of it takes what the original's items left
            # of the trial's time, and on nodes of its wait, in batches of its own: nothing of the original waits
            # for it or loses time to it.
            if scope is not None:
                pass  # the copy for it could not be made
            elif scoped and (not again or stopped or found["run_seconds"] - ran < MIN_ITEM_SECONDS):
                scope = {"status": "not_tried", "reason": NOT_SAMPLED if not again else EARLIER_FAILED if stopped else TIME_ENDED}
            elif again:
                say("scope_tree")
                try:
                    stripped = _reduced(root, reduced, plan)
                except (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, SyntaxError,
                        RecursionError, subprocess.SubprocessError) as error:
                    scope = {"status": "not_made", "message": " ".join(str(error).split())[:1200] or type(error).__name__}
                recipes = [recipe for recipe in found["prepare_checks"] if not _job_file(recipe)] if stripped is not None else []
                before = _bound(reduced) if recipes else None
                for recipe in recipes:
                    left = found["run_seconds"] - ran
                    result = (trial_items(reduced, [{"network": True, **recipe}], left)[0] if left >= MIN_ITEM_SECONDS
                              else {"name": recipe["name"], "status": "not_run", "reason": TIME_ENDED})
                    ran += _took(result)
                    prepared.append(result)
                    if result["status"] != "passed":
                        # As a job says of a scope baseline its recipes do not prepare: nothing is run in it.
                        ended = result.get("reason") == TIME_ENDED
                        scope, stripped = {"status": "not_tried" if ended else "not_prepared", "recipe": recipe["name"],
                                           **({"reason": TIME_ENDED} if ended else {"output_tail": result.get("output_tail") or []})}, None
                        break
                if stripped is not None and before is not None and _bound(reduced) != before:
                    # A recipe wrote a tracked or unignored file. The freeze judges nothing in such a tree, so the
                    # trial does not either: what a check showed there would be of a tree no job compares.
                    scope, stripped = {"status": "not_prepared", "reason": CHANGED_TREE}, None
            if stripped is not None:
                say("scope_checks")
                tasks = [{**{key: value for key, value in check.items() if key not in ("kind", "modules")},
                          "_keep_cases": True, "_keep_output": SCOPE_OUTPUT, "_trees": [str(reduced), str(tree)]}
                         for check in again]

                def tried(where, tasks, checks):
                    """``tasks`` (of ``checks``, in their order) run in the tree ``where``, as the original's items
                    ran: with what is left of the trial's time and, on nodes, of its wait, in batches by need."""
                    nonlocal ran, queued
                    left = found["run_seconds"] - ran
                    if left < MIN_ITEM_SECONDS:
                        return [_untried(SCOPE, check, TIME_ENDED) for check in checks]
                    if place["kind"] == "slurm":
                        order, placed = sorted(range(len(tasks)), key=lambda position: tasks[position].get("gpus") or 0), {}
                        for part in check_executor.SlurmExecutor._by_need(check_executor.BY_NEED[0],
                                                                          {"checks": [tasks[position] for position in order]}):
                            positions, left = [order[position] for position in part], found["run_seconds"] - ran
                            results, said = None, None
                            if left >= MIN_ITEM_SECONDS:
                                asked = time.monotonic()
                                results, said = _on_node(settings_of, place, directory, where, [tasks[position] for position in positions],
                                                         max(10, found["queue_seconds"] - queued), left)
                                spent = sum(_took(result) for result in results or ())
                                ran, queued = ran + spent, queued + max(0.0, time.monotonic() - asked - spent)
                            for number, position in enumerate(positions):
                                placed[position] = (
                                    _outcome(SCOPE, checks[position], results[number]) if results is not None else
                                    _untried(SCOPE, checks[position], TIME_ENDED) if said is None else
                                    _untried(SCOPE, checks[position], NO_NODE, **{key: said.get(key) for key in ("cause", "message")}))
                        return [placed[position] for position in range(len(tasks))]
                    if place["kind"] == "local":
                        here = check_executor.gpu_here()
                        runs = [here or not (task.get("gpus") or settings_of.get("gpus")) for task in tasks]
                        results = iter(trial_items(where, [task for task, runnable in zip(tasks, runs) if runnable], left))
                        ended = [_outcome(SCOPE, check, next(results)) if runnable else _untried(SCOPE, check, NEEDS_GPU)
                                 for check, runnable in zip(checks, runs)]
                        ran += sum(_took(item) for item in ended)
                        return ended
                    return [_untried(SCOPE, check, NO_NODE, message=place["reason"]) for check in checks]
                there = tried(reduced, tasks, again)
                # An output check that passed in both trees and printed something else in the reduced one. One run
                # on each tree does not say whose the difference is: a check that prints a time, its process's
                # number or a directory it made prints something else in any two runs, and a job, which runs the
                # original three times, sets such a check aside and never calls it failing for the scope. So it
                # is run once more on the original, in the copy its first run was made in, with what is left of
                # the trial's time: only where the original's two runs printed the same is the difference the
                # scope's (_scope).
                first = {item["name"]: item for item in items if item["kind"] == "check"}
                doubted = [position for position, item in enumerate(there)
                           if item.get("status") == "passed" and (first.get(item["name"]) or {}).get("status") == "passed"
                           and _streams((first.get(item["name"]) or {}).get("scope_printed"), item.get("scope_printed"))]
                if doubted:
                    second = tried(tree, [{key: value for key, value in tasks[position].items() if key not in ("_keep_output", "_trees")}
                                          for position in doubted], [again[position] for position in doubted])
                    repeated.extend(second)
                    for position, item in zip(doubted, second):
                        there[position]["scope_steady"] = (
                            None if item.get("status") not in ("passed", "failed") else
                            item["status"] == "passed" and item.get("scope_printed") == first[item["name"]].get("scope_printed"))
            # Whether a designed test file would run at all, where a job of this plan runs its designed files with a
            # test runner that collects files by the project's own patterns (leaf_test_design.trial_probes): a file
            # with one passing test where a designed file stands, and where it is not collected there, at the
            # leaves' other places. After everything else of the original, in a batch of its own, with what is
            # left of the trial's time and wait: the files are in the tree only now, so no sampled check saw
            # them, and nothing of the original waits for them. It is no item of the trial and fails nothing.
            from . import leaf_test_design
            try:
                design = leaf_test_design.trial_probes(plan, tree)
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                design = None  # a plan a design could not read either: the job says so, not the trial
            if design is not None:
                results, untried = None, None
                tasks = [probe["check"] for probe in design["probes"]]
                left = found["run_seconds"] - ran
                if not tasks:
                    pass
                elif left < MIN_ITEM_SECONDS:
                    untried = {"reason": TIME_ENDED}
                else:
                    say("designed_tests")
                    for probe in design["probes"]:
                        target = tree.joinpath(*probe["path"].split("/"))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(probe["text"], encoding="utf-8")
                    if place["kind"] == "slurm":
                        asked = time.monotonic()
                        results, said = _on_node(settings_of, place, directory, tree, tasks,
                                                 max(10, found["queue_seconds"] - queued), left)
                        spent = sum(_took(result) for result in results or ())
                        ran, queued = ran + spent, queued + max(0.0, time.monotonic() - asked - spent)
                        if results is None:
                            untried = {"reason": NO_NODE, **{key: said.get(key) for key in ("cause", "message")}}
                    elif place["kind"] == "local":
                        results = trial_items(tree, tasks, left)
                        ran += sum(_took(result) for result in results)
                    else:
                        untried = {"reason": NO_NODE, "message": place["reason"]}
                probed = list(results or ())
                # What the first build of the tree settles of the compiled leaves (under a CMake shell: which
                # source files the configured build compiles) is asked again now, as a job's design step does
                # after the same build: a leaf no knockout reaches is said before Submit, with its reason.
                try:
                    leaf_test_design.trial_settled(design, plan, tree, results)
                except (OSError, ValueError, LookupError, TypeError, AttributeError):
                    pass  # as before the build: the job says so
                designed = leaf_test_design.trial_answer(design, results, untried)
                # For each compiled language whose file built against the original: the same file in a tree that
                # holds what a candidate holds, with every file added that its build names and the tree lacks
                # (leaf_test_design.edition_rounds). A job stops at the first of them, before any designer; the
                # trial lists them all, so that a host carries them in one step. No item of the trial either.
                for position, entry in enumerate(designed.get("compiled") or ()):
                    probe = next((probe for probe in design["probes"] if probe.get("language") == entry.get("language")), None)
                    if entry.get("designed") is not True or probe is None:
                        continue
                    say("designed_tests")
                    answer, spent, waited = _edition(plan, root, tree, made_at, directory, probe, place, settings_of, found,
                                                     max(10, found["queue_seconds"] - queued), found["run_seconds"] - ran)
                    ran, queued = ran + spent, queued + waited
                    designed["compiled"][position] = leaf_test_design.edition_answer(entry, answer)
            # The project's own benchmark commands, last and with their own time (_commands): each once with its
            # build, on the original and in the reduced tree. No item of the trial, and nothing of it fails one.
            from . import performance_commands
            if performance_commands.declared(plan.get("manifest")):
                say("performance_commands")
                usable = stripped is not None and (reduced / ".git").exists()
                absent = ({"status": "not_needed"} if not scoped else
                          {"status": "not_tried", "reason": (scope or {}).get("status") or "not_made"})
                _whole_objects(root, tree, made_at)  # the commit whole, as a job's original has it: what is exported
                commands = _commands(plan, found, settings_of, place, directory, tree, made_at, reduced if usable else None,
                                     absent, max(10, found["queue_seconds"] - queued))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        # The copy could not be made, a folder could not be written: the trial ends with what it has, and says so.
        broke = type(error).__name__ + ": " + _said(error)
    finally:
        shutil.rmtree(directory / "source", ignore_errors=True)  # the copy of the original: only the record stays
        shutil.rmtree(directory / "reduced", ignore_errors=True)
        shutil.rmtree(directory / "gpu-less", ignore_errors=True)
        confinement.release_scratch(trees)  # empty by now: each item's own places went with it
    # What ran in the reduced tree is the trial's ``scope``: no item of it, and no failure of the original's.
    # The staging of everything that ran, there too, is staging: none of it is the commands' time.
    timed = [*items, *there, *prepared, *repeated, *probed]
    staging = sum(item.get("staging_seconds") or 0.0 for item in timed)
    shown = {item["name"]: {key: item.pop("scope_" + key, None) for key in ("cases", "ran", "printed")}
             for item in items if item["kind"] == "check"}
    if stripped is not None:
        scope = _scope(plan, stripped, items, there, shown)
    summary = {**summarize(items, gpu_less, gpu_batches, checks_of(plan)), **without_python(plan, items),
               # Only of a trial whose recipes prepared its tree: the checks whose inputs a job's capture would refuse there.
               **({"checks_inputs_refused": [entry["check"] for entry in inputs["refused"]],
                   "checks_inputs_refused_count": inputs["refused_count"]} if inputs is not None else {}),
               # Only where the tree could be bound: the checks that changed the tree they ran in (tree_changes).
               **({"checks_changing_tree": altered["checks"], "files_changed_by_checks": altered["files_count"]}
                  if altered is not None else {})}
    record = {
        "schema_version": 1, "operation": "check_trial", "trial_id": identifier, "created_at": _now(),
        "repository": str(root), "git_head": head, "manifest_sha256": plan.get("manifest_sha256"),
        # skipped: nothing was tried (no node in time, nothing to sample); partial: some of it was not.
        "status": ("skipped" if summary["not_tried"] == summary["items"] else
                   "partial" if summary["not_tried"] or broke else "completed"),
        "where": where, "limits": {name: found[name] for name in LIMITS},
        # The items' commands, and beside them what their staging took: both went from the trial's run_seconds.
        "queue_duration_seconds": round(queued, 1), "run_duration_seconds": round(ran - staging, 1),
        **({"staging_duration_seconds": round(staging, 1)} if any("staging_seconds" in item for item in timed) else {}),
        "duration_seconds": round(time.monotonic() - began, 1),
        **({"gpu_less_batch": gpu_less} if gpu_less else {}), **({"error": broke} if broke else {}),
        # Only of a trial whose recipes all passed: what the capture of a job's baseline would refuse of the checks'
        # inputs in the tree they prepared (prepared_inputs), each check with the links and the capture's sentence.
        **({"prepared_inputs": inputs} if inputs is not None else {}),
        # Only where the tree could be bound (a Git checkout): what the checks changed of the tree they ran in, by
        # the comparison a job's capture makes of its original, each file with the checks that changed it.
        **({"tree_changes": altered} if altered is not None else {}),
        # Only of a plan whose selection removes source: what the sampled checks showed in the reduced tree.
        **({"scope": scope} if scope is not None else {}),
        # Only of a plan whose job would run its designed test files with a test runner that collects files by the
        # project's own patterns: whether such a file is collected, and where (leaf_test_design.trial_answer).
        **({"designed_tests": designed} if designed is not None else {}),
        # Only of a manifest that declares command claims: each run once with its build, on the original and in
        # the reduced tree, and what one comparison of a candidate will take (_commands).
        **({"performance_commands": commands} if commands is not None else {}),
        "summary": summary, "items": items,
        "limitations": [
            "A sample: one import probe and one retained check for each selected capability, and one check for each "
            "number of GPUs that checks declare (" + str(MAX_GPU_SAMPLED) + " beside the others at most). What was not "
            "sampled was not tried.",
            "An import probe finds a module that does not import; it does not find a version conflict or an "
            "import that a function makes when it is called. It imports the first " + str(PROBE_MODULES) + " modules of "
            "a capability (its item says how many: modules); those beyond are an item of their own that was not tried.",
            "peak_rss_mb is the largest resident set of one process of an item; an item that runs several "
            "processes at once needs more.",
            "The node that ran the trial is not kept for the job: the job's first batch waits in the queue again.",
        ],
    }
    if state is not None:
        record["record_path"] = str(directory / RECORD)
        records.write_json(directory / RECORD, record)
    else:
        shutil.rmtree(directory, ignore_errors=True)
    if destination is not None:
        records.write_json(destination, record)
    return record


# ---- the call that answers within a bound ----------------------------------------------------------------

READ_ON = ("The trial runs in a worker of its own, which no call ends. Call capture_capability_baseline again with the "
           "same arguments and this id as trial_id in the trial object: that call reads on and sends nothing again, "
           "and it returns the trial's record once the trial has ended.")
ALREADY = ("A trial of this request (the same plan with its selection, and the same settings) already runs in this "
           "state, and this call sent nothing: no second batch goes out beside it. ")
INTERRUPTED = ("The worker that ran this trial ended before it wrote a record (reason: stopped, it was asked to end; "
               "worker_gone, it was no longer there): nothing of it counts, and what it had done is listed as it was "
               "last told. Call again without trial_id to make a new trial.")
STOPPED, GONE = "stopped", "worker_gone"  # why a trial is interrupted (its state's and its answer's ``reason``)


def _read(path):
    """A file of a trial's folder, or None where there is none that can be read."""
    from .records import read_object
    return read_object(path, None)


def _save(path, value):
    """Replace a file of a trial's folder at once: a call that reads on never reads half of one."""
    temporary = path.with_name("." + path.name + "." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _home(state):
    """The folder that holds a trial's folder: the review's (``state``: its ``jobs`` directory),
    or, for a trial that keeps nothing (no state_root), one of this account alone in the system's
    temporary directory, where the trial's folder stays until its record was read once. A folder
    of that name that is another account's, a link or open to others is refused."""
    if state is not None:
        return state / DIRECTORY
    home = Path(tempfile.gettempdir()) / ("nanolize-trials-" + str(os.getuid()))
    home.mkdir(mode=0o700, exist_ok=True)
    found = home.lstat()
    if home.is_symlink() or found.st_uid != os.getuid() or found.st_mode & 0o077:
        raise OSError("The folder for trials without a state_root is not this account's own: " + str(home))
    return home


def _elsewhere(status):
    """Whether the trial was claimed, and so its worker started, where this process cannot see it:
    on another machine that shares the state, or in another PID namespace."""
    from .execution_backends import machine
    return isinstance(status.get("machine"), dict) and status["machine"] != machine()


def _lost(status):
    """Whether a trial that its state calls running has no worker any more: the worker it names is
    gone, or none put its name there within LAUNCH_SECONDS of the claim. Where the worker cannot
    be seen (_elsewhere) only time says so: ELSEWHERE_SECONDS after its two limits have passed.
    Except on this host after it was started again (the same name, another boot id): a worker
    does not outlive its host's restart, so such a trial is lost at once and holds no new one up."""
    from .execution_backends import machine, process_matches
    age = time.time() - status.get("claimed_epoch", 0)
    if _elsewhere(status):
        recorded, here = status["machine"], machine()
        if recorded.get("host") == here["host"] and recorded.get("boot_id") and here["boot_id"] \
                and recorded["boot_id"] != here["boot_id"]:
            return True  # this host was started again since the claim: no process of before lives, the worker neither
        limits = status.get("limits") if isinstance(status.get("limits"), dict) else {}
        most = sum(limits[name] if type(limits.get(name)) in (int, float) else high for name, (_, high) in LIMITS.items())
        return age > most + ELSEWHERE_SECONDS
    if status.get("worker"):
        return not process_matches(status["worker"])
    return age > LAUNCH_SECONDS


def _closed(directory, status, how, **more):
    """End the trial in ``directory`` in its state: ``how`` is "finished" (its record is written),
    "interrupted" (its worker is gone, or was stopped) or "failed" (the trial itself refused or
    broke: ``refusal`` or ``error``)."""
    closed = {**status, "status": how, "finished_at": _now(), **more}
    _save(directory / STATE, closed)
    return closed


def _status(directory, locked=False):
    """The state of the trial in ``directory``, None where there is none. A running one whose
    worker is gone is closed here as interrupted, under the lock of the trials' folder
    (``locked``: the caller holds it): its state never says for ever that it runs."""
    from .execution_backends import file_lock
    status = _read(directory / STATE)
    if status is None or status.get("status") != "running" or not _lost(status):
        return status
    with contextlib.nullcontext() if locked else file_lock(directory.parent / CLAIM, timeout=LOCK_SECONDS):
        status = _read(directory / STATE)
        if status is not None and status.get("status") == "running" and _lost(status):
            status = _closed(directory, status, "interrupted", reason=GONE)
    return status


def _request(root, plan, found):
    """What identifies a trial's request: the repository, the plan itself (its digest, as a
    baseline holds it: the manifest, the commit and the selection) and every setting that changes
    what the trial runs (``found``: the validated settings, without those of the call). A call for
    the same request finds the trial that runs; one for another plan, another selection or other
    settings is another trial."""
    from .capability_verification import plan_digest
    from .records import digest
    return digest({"repository": str(root), "plan": plan_digest(plan),
                   "settings": {key: value for key, value in found.items() if key not in CALL_SETTINGS}})


def _running(home, request):
    """The folder and the state of a trial of the request ``request`` (_request) that runs in
    ``home``, or None. Asked under the lock of ``home``."""
    try:
        folders = sorted(folder for folder in home.iterdir() if _ID.match(folder.name))
    except OSError:
        return None
    for folder in folders:
        status = _status(folder, locked=True)
        if status is not None and status.get("status") == "running" and status.get("request_sha256") == request:
            return folder, status
    return None


def _so_far(status):
    """What the state of a trial says it has done: its stage, where its checks run (the node once
    a batch ran there), the batch that was sent last and what became of it (sent, queued,
    started, with the scheduler's job), how many items it has in all (``sampled``), and of those
    that ended how many ended in which way, with the last MAX_LISTED of them by name."""
    ended = [item for item in status.get("ended") or [] if isinstance(item, dict)]
    outcomes = {}
    for item in ended:
        outcomes[str(item.get("outcome"))] = outcomes.get(str(item.get("outcome")), 0) + 1
    return {"stage": status.get("stage"),
            **{key: status[key] for key in ("where", "batch", "sampled") if status.get(key) is not None},
            "ended": {"items": len(ended), **outcomes}, "items": ended[-MAX_LISTED:]}


def _answer(directory, status, kept):
    """What a call returns of the trial in ``directory``: its record once it has ended, what it
    has done so far while it runs or where its worker was lost, and its own refusal as one. A
    trial that keeps nothing (``kept`` false) leaves its folder with the answer that ends it."""
    from .records import read_json
    how = status.get("status")
    if how != "running" and not kept:
        record = read_json(directory / RECORD) if how == "finished" else None
        shutil.rmtree(directory, ignore_errors=True)
    elif how == "finished":
        record = read_json(directory / RECORD)
    if how == "finished":
        return record
    if how == "failed" and status.get("refusal"):
        raise ValueError(status["refusal"])
    if how == "failed":
        raise RuntimeError("The trial's worker ended with " + str(status.get("error") or "an error")
                           + (" (what it printed: " + str(directory / LOG) + ")" if kept else ""))
    return {"schema_version": 1, "operation": "check_trial", "trial_id": status.get("id"), "status": how,
            "created_at": status.get("claimed_at"), "repository": status.get("repository"),
            "git_head": status.get("git_head"), "manifest_sha256": status.get("manifest_sha256"),
            "limits": status.get("limits"),
            "elapsed_seconds": round(max(0.0, time.time() - status.get("claimed_epoch", time.time())), 1),
            **_so_far(status), **({"record_path": str(directory / RECORD)} if kept and how == "running" else {}),
            # Of an interrupted one: why (STOPPED or GONE) and when it was found so.
            **({key: status[key] for key in ("reason", "finished_at") if status.get(key) is not None}
               if how != "running" else {}),
            "next_step": READ_ON if how == "running" else INTERRUPTED}


def _await(directory, wait, kept):
    """Wait for the trial in ``directory`` at most ``wait`` seconds (0: until it has ended), then answer."""
    deadline = time.monotonic() + wait if wait else None
    while True:
        status = _status(directory)
        if status is None:
            raise ValueError("The trial's folder is gone: " + str(directory))
        if status.get("status") != "running" or (deadline is not None and time.monotonic() >= deadline):
            _reap()
            return _answer(directory, status, kept)
        time.sleep(POLL_SECONDS)


_WORKERS = []  # the workers this process started that have not been seen to end


def _reap():
    """Take the exit of every worker of this process that has ended: a long-lived server keeps none
    of them as a defunct process."""
    _WORKERS[:] = [worker for worker in _WORKERS if worker.poll() is None]


def _launch(directory):
    """Start the detached worker of a claimed trial (_work). It outlives the call, and the server
    that started it: a client that gave the call up, or a server that was restarted, finds the
    trial where it is. It starts from this process's environment and directory, as the trial
    did while the server ran it itself (what its items get is a job worker's either way: _as_job),
    with this source first on its import path; -P keeps the directory it starts in off that path."""
    _reap()
    source = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent.parent), os.environ.get("PYTHONPATH")]))
    with (directory / LOG).open("ab", buffering=0) as log:
        _WORKERS.append(subprocess.Popen(
            [sys.executable, "-P", "-m", "nanolize.check_trial", "--worker", str(directory)],
            env={**os.environ, "PYTHONPATH": source}, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True))


def call(path, plan, *, output=None, allow_execution=False, settings=None):
    """What the tool answers that is asked for a trial (mcp_server.capture_capability_baseline with
    ``trial``): the trial's record where the trial ended within ``wait_seconds`` of the call
    (a setting of the call; WAIT_SECONDS without one, 0 for no bound), and else that it runs:
    ``status`` "running", its ``trial_id``, where its record will be, and what it has done so far
    (_so_far). The trial is run by a detached worker (_work) under the limits ``run`` has, so a
    call that was given up by its client changes nothing of it.

    With ``trial_id`` the call reads on: it starts nothing, needs no authorization, and answers
    the same way for the trial of that id in the same state (``state_root``; without one, a
    trial that keeps nothing, which is gone once its record was read). A trial whose worker is
    gone without a record is "interrupted", never running for ever (_status).

    Without ``trial_id`` it claims a new trial, under the lock of the state's trials. Where a
    trial of the same request runs there already (_request: the same plan with its selection
    and the same settings), nothing is claimed and nothing is sent: the answer is that trial's,
    with ``sent`` false and the sentence that says so. A call for another plan, another
    selection or other settings is another request and gets a trial of its own, beside the one
    that runs: a host that corrected what the first trial showed does not wait for it.
    What ``run`` refuses is refused here, before a worker is started."""
    from . import verification
    from .execution_backends import file_lock, machine
    found = _settings(settings)
    wait, asked = found["wait_seconds"], found.get("trial_id")
    if asked is not None:
        root = Path(path).expanduser().resolve(strict=True)
        state = Path(found["state_root"]).expanduser().resolve() / "jobs" if found.get("state_root") else None
        directory = _home(state) / asked
        status = _status(directory)
        if status is None:
            # A trial that no worker ran (one made before trials had workers) has its record and no state.
            from .records import read_json
            try:
                record = read_json(directory / RECORD)
            except (OSError, ValueError):
                record = None
            if isinstance(record, dict) and record.get("operation") == "check_trial" and record.get("repository") == str(root):
                return record
        if status is None or status.get("repository") != str(root):
            raise ValueError("No trial " + asked + " of this repository is "
                             + ("in this state" if state is not None else "known without a state_root (a trial that "
                                "keeps nothing is gone once its record was read)") + ": call without trial_id to make one")
        return _await(directory, wait, state is not None)
    verification._require_execution(allow_execution)
    root, head, state, _ = _checked(path, plan, output, found)
    asked_for = {key: value for key, value in (settings if isinstance(settings, dict) else {}).items()
                 if key not in CALL_SETTINGS}
    if state is not None:
        asked_for["state_root"] = str(state.parent)  # as this process reads it, whatever directory the worker starts in
    if state is not None:
        found["state_root"] = str(state.parent)
    request = _request(root, plan, found)
    home = _home(state)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(home / CLAIM, timeout=LOCK_SECONDS):
        running = _running(home, request)
        if running is None:
            identifier = uuid.uuid4().hex
            directory = home / identifier
            directory.mkdir(mode=0o700)
            _save(directory / REQUEST, {"path": str(root), "plan": plan, "output": output, "settings": asked_for})
            status = {"schema_version": 1, "id": identifier, "status": "running", "stage": "starting",
                      "claimed_at": _now(), "claimed_epoch": time.time(), "machine": machine(), "repository": str(root),
                      "git_head": head, "manifest_sha256": plan.get("manifest_sha256"), "request_sha256": request,
                      "limits": {name: found[name] for name in LIMITS}, "kept": state is not None}
            _save(directory / STATE, status)
    if running is not None:
        return {**_answer(running[0], running[1], state is not None), "sent": False,
                "next_step": ALREADY + READ_ON}
    try:
        _launch(directory)
    except BaseException:
        with file_lock(home / CLAIM, timeout=LOCK_SECONDS):
            _closed(directory, status, "failed", error="the trial's worker could not be started")
        raise
    return _await(directory, wait, state is not None)


def _work(directory):
    """The trial of the folder ``directory``, as its detached worker runs it: it puts its name on
    the state, runs the trial with the id that was claimed (run) and tells the state what the
    trial has done so far, and ends the state when the record is written. A trial that was
    closed before this worker came up, or that another worker has, is left alone. What was asked
    (the plan) goes once it is read: the folder keeps the record, not the request."""
    from . import records
    from .execution_backends import file_lock, process_identity
    directory = Path(directory)
    with file_lock(directory.parent / CLAIM, timeout=LOCK_SECONDS):
        status, request = _read(directory / STATE), _read(directory / REQUEST)
        if status is None or request is None or status.get("status") != "running" or status.get("worker"):
            return
        status["worker"] = process_identity(os.getpid())
        _save(directory / STATE, status)
    (directory / REQUEST).unlink(missing_ok=True)

    def tell(stage, items, **facts):
        status.update(stage=stage, ended=[{key: item.get(key) for key in ("kind", "name", "outcome")} for item in items],
                      **facts)
        _save(directory / STATE, status)
    try:
        record = run(request["path"], request["plan"], output=request.get("output"), allow_execution=True,
                     settings=request.get("settings"), identifier=status["id"], tell=tell)
        if not status.get("kept"):
            records.write_json(directory / RECORD, record)  # the trial kept nothing: the worker's folder holds it for one read
    except ValueError as error:
        _closed(directory, status, "failed", refusal=str(error))  # what run refuses, as the call that reads on says it
    except SystemExit:
        _closed(directory, status, "interrupted", reason=STOPPED)
        raise
    except BaseException as error:
        _closed(directory, status, "failed", error=type(error).__name__ + ": " + _said(error))
        raise
    else:
        _closed(directory, status, "finished")


def _stopped(*_):
    """The worker was asked to end (SIGTERM: nanolize stop finds it by its command line, stop.WORKERS):
    it ends as a Python process ends, so that what the trial waits in ends with it (an item's
    process, a batch's wait) and the trial is closed as interrupted (_work)."""
    raise SystemExit(143)


def counts(found):
    """What the latest trial of a commit found (``found``: latest's answer), in counts and nothing
    else, for a record that is public (a delivery's result): whether it was skipped or partial and
    where it ran, how many items it tried and how each kind ended, how many modules did not
    import, how many checks failed for a missing module, how many cases were skipped, and what
    the scheduler answered to a batch without a GPU. No module, no check, no reason: the trial's
    own record and the review's receipt name those, to their owner."""
    summary = found.get("summary") or {}
    asked = (found.get("gpu_less_batch") or {}).get("status") or summary.get("gpu_less_batch")

    def number(value):
        return value if type(value) is int else 0
    return {"status": found.get("status"), "where": found.get("where"),
            **{key: number(summary.get(key)) for key in ("items", "passed", "failed", "not_tried")},
            "modules_not_imported": number(summary.get("modules_not_imported_count")),
            "checks_failed_for_missing_module": number(summary.get(
                "checks_failed_for_missing_module_count", len(summary.get("checks_failed_for_missing_module") or []))),
            "skipped_cases": number((summary.get("skipped_cases") or {}).get("cases")),
            **({"gpu_less_batch": asked} if isinstance(asked, str) else {})}


CARRIED_SECONDS = 900  # the most the import probes of one candidate's carried modules take, in all
GUARDS = ("a carried module that imports in the original and no longer imports beside the rewritten code (a name it "
          "uses is gone); not a name that is still there and behaves differently")


def _import_answers(tree, groups, deadline):
    """Import the modules of ``groups`` ({(interpreter, a check's environment as JSON text): [module]})
    in ``tree``: every one, MAX_MODULES in one interpreter, until ``deadline`` (on the monotonic
    clock; a probe that began before it ends by its own limit). Returns {module: None where it
    imported, else what its import said (the probe's entry)} for the modules whose probe gave its
    answer. A module that is not in it was not probed: no interpreter, the time was over, or its
    probe did not end by itself (it ran into its limit, could not start, or a module ended the
    interpreter)."""
    from . import verification
    answers = {}
    for (interpreter, env), modules in sorted(groups.items(), key=lambda item: str(item[0])):
        modules = sorted(set(modules)) if interpreter is not None else []
        for start in range(0, len(modules), MAX_MODULES):
            if time.monotonic() >= deadline:
                return answers
            part = modules[start:start + MAX_MODULES]
            check = verification._checks([{"name": "carried-imports", "argv": [interpreter, "-c", _PROBE, *part],
                                           "timeout": PROBE_TIMEOUT, **({"env": json.loads(env)} if json.loads(env) else {})}])[0]
            said = brief(check, verification._run_check(Path(tree), check))
            # A list that brief cut (more failures than it lists; not with MAX_MODULES in a probe) is no answer.
            if "not_imported" in said and "not_imported_count" not in said:
                failed = {entry["module"]: entry for entry in said["not_imported"]}
                answers.update({module: failed.get(module) for module in part})
    return answers


def _on_original(repository, commit, groups, deadline):
    """What the modules of ``groups`` do in the original, imported as _import_answers imports them:
    in the files of ``commit`` as ``repository`` holds them, written for these imports alone into
    a directory of the job's scratch (the original's source: confinement.scratch) and removed
    after them. The source alone, without what a preparation built beside it, on either job
    layout: a module that needs a build then does not import there, and is not held against the
    rewritten code. {} where the commit cannot be written (the repository has no such commit, a
    git command that did not end)."""
    from . import confinement
    from .execution import WORKER_STOPS
    from .repository import write_commit_tree
    try:
        with tempfile.TemporaryDirectory(prefix="nanolize-carried-", dir=confinement.scratch()) as directory:
            write_commit_tree(Path(repository), commit, Path(directory) / "tree",
                              timeout=max(1.0, deadline - time.monotonic()), project_only=True)
            return _import_answers(Path(directory) / "tree", groups, deadline)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, WORKER_STOPS):
            raise  # the worker's own stop, raised while a probe ran: no answer of the probe
        return {}


def carried_imports(plan, tree, repository=None, seconds=CARRIED_SECONDS):
    """An import probe of the carried Python modules in ``tree``, a candidate of ``plan``, held
    against the original: the files the manifest carries are the original's there, beside code
    that authors rewrote, and nothing else of a job runs them together where their capability
    has no valid test. Each module is imported by the interpreter and with the environment of a
    check of the capability that owns its file (else of the plan's first check that starts an
    interpreter), here, where the job's worker runs, once: every module (_import_answers), for
    ``seconds`` at most.

    A module that does not import in ``tree`` is imported the same way in the original
    (_on_original: the plan's commit as ``repository`` holds it, for ``seconds`` more at most),
    and only one that imports there is the rewritten code's doing (``not_imported``). A
    capability is carried because its code does not import in the test environment, because it
    needs a GPU's libraries, or because it is compiled code (three of the reasons to carry): such
    a module imports nowhere here, and before it was reported as broken by the rewrite, of a tree
    in which nothing was rewritten. It is listed apart (``not_imported_on_original``, with what
    the original's import said under ``original``) and says nothing of the candidate. A module
    the original could not be asked about (no ``repository``, a commit that cannot be written, the
    time was over) is ``not_compared``: neither a failure nor a pass.

    Returns None when no carried file is a module such a check can import, else
    ``{"modules", "imported", "not_imported", "not_imported_on_original", "not_compared": [each
    {"module", "capability", "error", "missing", "message"}], "not_probed", "status", "guards"}``.
    ``not_probed`` counts the modules no probe answered for (the time was over, their probe did
    not end by itself, no interpreter). ``status``: failed when a module in ``not_imported``;
    else not_tried when no probe answered; else partial while a module was not probed or not
    compared, since a probe of some modules is no pass of all of them (before, a probe took the
    first 20 modules of each interpreter and said passed: of 31 carried modules the 25th was
    broken and nothing said so); else passed. It finds a name that is gone. It does not find a
    name that is still there and behaves differently (GUARDS)."""
    from .capabilities import carried_paths
    carried = [name for name in carried_paths(plan) if name.endswith(".py")]
    kept, retained = set(plan["selection"]["kept"]), plan["checks"]["retained"]
    owner = {name: node["id"] for node in reversed(plan["capabilities"]) if node["id"] in kept
             for name in node.get("files") or []}
    fallback = next((check for check in retained if _python(check)), None)
    groups, owners = {}, {}
    for name in carried:
        own = [check for check in retained if owner.get(name) in (check.get("capabilities") or []) and _python(check)]
        like = own[0] if own else fallback
        module = module_of(name, _import_roots(like or {}), tree)
        if module is None:
            continue
        owners[module] = owner.get(name)
        key = (_python(like) if like else None, json.dumps((like or {}).get("env") or {}, sort_keys=True))
        groups.setdefault(key, []).append(module)
    if not owners:
        return None
    answers = _import_answers(tree, groups, time.monotonic() + seconds)
    failed = {module: entry for module, entry in answers.items() if entry is not None}
    there = {}
    if failed and repository is not None and plan.get("git_head"):
        again = {key: [module for module in modules if module in failed] for key, modules in groups.items()}
        there = _on_original(repository, plan["git_head"], {key: modules for key, modules in again.items() if modules},
                             time.monotonic() + seconds)

    def listed(keep, original=False):
        return [{"capability": owners.get(module), **entry,
                 **({"original": {key: value for key, value in there[module].items() if key != "module"}} if original else {})}
                for module, entry in sorted(failed.items()) if keep(module)]
    broken = listed(lambda module: module in there and there[module] is None)
    unheld = listed(lambda module: module not in there)
    left = len(owners) - len(answers)
    return {"modules": len(owners), "imported": len(answers) - len(failed), "not_imported": broken,
            "not_imported_on_original": listed(lambda module: there.get(module) is not None, original=True),
            "not_compared": unheld, "not_probed": left,
            "status": "failed" if broken else "not_tried" if not answers else "partial" if left or unheld else "passed",
            "guards": GUARDS}


def latest(state, repository, head, manifest=None, before=None):
    """What the latest trial of the commit ``head`` of ``repository`` found, as a review's receipt
    and a job's result carry it: its id, when it was made, its status, where it ran, its summary and
    the path of its record. None without one. ``state``: a controller's state directory (the
    ``jobs`` directory of a review's state). ``manifest``: the digest of the manifest the asker
    plans by (a plan's ``manifest_sha256``); a trial of another manifest (other checks, other
    capabilities) is then no trial of it. A job's delivery asks so, with the manifest its owner
    reviewed: the counts of a trial under another manifest would read as the job's own. Not what
    else changed since: a test environment that was repaired is the same to this, and the answer
    says when the trial was made. ``before`` (a time as a record states one): only a trial made no
    later counts, and one whose time cannot be read does not. A job asks so, with the time it was
    submitted: another review of the same commit and manifest in the same state may try again
    while the job runs, and that is no trial "before the review" of this job."""
    from .records import read_json

    def when(text):
        try:
            return datetime.fromisoformat(str(text))
        except ValueError:
            return None

    def later(record):
        try:
            return when(before) is None or when(record.get("created_at")) is None or when(record["created_at"]) > when(before)
        except TypeError:  # one of the two times names no zone: they cannot be held against each other
            return True
    best = None
    try:
        folders = sorted(Path(state, DIRECTORY).iterdir())[:MAX_TRIALS]
    except OSError:
        return None
    for folder in folders:
        try:
            record = read_json(folder / RECORD)
        except (OSError, ValueError):
            continue
        if (record.get("operation") == "check_trial" and record.get("repository") == str(repository)
                and record.get("git_head") == head and isinstance(record.get("summary"), dict)
                and (manifest is None or record.get("manifest_sha256") == manifest)
                and (before is None or not later(record))
                and (best is None or str(record.get("created_at")) >= str(best.get("created_at")))):
            best = record
    if best is None:
        return None
    return {"trial_id": best.get("trial_id"), "created_at": best.get("created_at"), "status": best.get("status"),
            "where": (best.get("where") or {}).get("kind"), "summary": best["summary"],
            **({"gpu_less_batch": best["gpu_less_batch"]} if isinstance(best.get("gpu_less_batch"), dict) else {}),
            # The checks whose inputs a job's capture would refuse in the tree the trial's recipes prepared, each
            # with the links and the capture's sentence (prepared_inputs): what the review's readiness then says.
            **({"prepared_inputs": {key: best["prepared_inputs"][key] for key in ("status", "reason", "refused", "refused_count")
                                    if key in best["prepared_inputs"]}}
               if isinstance(best.get("prepared_inputs"), dict) else {}),
            # And what its checks changed of the tree they ran in (tree_changes): a job's capture ends for it.
            **({"tree_changes": {key: best["tree_changes"][key] for key in ("status", "files", "files_count", "checks")
                                 if key in best["tree_changes"]}}
               if isinstance(best.get("tree_changes"), dict) else {}),
            # What its sampled checks showed in the reduced tree, in brief: the record names each check.
            **({"scope": {key: best["scope"][key] for key in ("status", "reason", "recipe", "message", "sound", "failing",
                                                              "failing_count", "capabilities", "locked") if key in best["scope"]}}
               if isinstance(best.get("scope"), dict) else {}),
            # What it says of the selection's leaves of compiled languages, in brief: for each language whether a
            # job designs for them and, where it does not for want of files in a candidate's tree, how many files
            # the manifest has to carry and which, as a host reads them (the record has every path).
            **({"designed_tests": {"compiled": [
                {**{key: entry[key] for key in ("language", "designed", "reason") if key in entry},
                 **({"leaves": len(entry["leaves"])} if isinstance(entry.get("leaves"), list) else {}),
                 **({"carry": len(entry["edition"]["carry"]), "carry_shown": entry["edition"]["carry_shown"][:MAX_LISTED],
                     **({"unresolved": True} if entry["edition"].get("unresolved") else {})}
                    if isinstance(entry.get("edition"), dict) and entry["edition"].get("carry") else {})}
                for entry in best["designed_tests"]["compiled"][:MAX_LISTED] if isinstance(entry, dict)]}}
               if isinstance(best.get("designed_tests"), dict) and isinstance(best["designed_tests"].get("compiled"), list) else {}),
            # What its run of the manifest's command claims showed, in brief: how each side of each claim ended
            # and what one comparison of a candidate will take; the record has the builds, the numbers and the tails.
            **({"performance_commands": _commands_brief(best["performance_commands"])}
               if isinstance(best.get("performance_commands"), dict) else {}),
            "record_path": str(Path(state, DIRECTORY, str(best.get("trial_id")), RECORD))}


def _commands_brief(found):
    """What a receipt carries of a trial's ``performance_commands``: its status, where it ran, what
    became of the reduced tree, the counts, what one comparison will take, and each claim by id
    with how each side ended and why, whether its build left nothing it runs in its tree, and its
    own times. Enums and numbers: no output, no place."""
    def side(value):
        return ({key: value[key] for key in ("outcome", "reason") if isinstance(value.get(key), str)}
                if isinstance(value, dict) else None)
    claims = []
    for claim in (found.get("claims") if isinstance(found.get("claims"), list) else [])[:MAX_LISTED]:
        if isinstance(claim, dict) and isinstance(claim.get("id"), str):
            claims.append({"id": claim["id"], **{name: side(claim[name]) for name in ("original", "reduced") if side(claim.get(name))},
                           # Its build created nothing the claim runs in its tree (performance_commands.tried).
                           **({"build_left_nothing": True} if claim.get("build_left_nothing") is True else {}),
                           **{key: claim[key] for key in ("freeze_seconds", "comparison_seconds")
                              if type(claim.get(key)) in (int, float)}})
    return {**{key: found[key] for key in ("status", "where") if isinstance(found.get(key), str)},
            **({"reduced": {key: found["reduced"][key] for key in ("status", "reason") if isinstance(found["reduced"].get(key), str)}}
               if isinstance(found.get("reduced"), dict) else {}),
            **{key: found[key] for key in ("passed", "failed", "not_tried", "comparison_seconds") if type(found.get(key)) in (int, float)},
            "claims": claims}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        signal.signal(signal.SIGTERM, _stopped)
        _work(sys.argv[2])
    else:
        raise SystemExit("usage: python -m nanolize.check_trial --worker <the trial's folder>")
