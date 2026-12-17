# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze: the job's private worktrees, contract and baseline, before any author call.

Until seal_contract writes the first checkpoint nothing is resumable, as before: an
interrupted freeze leaves a worktree that create_workspace refuses to reuse. Each step reads
what the step before it wrote, so the freeze tools run once each, in the job's order (order),
but capture_baseline, which runs as often as asked. A
controller job's order leaves out the step its leaf test policy turns off, which stays callable
and writes nothing, and its design_leaf_tests may run again before the seal, for chosen leaves
(leaves: an owner's call by hand; the mainline designs for every target in one call).

The order is create_workspace, [prepare_environment], capture_baseline, design_leaf_tests,
capture_baseline again, seal_contract. design_leaf_tests ends when the files it accepted are
committed on the original and the plan is made again with them: it captures nothing. The
baseline the job has is then one of the plan before the design, and the job owes a capture
(capture_owed), which is the ordinary capture_baseline step: it can be held before, waited in
and made again, and designs made in several calls pay it once. seal_contract is refused while
it is owed. The capture that follows a design settles it: the baseline holds the designed
tests, or, when the original changed under it, the designs since the last baseline are dropped
and the job is back on the plan and the baseline it had (_capture_designed).
Because nothing is resumable before the seal, a compute node that cannot be used under a baseline
capture of the freeze does not stop a job whose owner left the place of its checks to nanolize:
nothing could continue it, so its checks move to this machine and that capture begins again
(check_executor.in_freeze).

The job's workspace layout (job_tools.layout) says where the original is. A fixed job's is shared:
its one worktree holds the original until the first candidate, as plugin's pipeline keeps it, and
the final tools freeze it as plugin's prepare_environment, capture_baseline and design_leaf_tests
did (create_workspace makes the worktree and plans; prepare_environment prepares it once; the
original baseline is captured once, before the contract is sealed, and a comparison reads it from
the sealed baseline.json). A controller job's is separate. It has two worktrees: ``worktree``
holds the candidate on the job's branch, ``original-worktree`` the original, detached at the
reviewed commit. The contract is planned on the original, and its checks, baseline and
environment preparation run there, so nothing done to the candidate changes what a baseline
observed. create_workspace takes the first step's place and prepares nothing: there
prepare_environment prepares either worktree whenever it is called, and capture_baseline
captures the original baseline whenever it is called, reusing a saved one while
baseline_guard finds nothing it observed changed. The state head counts both environments'
preparations (ledger.revisions) and seals the original's tree: a changed original fails
closed. Its freeze steps run in NEXT_ORDER (but the step its leaf test policy turns off),
capture_baseline as often as asked, and
seal_contract seals only a baseline a comparison would then use (_unsealable): one captured before
the original was prepared again, or whose fingerprint no longer holds, is captured again first.
"""
from __future__ import annotations

from contextlib import contextmanager
import contextvars
import copy
from datetime import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import time

from .. import baseline_guard as guard
from .. import execution as ex
from .. import records, rewrite
from .. import rewrite_stages as stages
from . import Refused, builds, layout, ledger, tool


NEXT_ORDER = ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract")
SHARED_ORDER = ("create_workspace", "prepare_environment", *NEXT_ORDER[1:])  # the shared layout's freeze, each once
# The freeze step the job's leaf test policy turns off, by the policy's flag for it: without check_validation,
# or with the flag false, the step writes nothing (it returns not_run), and a controller job's order leaves it out.
SWITCHED = {"design_leaf_tests": "design"}
ORIGINAL = "original-worktree"
BASELINES = "baselines"  # the wrappers of the final set's captured baselines
REVISION = {"candidate": "environment_revision", "original": "original_environment_revision"}
# Times a job makes a baseline capture again itself after its checks ended on another kind of node: its first
# capture (_first_capture) and the capture that follows a design (_capture_designed).
RECAPTURES = 2
PREPARED = 500  # the entries a preparation of the candidate records as put beside its source, at most
# What one author call is told of a candidate's preparation that failed (build_failure): the recipes that did
# not pass, at most, and of each the places in the author's own files, at most (failure_digest.MAX_ERRORS).
TOLD_RECIPES, TOLD_PLACES = 3, 5
KEPT_TOLD = 20  # the kept files such a call is named where the failure lies in them (build_failure: kept_files)
# Why no author call is made for the build alone after a candidate's preparation failed a second time
# (build_owner), as its event says it. (The comparison of a candidate that was not built has regressed, and the
# repairs that follow it are told where the build failed, whatever is said here: not_built, unbuilt_told.)
NO_AUTHOR = {
    "source": "no recipe failed by itself, one changed the candidate's source",
    "draft": "this is a pair's draft job, and its main job prepares the candidate it takes over",
    "undeclared": "the recipes do not all declare the paths they depend on (inputs), so nothing says whose files they read",
    "absent": "the candidate holds nothing of a path the recipes declare as their inputs, so they cannot pass "
              "whatever the files that are there hold",
    "original": "the recipes did not all pass on the original either",
    "unowned": "no scope of the selection owns a file among the paths the recipes declare as their inputs",
    "unwritten": "a scope that owns files among the paths the recipes declare as their inputs is not written yet, so "
                 "the recipes cannot pass whatever the files that are there hold",
    "stopped": "the scope's author was told where this build failed, and on the candidate that followed the recipes "
               "failed twice again: the job makes no further call for the build alone and names what to keep next "
               "time (the event carry_suggested)",
    "unplaced": "what the recipes printed places no error at a line of a file the candidate's author wrote, the "
                "recipes build from no file the job keeps as the original's, and nothing else of the output may "
                "reach an author"}
# The tools whose call integrates drafts as the job's next candidate (authoring.save): the save of an author's
# drafts, a restore, a selection of another candidate, a merge of parts, the import of a draft job's files and
# the merge of a parallel group. Integration takes out what a recipe left beside the source (preparation_due).
SAVING = ("save_candidate", "restore_candidate", "select_candidate", "merge_candidate_parts", "import_draft",
          "run_parallel_agents")
NEVER_RAN = frozenset({"blocked", "invalid", "skipped", "not_triggered"})  # the statuses of a call that did not start


# A step's progress is written at most so often, but when its stage or its round changes, or the batch of checks
# a comparison counts turns to another phase (_telling).
PROGRESS_SECONDS = 5.0
# The function the running step reports its progress with (_telling), or None outside one: for what a step
# calls several times and that begins a stage again each time (_capture).
STEP = contextvars.ContextVar("nanolize_step_report", default=None)


@contextmanager
def _telling(ctx, tool, **first):
    """Say how far the long step ``tool`` is while the block runs (execution.step_progress: one field
    of the job's public record, never an event), starting with ``first``, and take the field out
    when the step ends, however it ends. Yields the function a step reports with: keyword counts,
    which are merged into what was said of the same stage and round (a new ``stage`` or ``round``
    begins the field again; a value of None is left out). A design reports its own stages and
    rounds with it (leaf_test_design.design_tests' ``progress``). The knockouts a step runs (a
    baseline's matrix, a design trial's) report by themselves, under ``knockouts``
    (leaf_test_validity.PROGRESS: the leaves knocked out so far, the kills still to confirm, when
    the budget ends).

    A step with no leaf test policy validates nothing and reports its start alone. Writes are
    spaced PROGRESS_SECONDS apart unless the stage or the round changed, or a comparison's batch
    of checks turned to another phase (``checks`` says another ``at_once`` or ``place``: the
    copies gave way to the tree, a node gave the batch back; no check ends at such a turn, so the
    record said the phase that was over until one did), and a write that fails changes nothing of
    the step. The job's stop is no such failure (execution.WORKER_STOPS): its
    worker raises it in the main thread wherever that thread is, also under a write, and it goes
    on from here as from anywhere (caught here, the step ran on in a job that was told to stop)."""
    from .. import leaf_test_validity as validity
    said, lock, written = dict(first), threading.Lock(), [0.0]

    def report(**fields):
        with lock:
            moved = any(said.get(key) != fields[key] for key in ("stage", "round") if key in fields)
            if moved:
                # What was said of the stage or round before says nothing of this one: the counts of a matrix
                # that ended, the sessions of a round that is over.
                said.clear()
            # A comparison's batch of checks in another phase than was said (job_tools.verify._counting): written
            # at once like a new stage, and what was said stays said.
            was, told = said.get("checks"), fields.get("checks")
            turned = isinstance(told, dict) and any((was if isinstance(was, dict) else {}).get(key) != told.get(key)
                                                    for key in ("at_once", "place"))
            said.update(fields)
            now = time.monotonic()
            if moved or turned or now - written[0] >= PROGRESS_SECONDS:
                written[0] = now
                try:
                    ex.step_progress(ctx.job_dir, tool, **{key: value for key, value in said.items()
                                                           if value is not None})
                except ex.WORKER_STOPS:  # the owner's cancel, a deadline, a hold, the watchdog's failure
                    raise
                except Exception:  # a record that cannot be written, or holds what nobody expected
                    pass

    def knockouts(**fields):
        if fields.get("ended"):
            # A design goes on after a trial's matrix, for minutes or hours: the field then says its stage
            # alone again, at once, and no counts of a matrix that is over with a budget end in the past.
            # A capture ends with its matrix, or begins again with its checks, which it says (_capture).
            if tool != "capture_baseline":
                with lock:
                    said.pop("knockouts", None)
                    written[0] = 0.0
                report()
            return
        report(knockouts=fields, **({"stage": "knockouts"} if tool == "capture_baseline" else {}))
    token, step = validity.PROGRESS.set(knockouts), STEP.set(report)
    # Where the knockouts of the step look for the structure index its plan is bound to: the stores of the job's state.
    from .. import job_structure
    stores = validity.STRUCTURE.set([str(store.parent) for store in job_structure.stores(ctx.job_dir)])
    ex.step_progress(ctx.job_dir, tool, **said)
    try:
        yield report
    finally:
        validity.STRUCTURE.reset(stores)
        STEP.reset(step)
        validity.PROGRESS.reset(token)
        ex.step_progress(ctx.job_dir, None)


def _contract(state):
    """The record of the contract in force (None for the owner's reviewed one) and the journal
    line that saved it (None before any change of contract)."""
    current = ledger.head(state.progress)["contract"]
    for op in reversed(state.history):
        if any(item["id"] == current for item in op.get("artifacts") or []):
            return ledger.get(state.job_dir, state.history, current), op
    return None, None


def _in_order(name, *, again=False):
    def requires(state):
        if state.checkpoint:
            return "The job's contract is already frozen"
        # Of every launch: before the first checkpoint nothing rolls a freeze step back, so a job
        # that stopped in its freeze and is resumed (execution's original_changed wait) goes on after them.
        done = {op["tool"] for op in state.history if op["status"] == "ok"}
        if name in done and not again:
            return name + " already ran for this job"
        # The steps of the job's order before this one's place in its layout's order: a step the job's
        # leaf test policy leaves out of the order (order) is called where that order has it, and waited for by none.
        steps, layout_order = order(state.config), _layout_order(state.config)
        missing = [step for step in layout_order[:layout_order.index(name)] if step in steps and step not in done]
        return "Run " + missing[0] + " first" if missing else None
    return requires


def _layout_order(config):
    """The freeze steps of the job's workspace layout, in order (SHARED_ORDER, NEXT_ORDER)."""
    return SHARED_ORDER if layout(config) == "shared" else NEXT_ORDER


def switched_off(config, name):
    """Whether the job's leaf test policy turns the freeze step ``name`` off (SWITCHED): there is no
    check_validation, or its flag for the step is false. Such a step writes nothing when called."""
    policy = config.get("check_validation")
    return name in SWITCHED and (not policy or not policy.get(SWITCHED[name]))


def order(config):
    """The job's freeze steps, in this order: its workspace layout's (_layout_order), each once but
    capture_baseline and, before the seal, a controller job's design_leaf_tests. A controller job's
    leaves out the step its leaf test policy turns off (switched_off): design_leaf_tests without
    check_validation or with its design false. It stays callable, returns not_run and is no step's
    requirement; the seal freezes only the records that exist. A fixed job's order has every step,
    as plugin's pipeline did."""
    steps = _layout_order(config)
    return steps if layout(config) == "shared" else tuple(step for step in steps if not switched_off(config, step))


def _designable(state):
    """design_leaf_tests' requirement. In order (_in_order), and in a controller job as often as asked
    before the seal (only once in a fixed job). No design is refused for the time the job has left:
    the mainline designs once, for every target, and a later call is its owner's, by hand. (A
    controller's second design was refused once less than a share of the job's time was left, the
    setting freeze_reserve; no controller acts before the first full comparison any more, and the
    setting is gone: controller.normalize_policy drops it from a policy that names it.)"""
    return _in_order("design_leaf_tests", again=layout(state.config) == "separate")(state)


def undesigned(config, job_dir, plan, baseline):
    """What a design call would design for and no call of the job has given a designer:
    ``(leaves without a valid test, {leaf: its original tests to migrate, how many}, leaves that
    get scenario files alone)``, from the targets a call that names no leaves has now
    (execution.design_targets) without the leaves earlier calls gave a designer. All empty for a
    job that designs no tests. Before the job's first call that is every target; after a call that
    named its leaves, what it left for a later one. Once the contract is sealed no tool designs
    for any of it: a leaf stays without a valid test, an original test unverified. A leaf for
    scenario files is among them only where a command can run a scenario file: a controller is
    told no target that no call can serve. That is asked leaf by leaf: a leaf of a compiled language
    that the job can build designed files for (leaf_test_validity.compiled_leaves) is asked for
    scenario files of its own language, whatever the one command for a test file starts, and a leaf
    that is asked with another runner's command of its own (execution._own_templates) for none. The leaves
    without a valid test include the leaves of such a language whose tests are valid only without
    knockout evidence (design_targets' ``unassessed``): a call designs for them too.

    Which leaves of a compiled language those are is read as a design call reads it, with the job's
    original worktree where the job has one (a controller job before its first candidate): read from
    the plan alone, the leaves of a Cargo.toml that is a workspace without a package were offered
    again at every step, though every call answered that they have their valid tests."""
    tree = ex._project_path(config, Path(job_dir) / ORIGINAL)
    tree = tree if tree.is_dir() else None
    targets = ex.design_targets(config, job_dir, plan, baseline, tree)
    if targets is None:
        return [], {}, []
    given, covered = targets["given"], list(targets["covered"])
    if covered:
        # No scenario file is designed where no command can run one (the command for one test file starts no
        # Python interpreter: a design call says scenarios_not_offered and gives these leaves no designer).
        from .. import languages
        from ..leaf_test_design import compiled_started, scenario_launch
        template = ex._test_template(plan, config.get("check_validation"))
        served, own = compiled_started(plan, tree), ex._own_templates(plan, config.get("check_validation"))
        native = template is not None and scenario_launch(template) is not None
        covered = [leaf for leaf in covered if (languages.generator(served[leaf][0], "scenario") == "compiled"
                                                if leaf in served else scenario_launch(own[leaf]) is not None
                                                if leaf in own else native)]
    return ([leaf for leaf in targets["missing"] if leaf not in given],
            {leaf: len(items) for leaf, items in sorted(targets["migrate"].items()) if leaf not in given}, covered)


def design_left(config, job_dir, plan, baseline):
    """``undesigned`` as a result and the controller's context say it, {} when nothing is left:
    ``leaves_without_valid_test`` (capability ids), ``original_tests_to_migrate`` ({"tests": how
    many, "leaves": {leaf: how many}}) and ``scenario_leaves``, each only where there are some and
    at most acceptance.LISTED leaves of each (``tests`` counts them all)."""
    from .acceptance import LISTED
    missing, migrate, covered = undesigned(config, job_dir, plan, baseline)
    return {**({"leaves_without_valid_test": missing[:LISTED]} if missing else {}),
            **({"original_tests_to_migrate": {"tests": sum(migrate.values()),
                                              "leaves": dict(list(migrate.items())[:LISTED])}} if migrate else {}),
            **({"scenario_leaves": covered[:LISTED]} if covered else {})}


def left_to_design(state):
    """``design_left`` for a controller job's state before its seal, from the plan and the baseline
    the next design call would read; {} for any other job, after the seal, and before the baseline
    is captured."""
    if state.checkpoint or layout(state.config) != "separate" or switched_off(state.config, "design_leaf_tests"):
        return {}
    try:
        plan, baseline = ex._read(state.job_dir / "plan.json"), ex._read(state.job_dir / "baseline-result.json")
    except (OSError, ValueError):
        return {}
    return design_left(state.config, state.job_dir, plan, baseline)


def design_again(state):
    """The leaves the advice names for one more design call before a controller job's seal, sorted,
    or None: the targets no call has given a designer (undesigned) and no call was asked to design
    for. The freeze's order takes each step once, and a design call that names its leaves is that
    step whatever it named: taken for the whole step, it left the job's other targets to a seal
    after which no tool designs for them (23 original tests of four leaves in one run). So every
    target is designed for once: none where a call named no leaves (it took every target), none
    for a leaf an earlier call named (what it got, or why it got no designer, that call said),
    and none where a design is refused now (_designable)."""
    calls = [op for op in state.history if op["tool"] == "design_leaf_tests" and op["status"] == "ok"]
    if (state.checkpoint or layout(state.config) != "separate" or not calls
            or any((op.get("params") or {}).get("leaves") is None for op in calls) or _designable(state)):
        return None
    try:
        plan, baseline = ex._read(state.job_dir / "plan.json"), ex._read(state.job_dir / "baseline-result.json")
    except (OSError, ValueError):
        return None
    missing, migrate, covered = undesigned(state.config, state.job_dir, plan, baseline)
    asked = {leaf for op in calls for leaf in op["params"]["leaves"]}
    return sorted({*missing, *migrate, *covered} - asked) or None


def _shared(ctx):
    return layout(ctx.config) == "shared"


def _readiness(config, worktree, plan):
    """The readiness audit of ``plan``. The fixed pipeline and today's controller set refuse a
    plan that is not ready; in the final set it is an observation (acceptance reports it), but for
    the issues on which the job would fail for certain (execution_readiness.CERTAIN_FAILURES), which
    refuse here as they refuse the submission."""
    from ..execution_readiness import require_execution_readiness
    from ..leaf_test_validity import exempted
    # With the job's word of its trees (builds): a freeze audits its later plans in the original's worktree
    # after its preparation ran there, where a check's command may name what the build left (a link too).
    return require_execution_readiness(
        worktree, plan, require_behavior_checks=True, exempted=exempted(config.get("check_validation")),
        policy=config.get("check_validation"), advisory=config.get("strategy", {}).get("name") == "controller",
        built=builds(config))


def baseline_problems(config, baseline, named=None):
    """Why ``baseline`` (an original baseline's result) is no usable behavior oracle, as plugin's
    seal refuses it: no valid test for selected leaves, or the frozen readiness and its checks
    (execution._require_behavior_baseline), with checks by ``named`` (name -> alias) when given.
    Empty when it is usable. In the final set an unusable baseline is an observation: the job may
    continue and at most deliver with gaps, and the default step when the controller cannot answer
    stops it, as plugin does."""
    problems = []
    if baseline.get("leaf_coverage", {}).get("status") == "blocked":
        from ..capabilities import carried_undesigned, carried_without_test
        missing = baseline["leaf_coverage"]["missing"]
        carried = [leaf for leaf in missing if leaf in carried_without_test(config.get("manifest"))]
        # Kept because the selected scope needs it (needed_by_scope): no test is designed for it either.
        scoped = [leaf for leaf in missing if leaf in carried_undesigned(config.get("manifest")) and leaf not in carried]
        # Such a leaf got a designed test before, and a strict job went on: now nothing is designed for it,
        # and the stop read like a test that somebody forgot.
        problems.append("Selected leaves have no valid test: " + ", ".join(missing) + (
            ". The manifest carries " + ", ".join(carried) + " for want of a valid test (carried_capabilities): no "
            "test is designed for a capability that is carried so, and a strict leaf test policy stops the job for "
            "it unless its owner exempts it (check_validation.coverage_exemptions)" if carried else "") + (
            ". The manifest keeps " + ", ".join(scoped) + " as the original's because the selected scope needs it "
            "(needed_by_scope): no test is designed for it, and a strict leaf test policy stops the job for it unless "
            "its owner exempts it (check_validation.coverage_exemptions)" if scoped else ""))
    try:
        ex._require_behavior_baseline(config, baseline, stable_output=True, named=named)
    except ex.BaselineUnusable as error:
        problems.append(str(error))
    return problems


def _unsafe(baseline):
    return any(issue.get("code") in ex.UNSAFE_ISSUES for issue in baseline.get("issues", []))


def _sealed(root):
    """What the state head keeps of the original's tree: its commit (a fork checks it out again)
    and the digest of every tracked and non-ignored byte (execution._candidate_tree)."""
    tree = ex._candidate_tree(root)
    return {"commit": tree["head"], "tree_sha256": records.digest(tree)}


def original_root(job_dir, progress):
    """The job's original worktree, which must still be the tree ``progress``'s state head sealed.
    Anything else changed what its baselines observed, so it is an integrity error, never a reason
    to capture again: the original's own checks, preparation and baselines write only ignored and
    private files there. A resume from a checkpoint first returns it to the sealed tree
    (execution._rewind_original), so what a stopped check or recipe left there ends the launch, not
    the job. In the shared layout it is the job's one worktree until the first candidate; after
    that the original is no longer there (Refused)."""
    config = ex._read(Path(job_dir) / "config.json")
    if layout(config) == "shared":
        if ledger.head(progress)["candidate"] is not None:
            raise Refused("The shared worktree holds the candidate now; the original is observed before the first "
                          "candidate")
        return ex._job_worktree(config)
    root = ex._project_path(config, Path(job_dir) / ORIGINAL)
    try:
        current = _sealed(root)
    except (OSError, ValueError, RuntimeError) as error:  # gone, or holding what a tree cannot bind
        if isinstance(error, ex.WORKER_STOPS):
            raise  # the worker's own stop (its watchdog's, a hold) raised while the tree was read: no change of it
        current = None
    if current is None or current != ledger.head(progress).get("original"):
        raise ex.CheckpointInvalid("The original worktree changed after it was sealed; its baselines cannot be trusted")
    return root


def _bound(state):
    """What a baseline belongs to (see baseline_guard): the contract a baseline of the contract in
    force belongs to (contract.baseline_contract: that contract, or the one whose requirements it
    holds whole) and both environment revisions."""
    from . import contract
    return {"contract": contract.baseline_contract(state), **ledger.revisions(state.progress)}


def _baselines(state):
    """The job's saved baselines by artifact id, oldest first, their bytes verified."""
    return {item["id"]: ledger._content(state.job_dir, item) for item in ledger.index(state.history)
            if item["kind"] == "baseline"}


def _seal(ctx, progress=None):
    """Seal what this call changed: ``progress`` (the state head) and the artifacts it saved. Before
    the first checkpoint the progress file is all there is (seal_contract seals it); after it the
    committed checkpoint is committed again with them and is otherwise unchanged, in the three
    steps of execution._checkpoint, so a resumed job keeps them and refuses changed artifacts."""
    if progress is not None:
        ex._save(ctx.job_dir / stages.STATE, progress)
    if ctx.checkpoint is None:
        return
    record = ex._committed_checkpoint(ctx.job_dir)[0]  # as this call sealed it so far
    if progress is not None:
        record["progress"] = copy.deepcopy(progress)
    saved = [ctx.job_dir / ledger.ROOT / (item["id"] + ".json") for item in ctx.saved]
    record["artifact_hashes"] = {**record["artifact_hashes"], **ex._file_hashes(saved)}
    name = str(record["attempt"]) + "-" + record["phase"] + ".json"
    ex._save(ctx.job_dir / "checkpoints" / name, record)
    ex._save(ctx.job_dir / "checkpoint-seal.json", {"sha256": records.digest(record), "record": name})
    ex._save(ctx.job_dir / "checkpoint.json", record)


def carried(checkpoint, *, ledger_of=None):
    """The files whose digests ``checkpoint`` keeps as its artifacts (``artifact_hashes``: the ledger's
    saved artifacts, a candidate's records), which must still be those bytes (CheckpointInvalid): what
    a checkpoint written in its place seals again, so it records them as _seal's do. One written
    without them (a change of contract, a fixed job's decision) no longer did.

    With ``ledger_of`` (the job directory), only the ledger's artifacts there (``artifacts/``, each
    written once): what a checkpoint that seals records of its own phase seals again (an author
    call's, a save's, a fixed job's decision). The records the phase before it sealed (the runner
    result, the report mapping, the candidate's checks and comparison) are the next phase's to write
    again: sealed on, a stop between that write and the next checkpoint would leave a job that no
    resume accepts (authoring.seal_frozen)."""
    root = None if ledger_of is None else Path(ledger_of) / ledger.ROOT
    kept = {name: digest for name, digest in checkpoint["artifact_hashes"].items()
            if root is None or Path(name).parent == root}
    ex._frozen_unchanged(kept)
    return [Path(name) for name in kept]


def _validation(ctx):
    """The leaf test validation policy a baseline of the contract in force runs with: the
    owner's, except for a proper selection of the checks, whose baseline is diagnostic."""
    from . import contract
    return ctx.config.get("check_validation") if contract.whole(_contract(ctx.state)[0]) else None


def _fingerprint(ctx, root, plan):
    """The fingerprint of the original in ``root`` for ``plan``, as a capture of ``ctx``'s job takes
    it, whoever asks. Where the job's checks run is part of it (a compute node: verification's
    _environment), and that is said for the job whose tool runs now (check_executor.active). The
    mainline asks outside a tool (advice.taken): without the job being that one here, its
    fingerprint of a job on a node never held the node, was never the baseline's, and the seal was
    answered with one more capture for as long as the job ran."""
    from .. import check_executor
    with check_executor.active(ctx.config):
        return guard.fingerprint(root, plan, _bound(ctx.state), check_validation=_validation(ctx), allow_execution=True,
                                 # The original's tree is one the job's own recipes run in (builds): a program they
                                 # built there that a check starts is the tree's own, in the record and here.
                                 built=builds(ctx.config))


def redesigned(state, baseline):
    """Why the original baseline ``baseline`` (a capture's result or record, as baseline-result.json
    holds it) is no baseline of the job's plan now, or None: it was captured for another plan than
    plan.json holds (its ``plan_sha256``, capability_verification.plan_digest). Before the seal that
    is a design that committed files since: design_leaf_tests ends at its commit and leaves the
    capture to the step after it. Both layouts; it reads the job's two records and nothing else."""
    try:
        plan = ex._read(state.job_dir / "plan.json")
    except (OSError, ValueError):
        return None  # no plan to compare with: nothing this can say
    if baseline.get("plan_sha256") == ex.scoped.plan_digest(plan):
        return None
    if settled_since(state):
        return ("it was captured for the plan the job had before it settled what it cannot verify here: the plan "
                "now keeps or leaves out those capabilities")
    return "it was captured for the plan the job had before tests were designed, which the plan now holds"


def settled_since(state):
    """Whether what changed the job's plan last, before its seal, is what the job settled for the
    capabilities it cannot verify here (untested.RECORD is there, and no design returned after the
    newest settle or capture): the record says so also where the settle step has no journal line
    (its worker died, or a cancellation landed, after the plan was saved) and where a capture
    changed the record itself (_scope_after_settle). A capture of such a plan is forced: nothing
    its checks read changed with the plan, so the reuse guard of a controller job would hand back
    the baseline of the plan before it, and the seal refuse that one, forever."""
    from .. import untested
    if state.checkpoint or untested.read(state.job_dir) is None:
        return False
    changed = [op["tool"] for op in state.history if op["status"] == "ok"
               and op["tool"] in ("design_leaf_tests", "settle_untested", "capture_baseline")]
    return not changed or changed[-1] != "design_leaf_tests"


def settled_kept_all(state):
    """Whether what the job settled for the capabilities it cannot verify here left none out of the
    edition (untested.RECORD: nothing dropped): every one is kept as the original's, so the plan
    the settle made holds the checks the plan before it held."""
    from .. import untested
    record = untested.read(state.job_dir)
    return record is not None and not record.get("dropped")


def settle_unfinished(state):
    """Whether a settle step wrote its record and did not return (its worker died, or its owner's
    cancellation landed, after the record or after the plan was saved): the mainline takes the step
    again before anything else, with that record, so that the step is on the journal before the
    capture it owes. Never in a pair's draft job, and never after the seal."""
    from .. import pair, untested
    return (not state.checkpoint and pair.role(state.config) != "draft" and not _settled(state)
            and untested.read(state.job_dir) is not None)


def stale(state, baseline):
    """Why the original baseline ``baseline`` (a capture's record, as baseline-result.json holds it)
    is not one a comparison would use now, as far as the job's records tell: it was captured for
    another plan than the job's (redesigned: tests were designed since), it holds no fingerprint, or
    it was captured under another contract or revision of the original's environment than the state
    head's, or its fingerprint is incomplete and it was captured under another revision of the
    candidate's environment (as baseline_guard.find binds them). None when its record agrees. It
    reads nothing of the original, so the advice may ask it; whether what the baseline observed is
    otherwise unchanged only a fingerprint of the original says (_unsealable)."""
    changed = redesigned(state, baseline)
    if changed and state.checkpoint is None:
        return changed  # before the seal only a design changes the plan
    held = baseline.get("reuse_guard")
    if not isinstance(held, dict):
        return "it holds no fingerprint of what its checks read"
    from . import contract as contracts
    contract, revisions = contracts.baseline_contract(state), ledger.revisions(state.progress)
    # A baseline of the contract in force is one too where the contract's baselines belong with another's
    # (baseline_contract): a job that saved the complete contract again before that rule captured under the
    # contract's own id, and was told "captured under contract-2, and contract-2 is in force".
    if held.get("contract") not in (contract, ledger.head(state.progress)["contract"]):
        return ("it was captured under contract " + str(held.get("contract")) + ", and "
                + ledger.head(state.progress)["contract"] + " is in force")
    revision = revisions["original_environment_revision"]
    if held.get("original_environment_revision") != revision:
        return ("it was captured at revision " + str(held.get("original_environment_revision")) + " of the original's "
                "environment, which was prepared since (revision " + str(revision) + ")")
    revision = revisions["environment_revision"]
    if not held.get("complete") and baseline.get("environment_revision") != revision:
        return ("its fingerprint is incomplete, and it was captured at revision " + str(baseline.get(
            "environment_revision")) + " of the candidate's environment, which was prepared since (revision "
                + str(revision) + ")")
    # After the seal a plan changes with its contract, which is said above; this is whatever that left unsaid.
    return "it was captured for another plan than the job's plan now" if changed else None


def capture_owed(state):
    """Why the job owes a capture of the original baseline before its seal, or None: the staleness
    record the mainline reads. Before the first checkpoint, with a baseline on record
    (baseline-result.json): that baseline is no baseline of the job's plan now (redesigned: a design
    committed files since it was captured), or, in a controller job's layout, its record shows it
    stale otherwise (stale: the original was prepared since). The job's records only, nothing of the
    original: the advice may ask it wherever it runs. While it is not None the next step is
    capture_baseline and seal_contract is refused. None after the seal (there job_tools.contract's
    pending says what a change of contract owes) and before the job's first capture, which its
    order asks for."""
    captured = state.job_dir / "baseline-result.json"
    if state.checkpoint or not captured.is_file():
        return None
    try:
        baseline = ex._read(captured)
    except (OSError, ValueError):
        return None
    return redesigned(state, baseline) if layout(state.config) == "shared" else stale(state, baseline)


def _unsealable(ctx, plan, baseline):
    """Why a controller job's seal_contract refuses ``baseline`` (baseline-result.json, a capture of
    ``plan``): a comparison would not use it now (original_baseline), because its record says so
    (stale) or because the original's fingerprint now differs from the one it holds (what its
    checks read changed since it was captured: an installation, a native binary, an input). None
    when a comparison would use it."""
    problem = stale(ctx.state, baseline)
    if problem is None:
        current = _fingerprint(ctx, original_root(ctx.job_dir, ctx.state.progress), plan)
        if guard.find({"sealed": baseline}, current, _bound(ctx.state))[1] is None:
            changed = sorted(key for key in current if baseline["reuse_guard"].get(key) != current[key])
            problem = "what its checks read changed since it was captured (" + ", ".join(changed) + ")"
    return problem


def _starved(config, plan, baseline):
    """Raise (check_executor.starved) where ``baseline``, just captured for ``plan``, holds checks
    that did not run because their batch got no GPU, and what ran beside them is nothing to
    judge a candidate by: no retained check passed, or the plan has output checks, none of
    them passed and one of them is among those that got no GPU. That is what the baseline gate
    refuses for good (execution._require_behavior_baseline: no retained check passed; no stable
    output comparison), read here from the capture itself, since the gate's own record of what
    is usable is written later. Raised from inside the capture, which keeps nothing unless it
    returns: the job waits for its owner as it did when the batch's error ended the capture,
    and a resume captures again. A baseline that still has what a candidate is judged by is
    kept, with those checks not run."""
    from .. import check_executor
    rows = {row.get("name"): row for row in baseline.get("checks") or [] if isinstance(row, dict)}
    starved = {name for name, row in rows.items()
               if row.get("status") == "not_run" and row.get("reason") == check_executor.NO_GPU}
    if not starved:
        return
    retained = {check["name"] for check in plan["checks"]["retained"]}
    declared = [check for check in plan["manifest"]["checks"] if check["name"] in retained and check.get("count") is not True]
    passed = {check["name"] for check in declared
              if (rows.get(check["name"]) or {}).get("status") == "passed" and rows[check["name"]].get("exit_code") == 0}
    outputs = {check["name"] for check in declared if check.get("compare") == "output"}
    if not passed or (outputs & starved and not outputs & passed):
        raise check_executor.starved(config, len(starved))


def _capture(ctx, plan, progress, *, force=False):
    """The original baseline of ``plan`` through the reuse guard (baseline_guard.capture); a new one
    is saved as the job's next ``baseline`` artifact, whose id the result names. A job that has
    no baseline yet captures its first one as _first_capture says."""
    config, baselines = ctx.config, _baselines(ctx.state)
    from .. import check_executor
    if baselines:
        # What the newest baseline measured of the checks: the time this capture's batches ask a node for.
        check_executor.remember(config, list(baselines.values())[-1].get("checks"))

    def capture():
        told = STEP.get()
        if told is not None:
            told(stage="checks")  # each capture of a step that makes several begins with its checks again
        # Readiness is an audit in the final set: a baseline of an incomplete plan or a selection is still captured.
        found = guard.capture(original_root(ctx.job_dir, progress), plan, baselines, ctx.job_dir / BASELINES,
                              _bound(ctx.state), force=force, check_validation=_validation(ctx),
                              deadline=time.monotonic() + max(0, ex._deadline(config) - time.time()),
                              allow_execution=True, require_readiness=False, compared_in=ctx.worktree,
                              # What the original's preparations left beside its source: recorded with the
                              # baseline, and lent to the exports its knockouts run in. And what the recipes
                              # say they build from: the knockout of a capability whose own files are among
                              # those paths withholds what was built (leaf_test_validity.withheld).
                              prepared=prepared(ctx.state, "original"), built_from=recipe_inputs(config),
                              # And that the job's own recipes run in this tree (builds): a program they built
                              # there that a check starts is recorded as the tree's own.
                              built=builds(config))
        if found["reused"] and found["baseline"].get("plan_sha256") != ex.scoped.plan_digest(plan):
            # The saved baseline whose fingerprint holds is another plan's: the job settled since what it
            # cannot verify here (the mainline asks so without force where the settle kept every capability,
            # advice._freeze). What it observed is this plan's too where the two plans run the same checks and
            # knock out the same files: then it is bound to this plan, and no check runs again. Where that
            # cannot be said, the capture is made, as every such capture was before.
            record = guard.rebound(original_root(ctx.job_dir, progress), plan, found["baseline"], ctx.job_dir / BASELINES,
                                   _bound(ctx.state), check_validation=_validation(ctx)) if ex._freeze_wide(config) else None
            if record is not None:
                return {"reused": True, "rebound": True, "artifact": None, "baseline": record, "executed_checks": 0}
            found = guard.capture(original_root(ctx.job_dir, progress), plan, baselines, ctx.job_dir / BASELINES,
                                  _bound(ctx.state), force=True, check_validation=_validation(ctx),
                                  deadline=time.monotonic() + max(0, ex._deadline(config) - time.time()),
                                  allow_execution=True, require_readiness=False, compared_in=ctx.worktree,
                                  prepared=prepared(ctx.state, "original"), built_from=recipe_inputs(config),
                                  built=builds(config))
        if not found["reused"]:
            _starved(config, plan, found["baseline"])  # nothing to go on with for want of GPUs: not kept
        return found

    def attempt():
        return capture() if baselines else _first_capture(ctx, capture)
    # Before the contract is sealed nothing pauses a job, so a compute node that cannot be used
    # under a capture would end it: a job whose owner left the place to nanolize moves its checks
    # to this machine instead, and the capture begins again here (check_executor.in_freeze). After
    # the seal the job waits for its owner, as it always did.
    result = attempt() if ctx.checkpoint else check_executor.in_freeze(config, attempt, ex.checks_moved(ctx.job_dir))
    if not result["reused"] or result.get("rebound"):  # a new record: captured, or a saved observation bound to this plan
        ctx.save("baseline", result["baseline"])
        result["artifact"] = ctx.saved[-1]["id"]
    return result


def _settled_elsewhere(ctx, moves):
    """What check_executor.first_baseline is told of a move: an event for the job's pages, and the
    move in ``moves``. The job's check-executor.json keeps every move (node_moves); an event says
    what differs between the two kinds of node and names no node."""
    from .. import check_executor

    def moved(move):
        moves.append(move)
        tries = move.get("submissions") or 1
        first = len(check_executor.node_moves(ctx.config)) == 1
        ex._event(ctx.job_dir, "baseline", "A batch of the baseline reached no compute node of the kind the job "
                  "expected (" + ("its probe's" if first else "the one it had settled on before") + ") in "
                  + str(tries) + (" submissions" if tries != 1 else " submission") + ", and the job has no baseline "
                  "yet. Nothing ran on the kind it landed on ("
                  + ex.public_reason(check_executor.kind_difference(move["from"], move["to"]))
                  + "): the job expects that kind from here on and begins the capture again there. A job moves "
                  "so " + str(check_executor.KIND_MOVES) + " times at most; each move is in its "
                  + check_executor.STATE + " (node_moves).", event_codes=["check_node_kind_moved"])
    return moved


def _first_capture(ctx, capture):
    """``capture()`` for a job that has no baseline yet: nothing the job keeps was observed
    anywhere, so nothing depends on where its first baseline is observed.

    Where the job's checks run on compute nodes, the kind of node is part of what a baseline
    observes, and the kind the job expects is the one the scheduler gave its probe. Until the
    first baseline exists that kind does not bind the job, in two ways (later captures: as before):

    - A batch that reaches no node of that kind runs nothing where it landed. The job settles on
      the kind it landed on and the capture begins again (check_executor.first_baseline), so the
      environment observed before the checks is the one they ran in.
    - A capture whose checks ended on another kind of node all the same (the moves are used up,
      or a batch ran on the job's own request before any node had said what it is: the request
      that leaves nodes out did not start) is not kept, like every capture during which what it
      observes changed (baseline_guard.PlaceChanged).
      Nothing has to be repaired for the next one, and making it is all a resume would do: the
      job makes it itself, RECAPTURES times, before it stops for its owner (``captures`` on the
      error: how many were made). Any other change (the original's files, another part of the
      environment) stops the job at once, as before.

    The result says what happened (``node_kind_moves``, ``captured_again``) when anything did."""
    from .. import check_executor
    moves, again = [], 0
    while True:
        try:
            result = check_executor.first_baseline(ctx.config, capture, _settled_elsewhere(ctx, moves))
            break
        except guard.PlaceChanged as error:
            if again == RECAPTURES:
                error.captures = again + 1
                raise
            again += 1
            ex._event(ctx.job_dir, "baseline", "The baseline's checks ended on another kind of compute node than "
                      "its capture began on, so nothing of that capture is kept. Nothing the checks read changed "
                      "otherwise: the job captures its baseline again by itself, on the kind it is on now ("
                      + str(again) + " of at most " + str(RECAPTURES) + " times), as a resume would.",
                      event_codes=["baseline_captured_again"])
    return {**result, **({"node_kind_moves": len(moves)} if moves else {}),
            **({"captured_again": again} if again else {})}


@contextmanager
def original_baseline(ctx):
    """The original baseline a comparison of the job's worktree uses now, for the length of the
    comparison: ``with original_baseline(ctx) as baseline:`` compare against
    ``baseline["baseline_path"]`` (the artifact's record; ``baseline["artifact"]`` is its id).

    It is the newest saved baseline whose fingerprint equals the original's now, for the current
    contract and environment revisions (baseline_guard.find, which also verifies its files). None
    is Refused (the call is blocked: capture_baseline first). A changed original tree is an
    integrity error, and a fingerprint that changed by the end of the comparison raises
    baseline_guard.OriginalChanged: what was compared is evidence of neither state.

    In the shared layout it is the baseline the contract sealed (baseline.json), which no guard
    can fingerprint again: the original is no longer in the worktree."""
    if _shared(ctx):
        wrapper = ctx.job_dir / "baseline.json"
        if not wrapper.is_file():
            raise Refused("No original baseline to compare with; run capture_baseline first")
        yield {"baseline_path": str(wrapper), "artifact": None}
        return
    root = original_root(ctx.job_dir, ctx.state.progress)
    plan = ctx.read("plan.json")
    before = _fingerprint(ctx, root, plan)
    identity, record = guard.find(_baselines(ctx.state), before, _bound(ctx.state))
    if record is None:
        raise Refused("No original baseline for the current contract, environment and original; run capture_baseline")
    from .. import check_executor
    check_executor.remember(ctx.config, record.get("checks"))  # the time a comparison's batch asks a node for
    yield {**record, "artifact": identity}
    guard.unchanged(before, _fingerprint(ctx, root, plan), "the comparison")


def _shared_worktree(ctx):
    """The shared layout's worktree on the job's branch, planned on the original (plugin's)."""
    config, job_dir = ctx.config, ctx.job_dir
    worktree = job_dir / "worktree"
    ex._original(config)
    if worktree.exists():
        raise ValueError("An incomplete preparation has no resumable checkpoint")
    ex._event(job_dir, "preparing", "Creating an isolated branch and worktree.")
    ex._git(Path(config["root"]), "worktree", "add", "--quiet", "-b", config["branch"], str(worktree),
            config["base_commit"])
    plan = ex._replan(config, ctx.worktree, config["manifest"])
    if plan["size_measurement"] != config["size_measurement"]:
        raise ex.SourceVersionChanged("The reviewed source and configuration token inventory changed")
    ex._save(job_dir / "plan.json", plan)
    return plan


def _shared_preparation(ctx):
    """The owner's preparation checks in the shared worktree, which may change nothing the plan or
    the checks read, and the plan and its readiness on the prepared source (plugin's)."""
    config, job_dir, worktree = ctx.config, ctx.job_dir, ctx.worktree
    selection = config["selection"]
    before = ex._identity(worktree)
    if not ex._checks_phase(worktree, config["prepare_checks"], ctx.paths(), job_dir / "preparation.json"):
        raise RuntimeError("An owner preparation check did not pass")
    if config.get("project_subdir") and ex._git(
        ex.git_worktree(worktree), "diff", "--quiet", "--no-ext-diff", "HEAD", "--", check=False
    ).returncode:
        raise RuntimeError("Preparation changed original source or verification inputs")
    prepared = ex._identity(worktree)
    if before["inventory"] != prepared["inventory"] or any(
        prepared["monitored"].get(name) != digest for name, digest in before["monitored"].items()
    ):
        raise RuntimeError("Preparation changed original source or verification inputs")
    if prepared["complete"] != before["complete"] or prepared["head"] != before["head"]:
        raise RuntimeError("Preparation changed the source revision or inspection completeness")
    plan = ex._replan(config, worktree, config["manifest"], like=ctx.read("plan.json"))  # the first plan's meaning
    # A snapshot may be incomplete for a file the selection does not use (the review allowed that). What
    # the selection's run uses is read whole after the preparation as before it.
    from ..capabilities import held_findings
    if held_findings(plan):
        raise RuntimeError("Preparation changed the source revision or inspection completeness")
    if plan["manifest_sha256"] != selection["manifest_sha256"]:
        raise RuntimeError("Prepared plan no longer matches the reviewed manifest")
    if plan["size_measurement"] != config["size_measurement"]:
        raise RuntimeError("Preparation changed the original source and configuration token budget")
    readiness = _readiness(config, worktree, plan)
    ex._save(job_dir / "plan.json", plan)
    ex._save(job_dir / "execution-readiness.json", readiness)
    return {"outcome": "passed", "capabilities": len(plan["capabilities"]),
            "retained_checks": len(plan["checks"]["retained"]), "prepare_checks": len(config["prepare_checks"])}


def _created(state):
    """The final set's preparation and baselines need the job's worktrees."""
    if state.checkpoint or any(op["tool"] == "create_workspace" and op["status"] == "ok" for op in state.history):
        return None
    return "Run create_workspace first"


@tool("create_workspace", "freeze", "Create the job's two worktrees, the candidate's on the job's branch and the "
      "original's fixed at the reviewed commit, plan the reviewed selection on the original and audit its readiness. "
      "Nothing is prepared or run. The result gives the readiness verdict, the owner's leaf test policy and the freeze "
      "steps this job takes.", requires=_in_order("create_workspace"), effects="create_worktree write_state")
def create_workspace(ctx):
    if _shared(ctx):  # one worktree, which prepare_environment prepares and plans on again
        plan = _shared_worktree(ctx)
        return {"outcome": "created", "capabilities": len(plan["capabilities"]),
                "retained_checks": len(plan["checks"]["retained"]), "prepare_checks": len(ctx.config["prepare_checks"])}
    config, job_dir = ctx.config, ctx.job_dir
    worktree = job_dir / "worktree"
    original, root = job_dir / ORIGINAL, Path(config["root"])
    ex._original(config)
    if worktree.exists() or original.exists():
        raise ValueError("An incomplete preparation has no resumable checkpoint")
    ex._event(job_dir, "preparing", "Creating isolated original and candidate worktrees.")
    ex._git(root, "worktree", "add", "--quiet", "--detach", str(original), config["base_commit"])
    ex._git(root, "worktree", "add", "--quiet", "-b", config["branch"], str(worktree), config["base_commit"])
    original = ex._project_path(config, original)
    plan = ex._replan(config, original, config["manifest"])
    if plan["size_measurement"] != config["size_measurement"]:
        raise ex.SourceVersionChanged("The reviewed source and configuration token inventory changed")
    if plan["manifest_sha256"] != config["selection"]["manifest_sha256"]:
        raise RuntimeError("The plan no longer matches the reviewed manifest")
    readiness = _readiness(config, original, plan)
    ex._save(job_dir / "plan.json", plan)
    ex._save(job_dir / "execution-readiness.json", readiness)
    progress = ex._progress(config)
    ledger.set_head(progress, original=_sealed(original))
    _seal(ctx, progress)
    # What the controller plans the freeze from: the readiness audit's verdict (an observation in this layout),
    # the owner's leaf test policy and the steps this job's freeze takes (order).
    return {"outcome": "created", "capabilities": len(plan["capabilities"]),
            "retained_checks": len(plan["checks"]["retained"]), "prepare_checks": len(config["prepare_checks"]),
            "readiness": readiness.get("status"),
            "readiness_issues": sorted({issue.get("code") for issue in readiness.get("issues") or []
                                        if isinstance(issue.get("code"), str)}),
            "leaf_test_policy": policy_summary(config), "freeze_steps": list(order(config))}


def policy_summary(config):
    """The owner's leaf test policy as the freeze follows it: whether the test design is on, which
    knockouts a baseline runs and which scenario files designers may write
    (leaf_test_validity.DEFAULT_POLICY and OPTIONAL_POLICY: their defaults where it names none);
    None without check_validation, which turns the design off."""
    policy = config.get("check_validation")
    if not policy:
        return None
    return {"design": policy.get("design", True) is not False,
            "knockout_scope": policy.get("knockout_scope", "all"), "scenarios": policy.get("scenarios", "designed"),
            "strict": policy.get("strict") is True}


def _preparations(state, target="candidate"):
    """The preparations of the candidate's worktree that returned, newest first: (the operation,
    its record: the ``preparation`` artifact, see prepare_target). ``target``: those of the
    original's worktree instead (a call that names no target prepares the original)."""
    for op in reversed(state.history):
        if (op.get("tool") == "prepare_environment" and op.get("status") == "ok"
                and (op.get("params") or {}).get("target", "original") == target):
            found = next((item for item in reversed(op.get("artifacts") or []) if item["kind"] == "preparation"), None)
            yield op, ledger._content(state.job_dir, found) if found else {}


def prepared(state, target="candidate"):
    """What the preparations of the candidate's worktree recorded as put there by the owner's
    recipes, by relative path (the newest one's ``prepared_files``, which holds what the ones before
    it recorded too, see prepare_target: files, links as entries of their own and directories that
    held nothing); [] before one, and for a preparation recorded before they were. ``target``: the
    same of the original's worktree, which its preparations record since a baseline lends its
    exports what they left (_capture); [] for the preparations of a job that began before that."""
    newest = next(_preparations(state, target), None)
    return list(newest[1].get("prepared_files") or []) if newest else []


def _unsaved(op):
    """Whether the operation ``op`` of the job's history is a call of a saving tool (SAVING) that
    began and did not return: it raised, was stopped or cancelled, its worker died under it, or it
    still runs. Integration may have taken out what a recipe left beside the source, and the
    worktree a recovery returns to is the sealed candidate's tracked files without it
    (execution._rewind_worktree), under the attempt number the job held before."""
    return op.get("tool") in SAVING and op.get("status") not in ("ok", *NEVER_RAN)


def _before_fork(config, op):
    """Whether the operation ``op`` ran before this job was forked from another (job_debug.fork),
    in the job it was forked from: a fork's worktrees are made anew, with nothing a recipe left, so
    a preparation of the source job prepared another worktree than this one. False in a job that
    is no fork."""
    forked = (config.get("fork_of") or {}).get("time")
    if not forked:
        return False
    try:
        return datetime.fromisoformat(op["started_at"]) < datetime.fromisoformat(forked)
    except (KeyError, TypeError, ValueError):
        return True  # no time to tell it by: not a preparation this worktree is known to have had


def recipe_input(value):
    """A path a preparation recipe declares it builds from (one of its ``inputs``), as the job reads
    it: relative to the repository's root, with ``/`` between its names; None for anything else (no
    text, an absolute path, one that leaves the tree or is the root itself, a placeholder, a
    pattern: a path is taken as it is written, so ``pkg/ext/*.c`` would name a file no tree holds)."""
    if (not isinstance(value, str) or not value.strip() or "\\" in value or "\0" in value
            or any(mark in value for mark in "{*?[]")):
        return None
    path = PurePosixPath(value.strip())
    if path.is_absolute() or not path.parts or any(part in ("..", ".") for part in path.parts):
        return None
    return path.as_posix()


def declared_inputs(config):
    """The paths the owner's preparation recipes build from, as each recipe declares them (the
    optional ``inputs`` of a ``prepare_checks`` entry: files and directories of the repository, as
    a build script and the directory of an extension's sources): every recipe's, sorted and once
    each. None where a recipe declares none, or one that is no such path (recipe_input): a recipe
    is a command to the job, which cannot read from it what the build depends on, so without the
    owner's word for every recipe nothing is known, and the job prepares after every save as it
    always did (strategies.advice._at_once)."""
    found = set()
    for check in config.get("prepare_checks") or []:
        values = check.get("inputs") if isinstance(check, dict) else None
        paths = [recipe_input(value) for value in values] if isinstance(values, list) and values else [None]
        if None in paths:
            return None
        found.update(paths)
    return sorted(found) or None


def recipe_inputs(config):
    """The paths the owner's preparation recipes declare they build from (recipe_input), of the
    recipes that declare any: sorted, once each; [] where none does. declared_inputs answers only
    when every recipe declares its inputs, since it decides when the job builds. This answers for
    the recipes that do: what a recipe built from a path it names is a product of the preparation
    whatever the other recipes say, which is what the baseline records beside each entry the
    preparation left (baseline_guard._prepared's ``built_from``)."""
    found = set()
    for check in config.get("prepare_checks") or []:
        values = check.get("inputs") if isinstance(check, dict) else None
        found.update(filter(None, map(recipe_input, values if isinstance(values, list) else [])))
    return sorted(found)


def built_from(files, paths):
    """What a tree holds of the declared inputs ``paths`` (declared_inputs): one digest of those
    paths and of every file of ``files`` (execution._candidate_tree's: name -> what the file is)
    that is one of them or lies below one, and the paths of which the tree holds nothing (a file
    that is not there, a directory without a file): ``(sha256, absent)``."""
    held = {name: entry for name, entry in files.items() if entry.get("kind") != "missing"
            and any(name == path or name.startswith(path + "/") for path in paths)}
    absent = [path for path in paths if not any(name == path or name.startswith(path + "/") for name in held)]
    return records.digest({"paths": list(paths), "files": held}), absent


def awaited(state, paths):
    """The declared paths ``paths`` that a candidate of this job is expected to hold: the ones
    ``absent`` is said of (build_inputs, build_owner). Not a path of which the original holds
    nothing (a name written wrong), and not one below which every file that a capability owns is
    of a capability the selection does not keep (a host declares its recipes before the selection
    is made). No candidate ever holds such a path: counted as absent it kept every preparation
    waiting and every failure without an author, with a reason that said "not yet". The freeze's
    preparation of the candidate says in an event how many paths are left out (prepare_target)."""
    try:
        plan = ex._read(state.job_dir / "plan.json")
        kept = set(plan["selection"]["kept"])
        owned = [(node.get("id") in kept, name) for node in plan["capabilities"] for name in node.get("files") or []]
    except (OSError, ValueError, KeyError, TypeError):
        owned = []

    def keeps(path):
        below = [kept_one for kept_one, name in owned if name == path or name.startswith(path + "/")]
        return any(below) or not below
    original = ex._project_path(state.config, state.job_dir / ORIGINAL)
    return [path for path in paths if os.path.lexists(original / path) and keeps(path)]


def build_inputs(state):
    """What the candidate holds of the paths its recipes build from, where every recipe declares
    them (declared_inputs): ``{"sha256", "absent", "changed"}``; None without such a declaration and
    before the first candidate. ``absent``: the declared paths the candidate holds nothing of
    (built_from) and is expected to hold (awaited): while there is one, the build's entry or its
    sources are not written yet.
    ``changed``: what the candidate holds of them is not what the newest preparation of its worktree
    that returned ran on (its record's ``inputs_sha256``, see prepare_target; the freeze's first one
    ran on the original's files), or that one recorded none."""
    paths, files = declared_inputs(state.config), ((state.checkpoint or {}).get("candidate_tree") or {}).get("files")
    if paths is None or files is None or ledger.candidate(state) is None:
        return None
    digest, absent = built_from(ex._project_files(state.config, files), paths)
    newest = next(_preparations(state), None)
    return {"sha256": digest, "absent": awaited(state, absent),
            "changed": newest is None or newest[1].get("inputs_sha256") != digest}


def _original_passed(state):
    """Whether the newest preparation of the original's worktree that returned ran every recipe
    and none failed: what the recipes do on the files they were written for."""
    every = ["prepare-" + str(index) for index in range(1, len(state.config.get("prepare_checks") or []) + 1)]
    for op in reversed(state.history):
        if (op.get("tool") == "prepare_environment" and op.get("status") == "ok"
                and (op.get("params") or {}).get("target", "original") == "original"):
            found = next((item for item in reversed(op.get("artifacts") or []) if item["kind"] == "preparation"), None)
            record = ledger._content(state.job_dir, found) if found else {}
            return record.get("status") == "passed" and record.get("recipes") == every
    return False


def kept_inputs(state, paths):
    """The files the job keeps as the original's (capabilities.carried_paths: the manifest's
    ``carry`` as far as the selection keeps it) among the declared paths
    ``paths`` (a file that is one of them or lies below one), each with the digest of its bytes
    as the plan measured them: ``{name: sha256}``; {} where the plan keeps none there or cannot
    be read. The candidate's worktree holds these bytes at these paths, whatever an author wrote."""
    from ..capabilities import carried_paths
    try:
        plan = ex._read(state.job_dir / "plan.json")
        excluded = plan["size_measurement"]["excluded_files"]
        return {name: excluded[name]["sha256"] for name in carried_paths(plan)
                if any(name == path or name.startswith(path + "/") for path in paths)
                and isinstance(excluded.get(name), dict) and isinstance(excluded[name].get("sha256"), str)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def input_owners(state, paths):
    """The scopes of the plan's partition that own original files an author writes among the
    declared paths ``paths`` (a file that is one of them or lies below one), each with how many,
    in the partition's order: ``[(count, scope id)]``; [] where the plan cannot be read.

    A file the job keeps as the original's (kept_inputs) is counted for nobody: no author wrote
    it and none can change it. Counted, a directory of kept sources outweighed the one build
    file that compiles them (39 kept files against one setup.py in a recorded layout), and the
    scope named for a failed build was the kept capability's, whose author can do nothing about
    it, where the build entry's scope can."""
    from .. import scopes
    try:
        found = scopes._scopes(ex._read(state.job_dir / "plan.json"))
    except (OSError, ValueError, KeyError):
        return []
    kept = kept_inputs(state, paths)
    counted = [(sum(1 for name in scope.get("files") or []
                    if name not in kept and any(name == path or name.startswith(path + "/") for path in paths)),
                scope["id"]) for scope in found]
    return [item for item in counted if item[0]]


def build_owner(state):
    """Whose files a candidate's preparation that failed reads, as far as the job can tell: the
    scope one author call is made for, or why none is: ``(scope id, None)`` or ``(None, a key of
    NO_AUTHOR)``.

    A recipe that fails on a candidate fails on the candidate's own build files only where the
    job knows which files those are and that they are all written: every recipe declares the
    paths it builds from (declared_inputs), the candidate holds something of each (a build's
    entry that a later scope writes fails every recipe, and an author told so would write another
    scope's files), and the recipes passed on the original (else they fail for the machine or
    for themselves). The scope is then the one whose original files lie among the declared paths
    (input_owners, which counts the files an author writes and not those the job keeps as the
    original's: the build entry's scope, where the sources are kept): the one that owns the most
    of them, the
    earlier one where two own as many, since an author is lent the original's files of its own
    capabilities and is told to leave what other calls wrote. Not in a pair's draft job: its main
    job prepares the candidate it takes over in its own worktree, and makes the call there.

    "All written" is said of scopes, not of paths alone: a declared directory holds something as
    soon as the first scope that owns files in it is saved, while a scope of a later layer still
    owes its part of it. So none is named while a scope that owns files among the declared paths
    is not written yet (strategies.advice.unwritten): the recipes fail for the missing part, and
    an author called for it would be told to write another scope's files."""
    from .. import pair
    from ..strategies import advice
    config = state.config
    if pair.role(config) == "draft":
        return None, "draft"
    paths = declared_inputs(config)
    if paths is None:
        return None, "undeclared"
    files = ex._project_files(state.config, ((state.checkpoint or {}).get("candidate_tree") or {}).get("files")) or {}
    if awaited(state, built_from(files, paths)[1]):
        return None, "absent"
    if not _original_passed(state):
        return None, "original"
    owned = input_owners(state, paths)
    if not owned:
        return None, "unowned"
    if advice.unwritten(state, [name for _, name in owned]):
        return None, "unwritten"
    most = max(count for count, _ in owned)
    return next(name for count, name in owned if count == most), None


# A compiler's line for an error, at the start of a line of a recipe's output: "<file>:<line>:[<column>:] error"
# (gcc, clang) or "<file>(<line>[,<column>]): error" (nvcc, MSVC), also "fatal error". Nothing after the word is read.
_DIAGNOSTIC = re.compile(r"^[ \t]*([^\s:()]{1,300})(?::(\d{1,7})(?::\d{1,7})?:|\((\d{1,7})(?:,\d{1,7})?\)[ \t]?:)"
                         r"[ \t]*(fatal error|error)\b", re.M)


def _own_files(state):
    """The files of the job's current candidate that its author wrote, each with the digest of its
    bytes (the candidate's record: what its archive holds); {} where no record says. The verifier's
    files, which the candidate's worktree holds too, are none of them."""
    current = ledger.candidate(state)
    reference = next((item for item in ledger.recorded(state.history, state.progress) if item["id"] == current), None)
    files = ((ledger._content(state.job_dir, reference).get("archive") or {}).get("files") if reference else None)
    return dict(files) if isinstance(files, dict) else {}


def _places(row, own, root):
    """Where in the author's own files a recipe's output places its errors, as an author may be
    told: at most TOLD_PLACES of ``{"where", "type"}``, and no text of the output.

    A recipe runs in the candidate's worktree, which holds the verifier's tests, and it runs the
    candidate's own build files (a setup script, what that imports, the sources a compiler reads).
    Whatever it prints may therefore be a test's text, put there by a build file or quoted by a
    compiler, and no author may read a test. So this keeps the rule of every other word an author
    gets from a run (failure_digest): a closed vocabulary. A place is

    - a Python error the output states, as failure_digest reduced it when the recipe ran
      (``output_errors``): its ``where`` (file:line in function) and its ``type`` (a built-in
      exception's name), or
    - a compiler's error line (_DIAGNOSTIC): ``where`` is file:line and ``type`` the compiler's
      own word, ``error`` or ``fatal error``. The message after it is never read.

    In both, the file is one the candidate's author wrote (``own``: _own_files, by path below the
    worktree ``root``, as given or resolved), and for a compiler's line it still has the bytes the
    candidate was saved with and the line is one of its lines. So what prints the output can
    choose among the author's own file names and their line numbers, and nothing else."""
    from ..failure_digest import _SEGMENT, _facts, _roots
    from ..repair_policy import _text
    found, cache = [], {}

    def add(where, kind):
        if {"where": where, "type": kind} not in found:
            found.append({"where": where, "type": kind})

    for error in row.get("output_errors") or []:
        where, kind = (error.get("where"), error.get("type")) if isinstance(error, dict) else (None, None)
        if isinstance(where, str) and isinstance(kind, str) and where.split(" in ", 1)[0].rpartition(":")[0] in own:
            add(where, kind)
    for match in _DIAGNOSTIC.finditer(_text(row)):
        path, line = PurePosixPath(match.group(1)), int(match.group(2) or match.group(3))
        if path.is_absolute():
            path = next((path.relative_to(base) for base in _roots(root) if path.is_relative_to(base)), None)
        if path is None or not path.parts or not all(_SEGMENT.match(part) for part in path.parts):
            continue
        name = path.as_posix()
        facts = _facts(root, name, cache) if name in own else None
        if facts is not None and facts["sha256"] == own[name] and 1 <= line <= facts["lines"]:
            add(name + ":" + str(line), match.group(4))
    return found[:TOLD_PLACES]


def _kept_failure(state, failed, root):
    """What an author call is told of a failure whose output places no error in a file the
    candidate's author wrote, where the recipes build from files the job keeps as the original's
    (kept_inputs): ``{"kept_files", "kept_places"}``, or None where they build from none.

    The sources are the original's bytes, so when they no longer compile the cause is what
    compiles them: the build file an author wrote (a define or an option it dropped, a source
    missing from its list, an include directory). Every compiler error is then at a line of a
    kept file, and a linker's error names no place: before, no author was ever called, and the
    job went on with a build that could not pass. ``kept_places``: where the output of the
    recipes ``failed`` places errors in kept files, as _places gives them (a file of the plan's
    carry list with the bytes the plan measured, and a line of it: the same closed vocabulary),
    at most TOLD_PLACES; absent where it places none. ``kept_files``: the kept files those places
    name, or with no place at all the kept files among the declared inputs, the first KEPT_TOLD
    (``kept_files_more`` counts the rest)."""
    kept = kept_inputs(state, declared_inputs(state.config) or [])
    if not kept:
        return None
    places = []
    for _, row in failed:
        places.extend(place for place in _places(row, kept, root) if place not in places)
    places = places[:TOLD_PLACES]
    named = sorted({place["where"].split(" in ", 1)[0].rpartition(":")[0] for place in places}) or sorted(kept)
    return {"kept_files": named[:KEPT_TOLD], **({"kept_files_more": len(named) - KEPT_TOLD} if len(named) > KEPT_TOLD else {}),
            **({"kept_places": places} if places else {})}


def build_failure(state):
    """The candidate's preparation that failed for good, where one author call is made for it:
    ``{"scope", "inputs_sha256", "recipes"}``; None otherwise.

    The newest preparation of the candidate's worktree that returned is one with every recipe
    that failed by a recipe's own exit, under the attempt number the job holds (the candidate is
    the one it ran on), the one before it was such a one too, and none is due any more
    (preparation_due): the second of two, after which the job goes on. That nothing is due does
    not say so alone: after a preparation that passed, one failure made by hand (an agent's, the
    owner's) leaves nothing due either, and a single failure is as likely the machine's (an
    index that did not answer) as the candidate's. ``scope`` is the scope that owns the build's files (build_owner; None
    is returned where it names none, and for a record without ``inputs_sha256``, which no later
    failure could be told from). ``recipes``: for each recipe that did not pass, at most
    TOLD_RECIPES (``more`` counts the others), its prepare-N id, the status the job gave it and
    the places in the author's own files that its output names (_places). None too where no recipe
    has such a place: an author with nothing to go by would spend a call of the job's on a guess.
    But where the recipes build from files the job keeps as the original's: then the failure is
    told with those files (``kept_files``, ``kept_places``: _kept_failure) to the scope that owns
    the build's written files, since the kept sources are compiled by a build file of its author.

    Before, such a failure reached no author: the event called it none of the candidate's code,
    the next scopes were written on top of a build that could not pass, and the job delivered
    with a gap. The mainline now makes one author call for the scope (strategies.advice._build_call),
    and that call, or any call of a controller's for the same scope while the failure stands, is
    told ``recipes`` (authoring.request_feedback: feedback.preparation_failure). It is told
    places and never text: the first form of this handed over the end of what the recipes
    printed, and a build file that printed a test put that test before the next author."""
    config = state.config
    if (declared_inputs(config) is None or layout(config) != "separate" or state.checkpoint is None
            or ledger.candidate(state) is None):
        return None
    made = _preparations(state)
    (op, record), (_, before) = next(made, (None, {})), next(made, (None, {}))
    every, attempt = ["prepare-" + str(index) for index in range(1, len(config["prepare_checks"]) + 1)], state.checkpoint["attempt"]
    if (record.get("status") != "failed" or record.get("recipes") != every or record.get("changed_source")
            or not record.get("inputs_sha256") or record.get("attempt") != attempt
            or before.get("status") != "failed" or before.get("recipes") != every or before.get("attempt") != attempt
            or _before_fork(config, op) or preparation_due(state) is not None):
        return None
    scope = build_owner(state)[0]
    from ..check_executor import EXCLUDED
    failed = [(name, row) for name, row in zip(record["recipes"], record.get("results") or [])
              if isinstance(row, dict) and row.get("status") != "passed" and row.get("reason") != EXCLUDED]
    if scope is None or not failed:
        return None
    own, root = _own_files(state), ex._job_worktree(state.config)
    told = [{"id": name, "status": row.get("status"), "places": _places(row, own, root)}
            for name, row in failed[:TOLD_RECIPES]]
    kept = None if any(item["places"] for item in told) else _kept_failure(state, failed[:TOLD_RECIPES], root)
    if not any(item["places"] for item in told) and kept is None:
        return None
    return {"scope": scope, "inputs_sha256": record["inputs_sha256"], "recipes": told, **(kept or {}),
            **({"more": len(failed) - TOLD_RECIPES} if len(failed) > TOLD_RECIPES else {})}


BUILD_TOLD = "build_calls"  # in the job's progress: {scope: the attempt of the candidate whose failed build its author call was told}


def build_told(state, scope):
    """The candidate, by its attempt number, whose failed build an author call for ``scope`` was told
    (the call leaves it in the job's progress when its feedback holds the failure:
    authoring.run_agent), while no preparation of a later candidate has passed with every
    recipe; None where no call for the scope was told such a failure, or the build passed after
    the telling: what fails after that is another failure, and its count starts anew.

    This is what "its author call" means for the stop rule. Before, every call that named the
    scope and began while some failed preparation stood counted, over the whole journal: the
    scope's first writing, a call made for something else and told nothing of the build, a call
    whose repair held until a later call broke the build again. Such a build got no author call
    at all and was given up with a suggestion."""
    told = (state.progress.get(BUILD_TOLD) or {}).get(scope)
    if type(told) is not int or passed_after(state, told):
        return None
    return told


def passed_after(state, attempt):
    """Whether a preparation of the candidate's worktree with every recipe has passed on a candidate
    later than the one with the attempt number ``attempt``: the build that failed there was
    repaired since, whatever a preparation after that says. False for an ``attempt`` that is no
    number (a record made before attempts were kept)."""
    if type(attempt) is not int:
        return False
    every = ["prepare-" + str(index) for index in range(1, len(state.config.get("prepare_checks") or []) + 1)]
    return any(record.get("status") == "passed" and record.get("recipes") == every
               and type(record.get("attempt")) is int and record["attempt"] > attempt
               for _, record in _preparations(state))


def preparation_due(state):
    """Why the candidate's preparation is the job's next step now, or None while none is:
    ``{"missing": [...], "failed": bool}``, with ``"unfinished": True`` where that is why, and with
    ``"changed": True`` where nothing is missing and the candidate's files are why.

    ``changed``: the candidate holds other files than the newest preparation of its worktree ran on
    (that record's ``tree_sha256``, of the tree as it was when the recipes began; the sealed
    candidate's files are the checkpoint's). What the recipes built is then of other code: of the
    original's, after the freeze's preparation, and of the candidate before, after every later
    one. A recipe that compiles the project into a directory integration leaves alone (``build``,
    ``dist``, ``target``: rewrite.TOP_LEVEL_OUTPUT_DIRS and the unmeasured directories) leaves
    nothing that a save takes out, so nothing was ever missing and no preparation was due: every
    check that started a program from there ran the build of the freeze, which is the original's
    code, and passed on any candidate. So a preparation is due for a tree the recipes have not
    run in, whatever they leave and wherever: they run in the candidate's worktree, where such a
    directory survives, so a build tool rebuilds what the changed files need. Not for a tree that
    is the one the newest preparation ran on (a save that was refused, a candidate restored to
    the files prepared last), and not after a record without the digest (a job that began before
    there was one keeps the rule it began under). In a fork (job_debug.fork) a preparation of
    before the fork ran in the worktree of the job it was forked from, whatever files it ran on:
    the fork's own worktree was made anew and holds nothing a recipe built, so one is due there
    for the same files too (_before_fork, the rule for what is missing).

    ``missing``: what the owner's recipes put into the candidate's worktree (prepared) and is not
    there, by relative path. Every save integrates a candidate, which deletes every file and link
    beside the source that is not the verifier's and then every directory left holding nothing
    (rewrite.integrate): a built extension, a copied binary, a link to a directory, a directory a
    recipe made, with the rest. The checks of the new candidate then fail for what is missing and
    say nothing of its code. An entry is there while its path is (the link itself for a link,
    whether or not what it points to exists), which is how rewrite.replaceable lists it.

    A preparation is due for what is missing until one was made for the worktree as it stands: one
    with every recipe (one made by hand with some of them leaves what the others make missing, and
    ends nothing that is due) that ran under the attempt number the job holds (its record's
    ``attempt``: every save takes a number, one that is refused too), after every call of a saving
    tool that began and did not return (_unsaved: its integration may have run, and the number is
    the old one), and in a fork after the fork (_before_fork). After such a preparation nothing is
    due for what is missing:
    recipes that cannot build from this candidate would otherwise be run without end, and what
    went missing since went missing under the job's own checks (a check that removes what a recipe
    left does so on the original too; were it due again, each comparison would be followed by a
    preparation and by the comparison again).

    ``unfinished``: a preparation of the candidate began and did not end with every recipe, and
    none with every recipe has returned since. Its worker was killed, held or stopped inside it, or
    it raised (the operation has no result: the recipes may have run in part), or it was made with
    some of the recipes while one was due. One is due then whatever is missing: recipes that had
    put every recorded name back and were not done (a later recipe that finishes in place what an
    earlier one built, a file still being written) leave nothing missing, and the candidate would
    be compared half prepared. Not in a fork for what its source job left unfinished.

    ``failed``: the one preparation made for the worktree as it stands did not pass (a recipe
    failed: a path that was not there for a moment, a build that timed out). It is made once more,
    whatever is missing, and whatever that second one says the job goes on: a second failure is
    final. It is the recipes' own, or the candidate's build files': where the job can tell whose
    files the recipes read, one author call is made for it (build_failure). Each failure of a
    preparation the job owes is said in an event, the second as the one after which the job goes
    on (prepare_target), and a delivery of a candidate whose newest preparation failed has a gap
    for it (preparation_failed).

    None where nothing can be due: no recipe, no candidate yet, and the shared layout (prepared once,
    as the original).

    While one is due the tools that observe the candidate refuse (job_tools.verify._unprepared):
    what they would see is no evidence of its code. The job makes it by itself: as the mainline's
    step, before whatever else was chosen (strategies.advice.owed), or, where every recipe declares
    the paths it builds from and the save changed none of them or the candidate does not hold
    them all yet, only before the next step that observes the candidate or delivers it
    (strategies.advice._at_once and ready)."""
    config = state.config
    if (not config.get("prepare_checks") or layout(config) != "separate" or state.checkpoint is None
            or ledger.candidate(state) is None):
        return None
    every = ["prepare-" + str(index) for index in range(1, len(config["prepare_checks"]) + 1)]
    attempt, newest, made, lost, unfinished = state.checkpoint["attempt"], None, [], False, False
    elsewhere = False  # the newest preparation ran in another job's worktree: this one is a fork of that job
    for op in reversed(state.history):
        prepares = op.get("tool") == "prepare_environment" and (op.get("params") or {}).get("target") == "candidate"
        if _unsaved(op):
            lost = True  # no preparation before it is one of the worktree as it stands
        elif prepares and op.get("status") == "ok":
            found = next((item for item in reversed(op.get("artifacts") or []) if item["kind"] == "preparation"), None)
            record = ledger._content(state.job_dir, found) if found else {}
            if newest is None:
                newest, elsewhere = record, _before_fork(config, op)
            if lost or "attempt" not in record or record["attempt"] != attempt or _before_fork(config, op):
                break
            if record.get("recipes") != every:
                # Some of the recipes: no preparation of the worktree as it stands. Made while one was due,
                # and none with every recipe since: one is due still, whatever it put back.
                unfinished = unfinished or (record.get("owed") is True and not made)
                continue
            made.append(record)
            if len(made) == 2:
                break
        elif prepares and op.get("status") not in NEVER_RAN and not made and not _before_fork(config, op):
            unfinished = True  # it began and did not return, and none with every recipe has returned since
        if lost and newest is not None:
            break
    if newest is None:
        return None
    worktree = ex._job_worktree(state.config)
    missing = [name for name in newest.get("prepared_files") or [] if not os.path.lexists(worktree / name)]
    failed = len(made) == 1 and made[0].get("status") != "passed"
    held = (state.checkpoint.get("candidate_tree") or {}).get("files")
    changed = (not made and held is not None and newest.get("tree_sha256") is not None
               and (elsewhere or newest["tree_sha256"] != records.digest(held)))
    if unfinished or failed or (not made and missing) or changed:
        return {"missing": missing, "failed": failed, **({"unfinished": True} if unfinished else {}),
                **({"changed": True} if changed and not missing else {})}  # said where nothing else says why
    return None


def preparation_owed(state):
    """What the owner's recipes put into the candidate's worktree and is missing while its
    preparation is due (preparation_due's ``missing``); [] while none is due, and for one that is
    due only because the preparation before it failed or did not end, with everything in its place."""
    due = preparation_due(state)
    return due["missing"] if due else []


def preparation_failed(state):
    """What a preparation of the candidate's worktree that did not pass says, in numbers, while no
    preparation with every recipe has passed since: how many recipes ran (``recipes``), how many
    of them did not pass (``not_passed``: not one its owner excluded because it cannot be executed
    here, which did not run) and whether one changed the candidate's source (``changed_source``).
    The newest such preparation that returned is the one read. None where the newest one with
    every recipe passed and none failed since, where none returned and where nothing prepares a
    candidate (no recipe, the shared layout, before the first candidate).

    Whatever was observed of the candidate since was observed beside recipes that failed: a
    delivery says so as a gap (acceptance's candidate_preparation_not_passed). It is the state
    after the preparation a job owes has failed and been made once more (preparation_due), and
    after a call of an agent's or an owner's own that failed. Only a preparation that runs every
    recipe and passes ends it: one with some of the recipes that passes says nothing of the
    recipe that failed (before, such a call closed the gap)."""
    config = state.config
    if (not config.get("prepare_checks") or layout(config) != "separate" or state.checkpoint is None
            or ledger.candidate(state) is None):
        return None
    record = _failed_preparation(state)
    if record is None:
        return None
    from ..check_executor import EXCLUDED
    rows = [row for row in record.get("results") or [] if isinstance(row, dict)]
    return {"recipes": len(record.get("recipes") or []),
            "not_passed": sum(1 for row in rows if row.get("status") != "passed" and row.get("reason") != EXCLUDED),
            **({"changed_source": True} if record.get("changed_source") else {})}


def _failed_preparation(state):
    """The record of the candidate's preparation that did not pass, while no preparation with every
    recipe has passed since (preparation_failed says when: the newest one that returned and
    failed); None otherwise. The caller knows that the job prepares a candidate."""
    every = ["prepare-" + str(index) for index in range(1, len(state.config["prepare_checks"]) + 1)]
    record = next((record for _, record in _preparations(state) if record.get("status") == "failed"
                   or record.get("status") == "passed" and record.get("recipes") == every), {})
    return record if record.get("status") == "failed" else None


def _own_exit(row):
    """Whether a recipe's result ``row`` says that the recipe ran and failed by its own exit: a status
    its command ended with, from 1 to 128. Not one that was ended from outside or never ran: its
    time ran out, its processes or its memory passed a limit, its output passed the limit, a
    signal ended it (the system's, for memory: a negative status, or one above 128, which is how a
    shell and a launcher say that a signal ended what they started), or it could not be started."""
    return row.get("status") == "failed" and type(row.get("exit_code")) is int and 0 < row["exit_code"] <= 128


def not_built(state, record=None):
    """How the candidate's files were never built, or None: ``{"ended": "failed" | "limit"}``.
    ``record``: the record of a preparation that has just ended and is not on the journal yet
    (prepare_target, for what its event says); without it the newest one that did not pass, once
    none is due any more.

    The candidate's preparation did not pass (preparation_failed: after the second of the job's
    two, or after a call by hand), the newest preparation with every recipe that passed ran on
    other files than the sealed candidate's (its record's ``tree_sha256``), or none ever passed in
    this worktree, and the recipes passed on the original (_original_passed). What the worktree
    holds of an earlier build is then of other code (the original's, where it was the freeze's, or
    an earlier candidate's), wherever it lies and whatever a check would find there, and a build
    that takes its products away leaves nothing. Either way no check can say anything of this
    candidate, and the job does not ask one (job_tools.verify.observe_behavior):

    - ``failed``: every recipe that did not pass failed by its own exit (_own_exit), or a recipe
      changed the candidate's source (``changed_source``: an author's file where the build writes).
      The candidate does not build, and a candidate that does not build is a wrong candidate, not
      an unmeasured one: its comparison has regressed, each retained check for the reason
      candidate_not_built, and a repair's author is told where the build failed (unbuilt_told).
      Before, such a comparison read checks_passed on the build of the freeze, and its delivery
      alone carried a gap; an earlier form of this rule called it unverified, and only where
      files that Git ignores lay in two kinds of directory.
    - ``limit``: a recipe was ended for a limit or could not be started. Nothing is known of the
      candidate: its comparison is unverified for the issue candidate_preparation_limit_reached,
      a gap, never a regression.

    None, and the comparison is what it always was (a failed preparation is a gap of the
    delivery alone): after a preparation of these very files that passed (a failed call by hand
    after it is no such case), in a job whose preparations were recorded without the digest (it
    keeps the rule it began under: neither the failed record nor the one that passed is read
    without it), and where the recipes did not pass on the original either (they fail for the
    machine or for themselves, and nothing of that says the candidate is wrong)."""
    config = state.config
    if (not config.get("prepare_checks") or layout(config) != "separate" or state.checkpoint is None
            or ledger.candidate(state) is None):
        return None
    if record is None:
        # While a preparation is due the job has one more to make, and nothing observes the candidate before it.
        record = _failed_preparation(state) if preparation_due(state) is None else None
    held = (state.checkpoint.get("candidate_tree") or {}).get("files")
    if record is None or record.get("status") != "failed" or record.get("tree_sha256") is None or held is None:
        return None
    every = ["prepare-" + str(index) for index in range(1, len(config["prepare_checks"]) + 1)]
    passed = next((item for _, item in _preparations(state)
                   if item.get("status") == "passed" and item.get("recipes") == every), None)
    if passed is not None and passed.get("tree_sha256") in (None, records.digest(held)):
        return None
    if not _original_passed(state):
        return None
    from ..check_executor import EXCLUDED
    missed = [row for row in record.get("results") or []
              if isinstance(row, dict) and row.get("status") != "passed" and row.get("reason") != EXCLUDED]
    own = all(_own_exit(row) for row in missed) and bool(missed or record.get("changed_source"))
    return {"ended": "failed" if own else "limit"}


def unbuilt_told(state):
    """What a repair's author is told of a candidate that does not build (not_built: ended failed):
    ``{"recipes": [{"id", "status", "places"}], "more", "changed_source", "kept_files",
    "kept_places"}``; None for any other candidate.

    What the build said, held to the bound every word of a recipe's output has (_places: a recipe
    runs beside the verifier's tests, and a compiler quotes the line it fails at, so its text may
    carry a test to an author): for each recipe that did not pass, at most TOLD_RECIPES (``more``
    counts the others), its prepare-N id, how it ended, and the places in the author's own files
    that its output names, at most TOLD_PLACES of file:line with the compiler's own word or the
    exception's class. No place where the output names none in such a file (a linker's error, a
    failure in a file of the verifier's): the author is still told that the build failed, and
    which recipe. ``changed_source``: a recipe changed a file of the candidate's or left one that
    Git does not ignore, which the job undid: an author's file lies where the build writes.
    ``kept_files``, ``kept_places``: where no place is in the author's own files and the recipes
    declare that they build from files the job keeps as the original's (_kept_failure)."""
    found = not_built(state)
    if found is None or found["ended"] != "failed":
        return None
    from ..check_executor import EXCLUDED
    record = _failed_preparation(state)
    failed = [(name, row) for name, row in zip(record.get("recipes") or [], record.get("results") or [])
              if isinstance(row, dict) and row.get("status") != "passed" and row.get("reason") != EXCLUDED]
    own, root = _own_files(state), ex._job_worktree(state.config)
    told = [{"id": name, "status": row.get("status"), "places": _places(row, own, root)}
            for name, row in failed[:TOLD_RECIPES]]
    kept = None if any(item["places"] for item in told) else _kept_failure(state, failed[:TOLD_RECIPES], root)
    return {"recipes": told, **({"more": len(failed) - TOLD_RECIPES} if len(failed) > TOLD_RECIPES else {}),
            **({"changed_source": True} if record.get("changed_source") else {}), **(kept or {})}


def _tracked(root):
    """The files Git tracks in the worktree ``root``, by relative path: the candidate's own."""
    return set(filter(None, ex._git(root, "ls-files", "-z").stdout.decode().split("\0")))


def _left(root, entries):
    """What lies beside the candidate's source in its worktree ``root``, of ``entries``
    (rewrite.replaceable(root): what the next save takes out): every entry that is no file of the
    candidate itself, which Git tracks there. As their number and one digest of their names, so a
    preparation's record says what it left without a bound on how much that is."""
    names = sorted(entries - _tracked(root))
    return {"entries": len(names), "sha256": records.digest(names)}


def _began_since(state, target="candidate"):
    """Whether a preparation of the candidate began and did not return since the last one that
    returned, or since the worktree was made (the job's freeze; in a fork, the fork): its worker
    was killed, held or stopped inside it, or it raised. Its recipes may have made what they make,
    in part or all of it, and nothing recorded that. ``target``: the same of the original."""
    for op in reversed(state.history):
        if (op.get("tool") == "prepare_environment"
                and (op.get("params") or {}).get("target", "original") == target):
            if op.get("status") == "ok" or _before_fork(state.config, op):
                return False
            if op.get("status") not in NEVER_RAN:
                return True
    return False


def _environment(record):
    """What a preparation's record says of the environment it left the candidate in, for telling
    whether two preparations left the same: each recipe that ran with how it ended, whether one
    changed the candidate's source, and what lay beside the source afterwards (``left``, see
    _left: the names, never what a file holds, so a built binary whose bytes differ from one
    build to the next is the same entry). None for a record that does not say what it left (one
    made before preparations recorded it)."""
    if not isinstance(record.get("left"), dict):
        return None
    return {"recipes": [[name, row.get("status")] for name, row
                        in zip(record.get("recipes") or [], record.get("results") or [])],
            "changed_source": record.get("changed_source") is True, "left": record["left"]}


@tool("prepare_environment", "freeze", "Run the owner's preparation recipes in the original's worktree (target "
      "original, the default) or the candidate's: every one, or those check_names names by their prepare-N ids. A "
      "recipe that fails is a result. Preparing advances the target's environment revision, so evidence observed "
      "before is stale; preparing the original also makes its baselines stale. Blocked when no recipe would run. "
      "The candidate's preparation is made again by the job itself, with every recipe, after a save whose candidate "
      "no longer holds a file, a link or an empty directory that a preparation put beside the source "
      "(prepared_files in its result counts what the preparations recorded, prepared_in_place how many of them "
      "are there now), and for every candidate that holds other files than its last preparation ran on, wherever "
      "the recipes build: no call is needed for it, and until it is made the tools that observe the candidate are "
      "blocked. Where every recipe declares the paths it builds from (the owner's inputs), the job makes it right "
      "after a save only when the save changed one of those paths, the candidate holds them all and every scope "
      "that owns files among them is written, and otherwise "
      "before the next tool that observes the candidate, or before its delivery. "
      "Such a preparation that leaves beside the source what the preparation before it left, with every "
      "recipe ending as it ended then, leaves the revision as it was (revision_kept): the evidence of the same "
      "code stays current. One that fails is made once more by the job, and so is one that began and did not "
      "return; a second failure is said in an event, and from a preparation that failed until one with every "
      "recipe passes a delivery of the candidate has the gap candidate_preparation_not_passed. A candidate whose "
      "recipes failed so by their own exit, or changed its source, where they passed on the original, was not "
      "built: compare_behavior then runs no check, every retained check has failed for the reason "
      "candidate_not_built, the comparison is regressed, and a repair's run_agent call is told the places in its "
      "own files that the recipes' output names. One whose recipe was ended for a limit (its time, its memory) or "
      "could not be started is not known to be wrong: its comparison runs no check and is unverified with the "
      "issue candidate_preparation_limit_reached. Where the recipes "
      "declare their inputs, the candidate holds them all and the recipes passed on the original, the second "
      "failure's result names the scope that owns those paths (author_scope) where the recipes' output places an "
      "error at a line of a file the candidate's author wrote: a run_agent call for that scope is told those places "
      "(never a word of the output), and the mainline makes one such call by itself. Where the output places no "
      "error in such a file and the recipes build from files the job keeps as the original's, the scope that owns "
      "the build's written files is named all the same, and its call is told which kept files fail. "
      "After that one call a build that fails twice again gets no further author call: the job says in an event "
      "(carry_suggested) and in its delivery's result (carry_suggestions) which of the original's files to keep in a "
      "next run, and goes on.",
      params={"target": {"type": "string", "enum": list(REVISION)},
              "check_names": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 100},
                              "maxItems": 1000, "uniqueItems": True}},
      requires=_created, effects="execute_checks write_state write_evidence")
def prepare_target(ctx, target="original", check_names=None):
    if _shared(ctx):
        # The shared layout's one worktree is prepared once, with every recipe, before it is planned again.
        if target != "original" or check_names is not None:
            raise Refused("The shared worktree is prepared once, as the original, with every recipe")
        if ctx.checkpoint or any(op["tool"] == "prepare_environment" and op["status"] == "ok" for op in ctx.state.history):
            raise Refused("The shared worktree was prepared already")
        return _shared_preparation(ctx)
    config, job_dir = ctx.config, ctx.job_dir
    recipes = {"prepare-" + str(index): check for index, check in enumerate(config["prepare_checks"], 1)}
    unknown = [name for name in check_names or [] if name not in recipes]
    if unknown:
        raise Refused("Not a preparation recipe of this job: " + ", ".join(unknown[:5])
                      + " (name the owner's recipes by their prepare-N ids)")
    chosen = [name for name in recipes if check_names is None or name in check_names]
    if not chosen:  # nothing would run, so nothing an observation depends on changes: no revision is spent
        raise Refused("No preparation recipe to run (the owner configured none, or check_names names none); the "
                      "environment revision stays")
    progress = ex._progress(config)
    root = original_root(job_dir, progress) if target == "original" else ctx.worktree
    before = ex._candidate_tree(root)
    # What lies beside the candidate's source before the recipes run, and what earlier preparations put there.
    beside, earlier = (rewrite.replaceable(root), prepared(ctx.state)) if target == "candidate" else (None, [])
    declared = declared_inputs(config) if target == "candidate" else None
    if beside is not None and _began_since(ctx.state):
        # What a preparation that did not return may have left is not "there before": of what lies there, only
        # the candidate's own files are. Otherwise this preparation records nothing of it. Where the first
        # one of a job, at its freeze, was left after a recipe had made its product, the one that made it
        # again recorded no entry, nothing was ever missing after a save, and every candidate of the job
        # was compared without what the recipes leave. (An entry Git ignores that something else left there
        # since the last preparation that returned is recorded with them: it counts as missing after the
        # next save and costs nothing more than the preparation that save is followed by anyway.)
        beside &= _tracked(root)
    # The same of the original's worktree: what its recipes leave beside the source is what an export of its
    # commit lacks (a module a build generates, which Git ignores; every check that imports it failed its
    # control there and was a valid test of no leaf). The job's next baseline records what of it is there,
    # and its exports are lent that (baseline_guard.capture's ``prepared``). After a preparation that did not
    # return, as above: of what lies there, only the original's own files were there before.
    aside = rewrite.replaceable(root) if target == "original" else None
    if aside is not None and _began_since(ctx.state, "original"):
        aside &= _tracked(root)
    # Whether this is the preparation the job owes, and why: a save took out what the recipes had left, or
    # the preparation before this one failed (preparation_due). Read now, before the revision is sealed.
    due = preparation_due(ctx.state) if target == "candidate" else None
    owed = due is not None
    # The preparation in force: the newest one of the candidate's worktree that returned, while the revision
    # it left is the one the candidate has. Whatever was observed under that revision was observed in what
    # that preparation left. None after a preparation that did not return (it sealed a revision that no
    # preparation ended under).
    newest = in_force = next(_preparations(ctx.state), (None, None))[1] if target == "candidate" else None
    if in_force is not None and in_force.get(REVISION[target]) != ledger.revisions(progress)[REVISION[target]]:
        in_force = None
    # Sealed before anything runs: an interrupted preparation may have changed the environment too.
    revision = ledger.revisions(progress)[REVISION[target]] + 1
    ledger.set_head(progress, **{REVISION[target]: revision})
    _seal(ctx, progress)
    ex._event(job_dir, "preparing", "Running the owner's preparation recipes in the " + target + "'s worktree.")
    if declared is not None and ctx.checkpoint is None and len(awaited(ctx.state, declared)) < len(declared):
        # Said once, at the freeze, where the worktree holds the original's files: a path that is left out is
        # most often one the owner wrote wrong.
        ex._event(job_dir, "preparing", "Of the " + str(len(declared)) + " paths the owner's recipes declare as their "
                  "inputs, " + str(len(declared) - len(awaited(ctx.state, declared))) + " are not waited for: the "
                  "original holds nothing of them, or only files of capabilities the selection does not keep. A "
                  "candidate is prepared without them.", event_codes=["preparation_inputs_not_awaited"])
    checks = ex.checks_api._checks(ex._replace(copy.deepcopy([recipes[name] for name in chosen]),
                                               {**ctx.paths(), "worktree": str(root)}))
    # A recipe may fetch what the project needs: it keeps the network where it runs confined (check_sandbox)
    # unless it says otherwise, as the fixed pipeline's preparation does (execution._checks_phase).
    rows = dict(zip(chosen, (ex.checks_api._run_check(root, {"network": True, **check}) for check in checks)))
    strayed = ex._candidate_tree(root) != before
    if strayed and owed:
        # A recipe left something beside the candidate's source that Git does not ignore, or changed a file of
        # it. For the preparation the job owes after a save that is no end of the worker (it ended there after
        # every save, and each resume went on to compare after a preparation that was refused): the worktree is
        # returned to the sealed candidate as a resume returns it (what Git ignores stays), and the preparation
        # is recorded as one that failed.
        ex._rewind_worktree(config, ctx.checkpoint)
        ex._event(job_dir, "preparing", "A preparation recipe changed the candidate's source or left a file "
                  "beside it that Git does not ignore. The worktree was returned to the candidate, and the "
                  "preparation counts as failed.", event_codes=["preparation_changed_source"])
    if strayed and (not owed or ex._candidate_tree(root) != before):
        raise RuntimeError("Preparation changed the " + target + "'s source or resources")
    # A recipe its owner excluded because it cannot be executed here did not run: no failure (execution._checks_phase).
    from ..check_executor import EXCLUDED
    skipped = [name for name, row in rows.items() if row.get("reason") == EXCLUDED]
    missed = [{"id": name, "status": row["status"], "exit_code": row.get("exit_code")}
              for name, row in rows.items() if row["status"] != "passed" and name not in skipped]
    status = "failed" if missed or strayed else "passed"
    # What the recipes left where the next candidate's integration deletes it (rewrite.replaceable: files, links
    # as entries of their own and directories that hold nothing): what these recipes made, and everything the
    # preparations before this one recorded, there now or not. A recipe that cannot build from this candidate,
    # or that failed this once, must not make the job forget what a later candidate is owed (before, the record
    # held what was there, and one such preparation ended the rule for the rest of the job).
    made, kept, there = {}, False, 0
    if beside is not None:
        now = rewrite.replaceable(root)
        files = sorted((now - beside) | set(earlier))
        there = sum(1 for name in files[:PREPARED] if os.path.lexists(Path(root) / name))
        ran = {"recipes": list(rows), "results": list(rows.values()), "left": _left(root, now),
               **({"changed_source": True} if strayed else {})}
        # The preparation the job owes puts the candidate's environment back. Where it ran every recipe and left
        # what the preparation in force left (_environment: each recipe ended as it ended then, and the same
        # entries lie beside the source, were they none), the candidate's environment is the one the observations
        # under the revision in force were made in: the revision that was sealed before the recipes ran is given
        # back, so the evidence of the same code stays current (a restored candidate, a save of unchanged files)
        # and saving a candidate again is no way to a second comparison or measurement of it. What it left is
        # compared, not what was ever recorded: recipes that build less beside a candidate than beside the
        # original, or nothing, put back what was there all the same. Any other preparation keeps the advanced
        # revision, as ever: one that left another entry or one fewer, one whose recipe ended another way (the
        # first that passes after one that failed: what was observed in between was observed without what the
        # recipes leave), one that follows a preparation with some of the recipes or one that did not return,
        # one of some of the recipes itself, and every call that was not owed.
        kept = (owed and list(rows) == list(recipes) and in_force is not None
                and _environment(in_force) == _environment(ran))
        if kept:
            revision -= 1
            ledger.set_head(progress, **{REVISION[target]: revision})
        made = {"prepared_files": files[:PREPARED], **({"prepared_files_omitted": len(files) - PREPARED}
                                                        if len(files) > PREPARED else {}),
                # The job's attempt number as this preparation found it (None before the seal). Every save takes
                # a number, so while the job holds this one the candidate is the one prepared here.
                "attempt": (ctx.checkpoint or {}).get("attempt"), "left": ran["left"],
                # How many of the recorded entries were there when the recipes had ended (the result's count).
                "prepared_in_place": there,
                # What the worktree held when the recipes ran, as one digest of its files (execution._candidate_tree's):
                # while the candidate holds other files than these, what the recipes built is of other code, and a
                # preparation is due for it (preparation_due).
                "tree_sha256": records.digest(before["files"]),
                # What the worktree held of the paths the recipes declare they build from, when they ran: the
                # next save is followed by a preparation at once only where it changed that (build_inputs).
                **({"inputs_sha256": built_from(ex._project_files(config, before["files"]), declared)[0]}
                   if declared is not None else {}),
                # Whether one was due when this one began: with some of the recipes it leaves it due.
                **({"owed": True} if owed else {}),
                **({"revision_kept": True} if kept else {}), **({"changed_source": True} if strayed else {})}
        if (owed and status == "passed" and list(rows) == list(recipes) and files and not there
                and not ((newest or {}).get("status") == "passed" and newest.get("prepared_in_place") == 0)):
            # The preparation the job owes passed and left nothing: of everything the preparations recorded, not one
            # entry is there. That is what a recipe keyed to a file of the original's layout does beside a candidate
            # that names the file otherwise (it exits 0 without building), and every check that needs the product
            # then fails for it. Before, only the two counts of the result said so. "Nothing", not "fewer than
            # recorded": the record keeps what every earlier preparation made, so a candidate whose build rightly
            # leaves one entry fewer, or one under another name, would be reported after every save. Said once
            # for preparations in a row that left nothing (the one before this one is on record as such): recipes
            # that build nothing from a candidate can be right, where the selection retired what they build.
            ex._event(job_dir, "preparing", "The candidate's preparation passed and left nothing beside the candidate's "
                      "source: none of the " + str(len(files)) + " files, links and directories the owner's recipes had "
                      "left before is there. That is right where the selection retired what the recipes build. Where "
                      "it did not, a recipe looks for a path of the original that this candidate does not have, or the "
                      "candidate's build entry builds nothing in place, and a check that needs what the recipes build "
                      "fails for that.", event_codes=["candidate_preparation_left_nothing"])
    author = None  # the scope an author call is made for, where this is a second failure the job can attribute
    if owed and status == "failed" and list(rows) == list(recipes):
        # Said, in numbers: which recipe failed is in the step's result, which the owner reads. Before, a job
        # whose agent did not answer went on to compare and to repair with no word that a preparation had failed.
        # Of a preparation with every recipe alone: one by hand with some of them is none of the job's two.
        why = (str(len(missed)) + " of " + str(len(rows)) + " recipes did not pass" if missed
               else "a recipe changed the candidate's source")
        if due["failed"]:  # the one before failed too: the job does not make it a third time
            # Whose files the recipes read, as far as the job can tell (build_owner). Before, this event said of
            # every such failure that checks then fail "not for the candidate's code": on a recorded run the
            # candidate's own extension did not compile, and three more scopes were written on top of it.
            author, reason = build_owner(ctx.state) if missed else (None, "source")
            kept_sources = False  # the failure is told with the kept files the recipes build from (_kept_failure)
            if author is not None:
                # An author is told places in its own files and nothing else (_places): no place, no call. But
                # where the recipes build from files the job keeps as the original's: what compiles those is the
                # build file of this scope's author, who is then told which kept files fail.
                own = _own_files(ctx.state)
                if not any(_places(rows[item["id"]], own, root) for item in missed[:TOLD_RECIPES]):
                    kept_sources = bool(kept_inputs(ctx.state, declared_inputs(config) or []))
                    if not kept_sources:
                        author, reason = None, "unplaced"
            if author is not None:
                # The stop rule (suggest): this scope's author was told a failure of this build (build_told), and
                # on a candidate after that one the recipes failed twice again. No further call is made for it; the
                # job says which of the original's files of the scope to keep next time and goes on to a
                # delivery with the gap. Told of this very candidate, the call is still the one to wait for.
                from . import suggest
                told = build_told(ctx.state, author)
                if told is not None and told < (ctx.checkpoint or {}).get("attempt", told):
                    suggest.build_stopped(ctx, author, declared_inputs(config) or [])
                    author, reason = None, "stopped"
            # What the comparison will say of this candidate (not_built), read from this preparation's record as
            # it is saved below: a candidate that does not build is a wrong candidate, one whose build was ended
            # for a limit an unmeasured one, and where neither can be said the comparison is what it always was.
            unbuilt = not_built(ctx.state, {"status": status, "recipes": list(rows), "results": list(rows.values()),
                                            **made})
            ended = unbuilt["ended"] if unbuilt else None
            gap = {"failed": "the candidate counts as not built: every check of its comparison has regressed "
                             "(candidate_not_built), a repair's author is told the places in its own files that the "
                             "recipes' output names, and a delivery of this candidate says so as a gap.",
                   "limit": "nothing is known of this candidate, since a recipe was ended for a limit or could not be "
                            "started: its comparison runs no check and is unverified "
                            "(candidate_preparation_limit_reached), and a delivery of this candidate says so as a gap."
                   }.get(ended, "a check that needs what the recipes leave beside the source fails for that, and a "
                                "delivery of this candidate says so as a gap.")
            said = {"failed": ["candidate_not_built"], "limit": ["candidate_preparation_limit_reached"]}.get(ended, [])
            if author is None:
                ex._event(job_dir, "preparing", "The candidate's preparation did not pass a second time (" + why
                          + "). The job goes on without it, and no author call is made for the build alone: "
                          + NO_AUTHOR[reason] + ". Until a preparation passes, " + gap,
                          event_codes=["candidate_preparation_failed", "candidate_preparation_given_up", *said])
            elif kept_sources:
                ex._event(job_dir, "preparing", "The candidate's preparation did not pass a second time (" + why
                          + "). The recipes passed on the original, the candidate holds every path they declare as "
                          "their inputs, and their output places no error in a file the candidate's author wrote, "
                          "while they build from files the job keeps as the original's: what fails may be how the "
                          "candidate's build files compile those kept files. An author call for " + author
                          + ", the scope that owns the build's written files, is told which kept files fail and at "
                          "which lines, and no word of that output (the job makes one such call by itself for a "
                          "failure, while it has author calls left). Until a preparation passes, " + gap,
                          event_codes=["candidate_preparation_failed", "candidate_preparation_given_up", *said])
            else:
                ex._event(job_dir, "preparing", "The candidate's preparation did not pass a second time (" + why
                          + "). The recipes passed on the original and the candidate holds every path they declare "
                          "as their inputs, so what fails may be the candidate's own files, which " + author
                          + " owns: an author call for that scope is told at which lines of its own files the "
                          "recipes' output places the errors, and no word of that output (the job makes one such "
                          "call by itself for a failure, while it has author calls left). Until a preparation "
                          "passes, " + gap,
                          event_codes=["candidate_preparation_failed", "candidate_preparation_given_up", *said])
        else:
            ex._event(job_dir, "preparing", "The candidate's preparation did not pass (" + why + "). The job makes "
                      "it once more before anything observes this candidate.",
                      event_codes=["candidate_preparation_failed"])
    if aside is not None:
        # What these recipes left, and what the original's preparations before this one recorded: a recipe that
        # failed this once does not make the job forget a file an export needs. A baseline measures what of it
        # is there when it is captured, so an entry that is gone costs nothing.
        names = sorted((rewrite.replaceable(root) - aside) | set(prepared(ctx.state, "original")))
        made = {"prepared_files": names[:PREPARED], **({"prepared_files_omitted": len(names) - PREPARED}
                                                        if len(names) > PREPARED else {})}
    ctx.save("preparation", {"target": target, REVISION[target]: revision, "status": status,
                             "recipes": list(rows), "results": list(rows.values()), **made})
    _seal(ctx, progress if kept else None)
    return {"outcome": status, "target": target, REVISION[target]: revision, "artifact": ctx.saved[-1]["id"],
            "recipes": len(rows), "passed": len(rows) - len(missed) - len(skipped), "not_passed": missed,
            **({"not_run": skipped} if skipped else {}),
            **({"prepared_files": len(made["prepared_files"]), "prepared_in_place": there}
               if beside is not None else {}),
            **({"author_scope": author} if author else {}),
            **({"revision_kept": True} if kept else {}), **({"changed_source": True} if strayed else {})}


def sessions(directory, *, own=True):
    """The agent sessions a freeze step started under ``directory``, where each session keeps its
    runner's records in a ``runner`` directory (leaf_test_design._run): how many ``started`` (a
    request was written), how many ``completed``, and the others by how they ended (``failed``: the
    status of their receipt, no_receipt for one that left none). None when no session started. The
    copies of the original a session or a trial works in (``workspace``, ``tree``) are not walked;
    with ``own`` neither are the directories of later design calls inside the first one's (call-<n>,
    execution._design_place). Counts only: nothing a session wrote is read but its receipt's status."""
    root, started, completed, failed = Path(directory), 0, 0, {}
    if not root.is_dir():
        return None
    for current, names, files in os.walk(root):
        names[:] = [name for name in names if name not in ("workspace", "tree")
                    and not (own and Path(current) == root and name.startswith("call-"))]
        if Path(current).name != "runner" or "request.json" not in files:
            continue
        started += 1
        try:
            status = json.loads((Path(current) / "run.json").read_text()).get("status") if "run.json" in files else None
        except (OSError, ValueError, AttributeError):
            status = None
        if status == "completed":
            completed += 1
        else:
            key = status if isinstance(status, str) and status else "no_receipt"
            failed[key] = failed.get(key, 0) + 1
    return {"started": started, "completed": completed, "failed": dict(sorted(failed.items()))} if started else None


def _shared_capture(ctx, force=False):
    """The shared layout's original baseline, captured in the one worktree (plugin's): once, and
    again where the job owes a capture (capture_owed: design_leaf_tests committed files since) or
    its caller asks for one regardless (``force``). Any other call before the seal is refused: no
    guard says here whether a saved baseline still holds, and nothing it was captured for changed."""
    config = ctx.config
    wrapper = Path(ctx.paths()["baseline_path"])
    # Whether a capture returned before (its record is there; a capture that failed since took the wrapper
    # with it), and whether a design committed files since that one.
    again = (ctx.job_dir / "baseline-result.json").is_file()
    designed = again and capture_owed(ctx.state) is not None
    if wrapper.exists():
        if not force and not designed:
            raise Refused("The original baseline is captured, and the plan it was captured for is the job's plan: "
                          "nothing is owed (force captures it again regardless)")
        wrapper.unlink()  # a capture writes its wrapper once; baseline-result.json keeps the old one until it returns
    ex._event(ctx.job_dir, "baseline", ("Freezing the original selected checks again, as the job's plan holds them "
                                        "now." if again else "Freezing the original selected checks before editing.")
              + (" Validating leaf tests with repeated runs and leaf knockouts." if "check_validation" in config else ""))
    from .. import check_executor
    moves = []

    def capture():
        told = STEP.get()
        if told is not None:
            told(stage="checks")  # a capture that begins again (a move to this machine) begins with its checks
        # The one worktree holds the original now and the candidate afterwards: what a check prints of
        # the tree's path is the same on both sides, and this capture does not ask about it (only one
        # whose candidates run in another tree does: baseline_guard.capture).
        plan = ctx.read("plan.json")
        found = ex.scoped.capture_capability_baseline(
            ctx.worktree, plan, output=ctx.paths()["baseline_path"], allow_execution=True,
            check_validation=config.get("check_validation"),
            _deadline=time.monotonic() + max(0, ex._deadline(config) - time.time()))
        try:
            _starved(config, plan, found)  # nothing to go on with for want of GPUs: the capture is not kept (_capture)
        except check_executor.CheckExecutorUnavailable:
            wrapper.unlink(missing_ok=True)  # its wrapper goes with it, so that a resume captures again
            raise
        return found
    # The job's first baseline here too: a batch that reaches no node of the kind the job's probe
    # ran on moves the job there before it runs (see _first_capture). A capture that follows one
    # (after a design, or forced) is no first baseline: the job has observed its checks on the kind
    # it settled on, and stays there.
    # And a node that cannot be used under either moves a job under auto to this machine, where the
    # whole capture begins again (check_executor.in_freeze): the job has no checkpoint to wait at.
    baseline = check_executor.in_freeze(
        config, capture if again else lambda: check_executor.first_baseline(config, capture, _settled_elsewhere(ctx, moves)),
        ex.checks_moved(ctx.job_dir))
    ex._save(ctx.job_dir / "baseline-result.json", baseline)
    _say_not_reproduced(ctx, baseline)
    _say_unverified_on_original(ctx, baseline)
    _say_pinned_docstrings(ctx, baseline)
    _say_read_docstrings(ctx, baseline)
    if designed:
        _say_designed(ctx, baseline, False)
    return {**_baseline_summary(baseline), **({"node_kind_moves": len(moves)} if moves else {})}


def _capturable(state):
    """Before the seal once the worktrees are there (in order), as often as asked; after it any time."""
    return _created(state) if state.checkpoint else _in_order("capture_baseline", again=True)(state)


@tool("capture_baseline", "freeze", "Capture the original baseline in the original's worktree (with leaf test "
      "validation when configured), or reuse the saved one while nothing it observed changed: the original's "
      "bytes, native binaries, check definitions and inputs, interpreters and installed distributions, the "
      "contract and the original's environment revision (reused: no check runs). A saved one that is the "
      "baseline of the plan before a settle is captured again, or, in parallel mode with widen, taken for the "
      "settled plan where a capture would read the same of it (rebound: no check runs for it; where the "
      "selection removes source the scope baseline of the settled plan is still made). force captures regardless. "
      "After a design that committed files it is the capture the job owes: the baseline then holds the designed "
      "tests, or designed files are dropped (designed_tests_dropped: how many tests and performance files went, "
      "and kept, how many designed tests stay). When the original changed under the capture, all of those designs "
      "go and the result is the baseline of the plan before them. When a check of the project that passed before "
      "the designed files fails with them, the designed files of the leaves whose files that check's output names "
      "go, and the baseline is captured once more with the others; all of them go where a failing check's output "
      "names none, where the design also committed performance files, or where a check still fails then. When a "
      "designed file's own check did not pass in that capture, or not the same way in every run, those files "
      "alone go and the baseline is captured once more with the others, once; a file that only ran out of its time "
      "stays, the baseline is captured once more with it (captured_for_time counts it), and it goes where it does "
      "not pass there either, with one capture more. Where another file went in the same capture, the capture that "
      "follows that drop asks the file that waits, and is not counted. designed_tests_dropped says why "
      "under reason (original_changed_in_baseline, breaks_retained_check or designed_tests_fail_baseline), and "
      "under also the further causes where files went for more than one. The "
      "result says whether the baseline is a usable oracle and why not, the knockouts it did not evaluate, the leaves "
      "without a valid test and the docstring example cases it pins, and whether the fingerprint of what its checks "
      "read is complete (fingerprint_complete; when not, unmeasured counts what could not be measured by reason, "
      "and the baseline is captured again at every capture and after each preparation of the candidate).",
      params={"force": {"type": "boolean"}}, requires=_capturable, effects="execute_checks write_evidence")
def capture_original(ctx, force=False):
    with _telling(ctx, "capture_baseline", stage="checks"):
        return _captured(ctx, force)


def _captured(ctx, force):
    """capture_baseline's work (capture_original says how far it is while it runs)."""
    if _shared(ctx):
        if ctx.checkpoint:
            raise Refused("In the shared layout the original baseline is captured once, before the contract is sealed: "
                          "the worktree it observed holds the candidate from then on")
        return _shared_capture(ctx, force)
    ex._event(ctx.job_dir, "baseline", "Capturing the original baseline in the original's worktree, unless a saved "
              "one still observes it." + (" Validating leaf tests with repeated runs and leaf knockouts."
                                          if "check_validation" in ctx.config else ""))
    plan = ctx.read("plan.json")
    dropped, designed = None, ctx.checkpoint is None and bool(ex._pending_designs(ctx.job_dir))
    # The captures that the capture after a design made once more for time alone (_capture_designed enters each):
    # the result says how many below, in this one place, whichever of that function's returns ended the call.
    for_time = []
    if designed:
        result, plan, dropped = _capture_designed(ctx, plan, force, for_time)
    else:
        result = _capture(ctx, plan, ctx.state.progress, force=force)
    if ctx.checkpoint is None:  # what design_leaf_tests reads and seal_contract freezes
        ex._save(ctx.job_dir / "baseline-result.json", result["baseline"])
    _seal(ctx)
    if not result["reused"]:  # said when the checks ran: a baseline that is reused was announced then
        _say_not_reproduced(ctx, result["baseline"])
        _say_unverified_on_original(ctx, result["baseline"])
        _say_tree_dependent(ctx, result["baseline"])
        _say_tree_not_asked(ctx, result["baseline"])
        _say_pinned_docstrings(ctx, result["baseline"])
        _say_read_docstrings(ctx, result["baseline"])
        _say_incomplete(ctx, result["baseline"])
    if designed and (not dropped or dropped.get("kept")):  # (the baseline holds designed tests: all, or those that stayed)
        _say_designed(ctx, result["baseline"], result["reused"])
    from . import contract
    said = usability(ctx.config, plan, result["baseline"], whole=contract.whole(_contract(ctx.state)[0]),
                     job_dir=ctx.job_dir)
    if ctx.checkpoint is None and not result["reused"]:
        _say_unusable(ctx, said, result["baseline"])
    # The scope baseline of this plan, where its selection removes source (scope_baseline): made once for each
    # plan the job captures a baseline of before its seal, after everything of the capture is on record.
    scoped_out, kept_now = _scope_after_settle(ctx, plan, result) if ctx.checkpoint is None else ({}, [])
    return {**_baseline_summary(result["baseline"]), "reused": result["reused"], "artifact": result["artifact"],
            "executed_checks": result["executed_checks"], **fingerprint_said(result["baseline"]), **scoped_out,
            # The job kept what it had left out, because a check that stays fails without it: it planned again.
            **({"kept_for_checks": kept_now, "recapture_owed": True} if kept_now else {}),
            **({"designed_tests_dropped": dropped} if dropped else {}),
            **{name: result[name] for name in ("node_kind_moves", "captured_again", "rebound") if name in result},
            **({"captured_for_time": len(for_time)} if for_time else {}), **said}


def problem_kinds(config, baseline):
    """What an event says of an original baseline that is no usable oracle, beside the number of its
    problems (baseline_problems): the kind of each problem with how many checks or selected leaves
    it concerns, and the kinds of issue the baseline's own record holds with how many checks each
    names, as one clause of codes and counts. No check and no leaf is named: the step's result
    names them, checks by alias.

    The problems, in baseline_problems' order: ``leaves_without_valid_test``, and the rule of
    execution._require_behavior_baseline that refused (``no_behavior_contract``,
    ``retained_checks_not_passed``, ``no_stable_output_comparison``). The issues are what the
    capture found on the original (verification.observe_baseline: ``preexisting_failure``,
    ``flaky_baseline_check``, ``unstable_baseline_output``, ``tree_dependent_output`` and the
    others), and they are what a problem comes from: "no stable output comparison" beside
    "tree_dependent_output for 2 checks" says which checks to look at, where a bare count named
    nothing (in one run both draft jobs said "1 problems" at their seals, also the one whose
    manifest had been corrected, and nobody read it)."""
    def counted(code, count, one="check", many="checks"):
        return code if not count else f"{code} for {count} {one if count == 1 else many}"

    problems = []
    coverage = baseline.get("leaf_coverage") or {}
    if coverage.get("status") == "blocked":
        problems.append(counted("leaves_without_valid_test", len(coverage.get("missing") or []),
                                "selected leaf", "selected leaves"))
    try:
        ex._require_behavior_baseline(config, baseline, stable_output=True)
    except ex.BaselineUnusable as error:
        problems.append(counted(getattr(error, "kind", None) or "behavior_baseline_unusable",
                                getattr(error, "concerns", None)))
    issues = {}
    for issue in baseline.get("issues") or []:
        code = issue.get("code") if isinstance(issue, dict) else None
        if isinstance(code, str):
            listed = issue.get("checks") if isinstance(issue.get("checks"), list) else [issue.get("check")]
            issues.setdefault(code, set()).update(name for name in listed if isinstance(name, str))
    return ("; ".join(problems) + ("; " if problems and issues else "")
            + ("issues of the baseline: " + ", ".join(counted(code, len(names)) for code, names in sorted(issues.items()))
               if issues else ""))


def _unusable_said(config, baseline, problems):
    """The words in brackets after "is no usable oracle", for the capture's event and the seal's: how
    many problems (``problems``: baseline_problems' list) and their kinds (problem_kinds)."""
    count, kinds = len(problems), problem_kinds(config, baseline)
    return (str(count) + (" problem" if count == 1 else " problems") + ", named in this step's result"
            + (": " + kinds if kinds else ""))


def _say_unusable(ctx, said, baseline):
    """An event when a baseline captured before the seal is no usable oracle (``said``: usability's
    answer for ``baseline``). A controller job goes on with such a baseline, as an observation, and
    seals on it when no later capture is usable; until now only the seal's event said so, after
    the whole freeze. In one recorded run the first capture knew it 11 minutes after the
    submission (and the draft job's after 3), the seal said it after 58, and the conversation that
    ran the job then cancelled it, corrected the manifest and submitted again: 63 minutes for
    nothing. Counts and kinds only (problem_kinds): the step's result names the problems, checks
    by alias."""
    if said.get("usable") is not False:
        return
    problems = said.get("problems") or []
    leaves = _expected_of_draft(ctx, baseline)
    if leaves is not None:
        # A code of its own: ``baseline_unusable`` is what a conversation that runs the job acts on (it
        # corrects the manifest and submits again), and this is the state every such draft job is in.
        from ..execution_readiness import DRAFT_EXPECTED
        ex._event(ctx.job_dir, "baseline", "This draft job designs no tests, so "
                  + ("1 selected leaf has" if leaves == 1 else "%d selected leaves have" % leaves if leaves
                     else "its selected leaves have") + " no check of the original here and its baseline is "
                  "no oracle by itself. That is expected of the draft job of a pair: its main job designs those "
                  "tests. Every check this job has passed on the original, and nothing of the manifest is to be "
                  "corrected for this.", event_codes=[DRAFT_EXPECTED])
        return
    ex._event(ctx.job_dir, "baseline", "The original baseline as it was captured is no usable oracle ("
              + (_unusable_said(ctx.config, baseline, problems) if problems
                 else "its checks changed frozen inputs")
              + "). The job goes on: unless a later capture is usable, the contract is sealed on this one and "
              "the job can at most deliver with gaps.", event_codes=["baseline_unusable"])


def _expected_of_draft(ctx, baseline):
    """How many selected leaves have no check in the draft job of a pair whose ``baseline`` is no
    usable oracle for that reason alone, which the pair expects (the leaves its audit names; 0
    where it names none); None for every other job and every other baseline.

    The limits are what keeps ``baseline_unusable`` an early notice of a manifest that is wrong
    (the draft job captures first): the job is a draft job; its own readiness audit is blocked for
    nothing but what its main job's test design writes, and the main job's audit holds none of
    that (execution_readiness.expected_of_draft, both as the jobs saved them at Submit); the
    capture found no issue on the original and left no selected leaf without a valid test of its
    own account; and every check the audit counts on passed. A draft job whose checks failed,
    varied or could not run on this machine says ``baseline_unusable`` as before."""
    from .. import pair
    from ..execution_readiness import expected_of_draft
    if pair.role(ctx.config) != "draft" or baseline.get("issues") or _unsafe(baseline) \
            or (baseline.get("leaf_coverage") or {}).get("status") == "blocked":
        return None
    try:
        own = ex._read(ctx.job_dir / "execution-readiness.json")
        main = ex._read(pair.partner(ctx.config)["job_dir"] / "execution-readiness.json")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    observed = {check.get("name"): check.get("status") for check in baseline.get("checks") or [] if isinstance(check, dict)}
    if not expected_of_draft(own, main) or any(
            observed.get(name) != "passed" for name in (own.get("coverage") or {}).get("usable_checks") or []):
        return None
    return sum(len(issue.get("capabilities") or []) for issue in own["issues"]
               if issue.get("code") == "selected_leaf_checks_missing")


def _tree_dependent(baseline):
    """The checks of ``baseline`` (a capture's result) whose output on the original differs with the
    tree it runs in, as its issue names them (verification.observe_baseline)."""
    from ..repair_policy import TREE_DEPENDENT
    return sorted({name for issue in baseline.get("issues") or []
                   if isinstance(issue, dict) and issue.get("code") == TREE_DEPENDENT
                   for name in issue.get("checks") or []})


def _say_tree_dependent(ctx, baseline):
    """An event when output checks print something that depends on the tree they run in (the
    baseline's issue tree_dependent_output: each printed something else in a copy of the original's
    tree at another path). The original runs in one tree and every candidate in another, so what
    such a check prints of its place is no oracle, and no author is asked to repair it. Whoever
    wrote the check can still change it now (a warning that names the worktree, a path the
    program prints: compare what does not hold the path, or print it relative to the tree) and
    submit again; before this was said, each candidate regressed on such a check, and one pair
    of jobs ran 165 minutes before it was cancelled for it.

    The sentence says the rule as a comparison applies it (verification.compare_result), in its
    two cases. A check whose output in a copy as long as a candidate's tree read as its output
    in the tree once the tree's path stood where the copy's had (its mark's ``paths_alone``)
    is still compared, read that way: a difference that remains is the candidate's. One whose
    outputs differed by more (the tree's base name, a line laid out by the length of the
    path), and one for which no copy of that length could be made, is judged by its exit
    status and its cases alone: what they print in those streams is held against no
    candidate, where a comparison would otherwise fail every one. The event counts the two
    apart. Of the first nothing can be compared wherever the job lies. Of the second nothing
    was learned, because of where the job's directories lie (the directory its copies are
    made in has a path as long as the candidate's tree's already): a changed value on such a
    stream then passes without a repair in the whole job, and its owner would not see why, so
    the event says what lets the job compare them. Counts and lengths only: the baseline's
    record names the checks, each with the streams that differ and how the look was made (its
    result's ``tree_dependent``)."""
    found = _tree_dependent(baseline)
    if found:
        count = len(found)
        marks = {check.get("name"): check.get("tree_dependent") for check in baseline.get("checks") or []
                 if isinstance(check, dict)}
        beyond = [marks[name] if isinstance(marks.get(name), dict) else {} for name in found
                  if not (isinstance(marks.get(name), dict) and marks[name].get("paths_alone") is True)]
        looks = [mark.get("look") if isinstance(mark.get("look"), dict) else {} for mark in beyond]
        unseen = [look for look in looks if look.get("as_long_as_the_candidates") is not True]  # no look could show it
        more, length = len(beyond) - len(unseen), next((look.get("candidate_path_length") for look in unseen), None)
        ex._event(ctx.job_dir, "baseline", f"{count} output check" + (" prints" if count == 1 else "s print")
                  + " something else in a copy of the original's tree at another path: the output names the tree "
                  "it ran in, or differs with the place. A candidate runs in another tree. Its output is read "
                  "with the path of the original's tree where it printed the path of its own: what still differs "
                  "in the streams that differed in the copy is a regression, as a difference in another stream, "
                  "another exit status and a lost case are; what does not stays unverified, and a delivery reports "
                  "the gap."
                  + (f" {more} of them cannot be read so: in a copy whose path is as long as a candidate's the "
                     "original's own output differed by more than that path (the tree's base name, a line laid out "
                     "by the length of the path)." if more else "")
                  + (f" {len(unseen)} could not be looked at so: no copy could be made whose path is as long as the "
                     "candidate's tree's" + (f" ({length} characters)" if isinstance(length, int) else "")
                     + ", because the directory in which the job makes its copies has a path as long already. A "
                     "shorter temporary directory, or a job directory with a longer path, lets the job compare "
                     + ("it" if len(unseen) == 1 else "them") + "." if unseen else "")
                  + (" Nothing a candidate prints in those streams can be held against it, so "
                     + ("this check is" if len(beyond) == 1 else "these checks are")
                     + " judged by exit status and cases alone and no repair is asked for what "
                     + ("it prints" if len(beyond) == 1 else "they print") + " there." if beyond else "")
                  + " The baseline's record names " + ("it" if count == 1 else "each") + " under issues "
                  "(tree_dependent_output), with the streams that differ.", event_codes=["tree_dependent_output"])


def _say_tree_not_asked(ctx, baseline):
    """An event when a capture could not ask output checks whether their output depends on the tree:
    no run in a private copy of the tree gave an answer (the copy could not be made: a file the
    account cannot read, no room where the copies lie; or the check ended otherwise there than
    in the tree), which their results say (``tree_not_asked``,
    verification._ask_of_the_tree). Nothing is known of them then, and a check among them that
    names its tree regresses on every candidate, as every such check did before the question was
    asked: whoever runs the job reads that the baseline could not establish it, where silence
    read as "none depends on the tree". Counts only."""
    count = sum(isinstance(check, dict) and check.get("tree_not_asked") is True for check in baseline.get("checks") or [])
    if count:
        ex._event(ctx.job_dir, "baseline", f"{count} output check" + (" was" if count == 1 else "s were")
                  + " not asked whether what " + ("it prints" if count == 1 else "they print") + " depends on the "
                  "tree: no run in a private copy of the original's tree gave an answer (a copy could not be "
                  "made: a file the account cannot read, or no room for it; or the check ended otherwise there "
                  "than in the tree). A check that "
                  "names the tree it runs in regresses on every candidate, whose tree is another one, and this "
                  "baseline does not say whether one of these does. The baseline's record marks each result "
                  "(tree_not_asked).", event_codes=["tree_dependence_not_asked"])


SCOPE_TOLD = 5  # capability ids an event of the scope baseline names; it counts the rest


def _scope_baseline(ctx, plan, captured):
    """The job's scope baseline for ``plan`` (scope_baseline), made when a capture of the freeze
    returned (``captured``: _capture's result, whose baseline is the oracle), as what the capture's
    result says of it: {"scope_baseline": scope_baseline.counts} with ``run`` (how this call's
    run ended: its status, its reason and its counts); {} for a job that makes none: its selection
    removes no source file a candidate lacks (scope_baseline.applies), so nothing is built, run or
    written, and no event is said.

    The result holds counts and the ids of removed capabilities, for every caller: no file, line,
    name or module of production code, and no check. A result is journaled, the controller's
    context is made of the journal, and that agent's own words can reach the job's public result;
    a call by hand is journaled like any other, so its answer is not the owner's alone either.
    Which check, which file, line and name are in the job's record (scope_baseline.RECORD), which
    its owner reads.

    The original at the plan's commit is made a third worktree of the job (scope_baseline.TREE)
    without the files only removed capabilities own and without the imports that only bring them
    in. A removed name that kept code uses is a boundary violation and is said at once (one event),
    before any check runs. The tree is prepared with the owner's recipes as a candidate is, and the
    retained checks run in it as on a candidate, compared with the baseline just captured, where
    the job's checks run (the batch asks a node for the time the baseline measured:
    check_executor.remember). A check that regressed there runs a second time in the tree and
    once on the unchanged original before it is called the scope's (two small batches, only where
    something regressed): what fails in the tree once and not twice, or on the original too, is
    the machine's or the moment's (scope_baseline.repeated, scope_baseline.confirmed).

    What is left fails because of the scope. The job keeps it in its record (scope_baseline.RECORD:
    per check the cases lost, the file or module the output names as missing and the removed
    capability it belongs to), which the seal freezes: every comparison of a candidate reads it,
    and a check that fails only as it fails there is no author's to repair and no failure of the
    candidate (repair_policy.SCOPE_FAILURE). One event says the findings in counts and capability
    ids. A run that finds nothing says no event, like the freeze's other events, which each name a
    finding: its record and the capture's result say that it ran and what the tree left out.

    One tree says nothing check by check: one that holds a kept file that still imports removed code
    where it is imported (a boundary violation that fails at import, an import in a file no
    candidate may change), or a kept file the stripper could not read. Such a file cannot be
    imported there, so every check that imports it loses everything, whatever it needs of the
    removed capability. The run then attributes no check (``attributed`` false on each): the checks
    that fail are recorded and reported, comparisons are given none of them, and nothing is taken
    from a candidate's author.

    It is made once for each plan: the first capture's (the original's own and adapted checks),
    and the capture's that follows a design (with the designed tests). A capture of a plan whose
    run ended with a result reuses it; a run that could not be made, or that left open everything
    it met (no check failed for the scope, and a check that failed in the tree was not confirmed
    or no check gave a verdict: ``undecided``), is made again by the next capture of the plan,
    once. A check the record holds from an earlier run stays in it unless this run says otherwise
    of it: it passes in the tree, in its first run or its second, or fails on the unchanged
    original too. A run that gave no verdict of it says nothing, and what the earlier run showed
    stands. The tree stays until the seal, for the trials of a design (execution._scope_trial),
    and is built again for each run.

    A job goes on with what it found. More than scope_baseline.LIMIT new findings in one run stop
    it before any author of the job is paid (execution.ScopeFailures: the job pauses, waits_for
    scope_failures; a resume goes on with what was found, as a job does that was not stopped). A
    finding is a check this run newly shows failing in the tree, twice, and passing on the
    unchanged original, whether or not the tree attributes it: each is a scope problem an author
    would be paid for. The kept files that block a tree are not counted: one of them may fail any
    number of checks. A call by hand stops nothing and returns the findings.

    Nothing of this fails the freeze. A tree that cannot be built or prepared, a compute node
    that cannot be used for its batch, an original that is not as it was afterwards (a recipe that
    changed an environment the original shares: what was compared is then evidence of nothing, and
    the seal finds the baseline stale and captures it again), or anything else that raises, is
    recorded (``status`` unavailable or not_prepared, with why) and said, and the job goes on
    without a scope baseline for that plan. Only the worker's own stops pass."""
    from .. import scope_baseline as scope
    from . import BY_HAND
    config, job_dir, baseline = ctx.config, ctx.job_dir, captured["baseline"]
    if not scope.applies(plan, lambda: _seal_files(ctx, plan, baseline)) or _unsafe(baseline):
        return {}
    digest, removed = baseline.get("plan_sha256"), (plan.get("selection") or {}).get("removed")

    def answered(run, **more):
        """What the capture's result says: the record in counts and capability ids, and this run."""
        return {"scope_baseline": {**scope.counts(record, removed), "run": {**_scope_run(run), **more}}}

    record = scope.load(job_dir)
    if record is None or not isinstance(record.get("runs"), list):
        record = {"schema_version": 1, "checks": {}, "runs": []}
    made = [run for run in record["runs"] if run.get("plan_sha256") == digest]
    done = next((run for run in reversed(made) if run.get("status") in ("passed", "failed")), None)
    if done is None and len(made) >= SCOPE_TRIES:
        done = made[-1]  # it could not be made, twice: the job goes on without one for this plan
    if done is not None:
        return answered(done, reused=True)
    # The first plan the job made a scope baseline for is the one before any design.
    first = record["runs"][0]["plan_sha256"] if record["runs"] else digest
    run = {"plan_sha256": digest, "batch": "original" if digest == first else "designed",
           "baseline": captured.get("artifact"), "commit": plan["git_head"]}
    started, root, tree = time.monotonic(), Path(config["root"]), job_dir / scope.TREE

    def keep(status, **more):
        """Save the record with this run, as ``status``; returns what the result says."""
        run.update(status=status, seconds=round(time.monotonic() - started, 1), **more)
        record["runs"].append(run)
        record["status"] = "failed" if record["checks"] else status  # of the newest run, while no check fails
        ex._save(job_dir / scope.RECORD, record)
        return answered(run)

    known = set(record["checks"])  # the checks on record before this run
    try:
        found = _scope_run_in(ctx, plan, baseline, record, run, root, tree)
    except ex.WORKER_STOPS:
        raise
    except Exception as error:  # nothing of this step fails a freeze: whatever it raised is recorded and said
        found = _ScopeUnavailable("step_raised", error)
    if isinstance(found, _ScopeUnavailable):
        said = {"not_prepared": "The scope baseline tree could not be prepared as a candidate is ("
                                + str(found.detail) + "): no check ran in it. A recipe that builds what the selection "
                                "removes cannot pass on any candidate either."}.get(found.status) or (
            "The scope baseline could not be made (" + found.reason + "): the job goes on without one for this plan, "
            "and a check that needs something the selection removes is found only when a candidate is compared."
            # What the capture the seal then makes observes: the original as the step left it.
            + (" What the original's checks read changed while it ran (a preparation recipe that installs the tree "
               "into an environment the original shares does that, and what it installed stays): the baseline is "
               "captured again at the seal, of the original as it is then." if found.reason == "original_changed" else ""))
        ex._event(job_dir, "baseline", said, event_codes=["scope_baseline_" + found.status])
        if found.status == "unavailable":
            scope.remove(root, tree)
        return keep(found.status, **found.fields())
    stop = found["new_findings"] > scope.LIMIT and not BY_HAND.get()
    # A run is a result where a check failed for the scope, or where it left nothing open. One in which checks
    # failed in the tree and none of them was confirmed (each failed on the unchanged original too, or once and
    # not twice), or in which no check gave a verdict, is none: it does not read as a clean run, and it is made
    # again, like one that could not be made.
    unsettled = (found["not_the_scopes"] or found["not_repeated"] or found["no_second_verdict"]
                 or (found["undecided"] and not found["passed"]))
    status = "failed" if found["failed"] else "undecided" if unsettled else "passed"
    result = keep(status, **found, **({"stopped": True} if stop else {}))
    if stop:
        # What the pause says, each number as the text names it: the findings and the checks are this run's new
        # ones, with the capabilities those checks miss; the files are the tree's, new or not.
        capabilities = _scope_whose(plan, [item for name, item in record["checks"].items() if name not in known])
        raise ex.ScopeFailures(found["new_findings"], found["new_checks"], _some(capabilities) if capabilities else None,
                               files=0 if found["attributed"] else found["blocking"],
                               unread=0 if found["attributed"] else (record.get("tree") or {}).get("unread", 0))
    return result


def _seal_files(ctx, plan, baseline):
    """The seal's files of ``plan``, where they alone decide whether a scope baseline's tree is made
    (scope_baseline.applies asks for them then): a file beside kept code that is a check's input is in
    every candidate, and a tree that leaves nothing out is the original, prepared and run a second
    time. () where they cannot be said: the step that builds the tree then says why."""
    from ..capabilities import carried_paths
    try:
        return rewrite.protected_files(original_root(ctx.job_dir, ctx.state.progress), baseline, plan["inventory"], [],
                                       carried=carried_paths(plan))
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise
        return ()


def _scope_after_settle(ctx, plan, captured):
    """_scope_baseline for this capture, and what the job does with its findings where the job itself
    left capabilities out (settle_untested): (what the capture's result says of the scope baseline,
    the capabilities the job now keeps instead, mostly none).

    The settle reads what a check that stays needs (untested.check_needs); the scope baseline of
    the plan it made measures it: the retained checks run on the original without what the plan
    removes. A check that fails there now, and did not before the settle (the record's
    ``scope_checks``), fails for what the job left out. Sealed so, the capability that check
    verifies would be judged by nothing, and no author could repair it. So the job keeps what the
    check misses, as the original's (needed_by_kept; untested.keep_for_checks): the capabilities
    the check's output names among those the job left out, and all of them where the output names
    none or the tree attributes nothing (what cannot be decided is kept). A check that misses only
    what the job's user removed is the user's selection's, as before.

    Then the job plans again with its record, the findings of the plan it no longer has leave the
    record of the scope baseline (the whole record, where the plan now removes no source), one
    event says what was kept, and the capture's result says ``recapture_owed``: the next step
    captures the baseline of the new plan (forced: settled_since). The pause for more findings
    than scope_baseline.LIMIT is not taken for findings the job's own decision made and now
    unmade; it stands where nothing was kept."""
    from .. import scope_baseline as scope, untested
    job_dir, record = ctx.job_dir, untested.read(ctx.job_dir)
    dropped = {entry["capability"] for entry in (record or {}).get("dropped") or ()}
    if not dropped:
        return _scope_baseline(ctx, plan, captured), []
    stopped = None
    try:
        said = _scope_baseline(ctx, plan, captured)
    except ex.ScopeFailures as error:
        stopped, said = error, {}
    found = scope.load(job_dir) or {}
    before = set(record.get("scope_checks") or ())
    fresh = {name: item for name, item in (found.get("checks") or {}).items()
             if name not in before and isinstance(item, dict)}
    needed = set()
    for item in fresh.values():
        missing = item.get("missing") if isinstance(item.get("missing"), dict) else {}
        named = set(scope._names(missing.get("capabilities")))
        if item.get("attributed") is True and named & dropped:
            needed |= named & dropped
        elif item.get("attributed") is not True or not named:
            needed |= dropped  # nothing says what it misses: not decided, so everything is kept
    if not needed:
        if stopped is not None:
            raise stopped
        return said, []
    config = ctx.config
    original = ctx.worktree if _shared(ctx) else original_root(job_dir, ex._progress(config))
    settled_record = record
    record = untested.keep_for_checks(record, needed, plan)
    ex._save(job_dir / untested.RECORD, record)
    try:
        settled = ex._replan(config, original, plan["manifest"], like=plan)
        readiness = _readiness(config, original, settled)
    except BaseException as error:
        # The record is part of every plan the job makes: one that this plan refuses must not stay, or the
        # job could neither go on nor be resumed. The record as the settle left it stands again.
        ex._save(job_dir / untested.RECORD, settled_record)
        if isinstance(error, ex.WORKER_STOPS) or not isinstance(error, Exception):
            raise
        ex._event(job_dir, "baseline", "A retained check fails on the original without what the job had left out, "
                  "and the plan that keeps it could not be made (" + type(error).__name__ + "): the job goes on with "
                  "what it left out, and a delivery reports that check as a gap of the scope.",
                  event_codes=["untested_capabilities_not_kept_for_checks"])
        if stopped is not None:
            raise stopped from None
        return said, []
    ex._save(job_dir / "execution-readiness.json", readiness)
    ex._save(job_dir / "plan.json", settled)
    # With the seal's files, as the capture that follows asks: a record is kept only for a plan it makes a tree for.
    if scope.applies(settled, lambda: _seal_files(ctx, settled, captured["baseline"])):
        found["checks"] = {name: item for name, item in found["checks"].items() if name not in fresh}
        found["status"] = "failed" if found["checks"] else "undecided"  # the capture of the new plan says how it stands
        ex._save(job_dir / scope.RECORD, found)
    else:
        (job_dir / scope.RECORD).unlink(missing_ok=True)  # the plan removes no source now: such a job has no record
    kept = sorted(needed)
    acted = len(fresh)
    ex._event(job_dir, "baseline", str(acted) + (" retained check fails" if acted == 1 else " retained checks fail")
              + " on the original without what the job had left out for want of verification: " + _some(kept) + (
                  " is" if len(kept) == 1 else " are") + " kept as the original's code instead, since a check that "
              "stays needs " + ("it" if len(kept) == 1 else "them") + ". " + (
                  "The job planned again; the capture that follows takes the baseline the job has for the new plan "
                  "where it would read the same of that plan, with no check run, and captures once more otherwise."
                  if ex._freeze_wide(config) and not record["dropped"] else
                  "The job planned again and captures its baseline once more."),
              event_codes=["untested_capabilities_kept_for_checks"])
    return {**said, **({"scope_baseline": {**said["scope_baseline"], "superseded": True}}
                       if isinstance(said.get("scope_baseline"), dict) else {})}, kept


def _scope_whose(plan, entries):
    """The removed capabilities that have what the checks ``entries`` (entries of the job's record of its
    scope baseline) miss, as an event names them: sorted ids. An event is public, and an entry may be
    one the record on disk held: what stands there in an id's place is said only if it is the id of a
    capability the plan removes."""
    from ..scope_baseline import _names
    removed, found = set(_names((plan.get("selection") or {}).get("removed"))), set()
    for item in entries:
        lacking = item.get("missing") if isinstance(item, dict) else None
        found.update(_names(lacking.get("capabilities")) if isinstance(lacking, dict) else ())
    return sorted(found & removed)


SCOPE_TRIES = 2  # runs of the scope baseline a job makes for one plan when none of them ends with a result


class _ScopeUnavailable:
    """Why a run of the scope baseline ended without a result: ``status`` (unavailable, not_prepared),
    a reason code and, for the job's private record, what was raised, reduced as the scope check
    reduces an error (scope_check._why): of an OSError the type and what the system said, without
    the path it failed on; of a command that failed or did not end the program and how, without
    its arguments; of any other error the type and its text."""

    def __init__(self, reason, error=None, *, status="unavailable", detail=None, **more):
        self.status, self.reason, self.error, self.detail, self.more = status, reason, error, detail, more

    def fields(self):
        from ..scope_check import _why
        return {"reason": self.reason, **self.more,
                **({"error": _why(self.error)[:500]} if self.error is not None else {})}


def _scope_run_in(ctx, plan, baseline, record, run, root, tree):
    """One run of the scope baseline (_scope_baseline): builds the tree, prepares it, compares the
    retained checks in it and puts what fails for the scope into ``record``. Returns the run's
    counts ({"checks", "failed", "passed", "new_findings", "new_checks", "attributed", "blocking",
    "not_repeated", "no_second_verdict", "not_the_scopes", "undecided"}), or a _ScopeUnavailable.
    Whatever else it raises is the caller's to record."""
    import subprocess
    from .. import check_executor, scope_baseline as scope
    config, job_dir = ctx.config, ctx.job_dir
    told = STEP.get()
    if told is not None:
        # The capture said its checks, then its knockouts: what runs from here (the recipes in the tree, up to
        # three batches) is neither, and may take as long.
        told(stage="scope_baseline")
    original = original_root(job_dir, ctx.state.progress)
    try:
        from ..capabilities import carried_paths
        protected = rewrite.protected_files(original, baseline, plan["inventory"], [], carried=carried_paths(plan))
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise
        return _ScopeUnavailable("verifier_files_unknown", error)
    scope.remove(root, tree)  # of an earlier plan, or of a run that was stopped
    try:
        found, report, project = scope.build(root, plan["git_head"], tree, plan, protected)
    except (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, SyntaxError, RecursionError,
            subprocess.SubprocessError) as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise
        return _ScopeUnavailable("tree_not_built", error)
    tree = ex._project_path(config, tree)
    totals, violations = report["totals"], report["violations"]
    record["tree"] = {**totals, "head": report["head"], "namespaces": report["namespaces"][:scope.MAX_NAMED]}
    record["edits"] = {path: [{key: edit[key] for key in ("line", "end_line", "kind", "names", "after")}
                              for edit in item["edits"]] for path, item in report["files"].items() if item["edits"]}
    record["violations"] = violations
    # The kept files that could not be read, each with why: while there is one the tree attributes nothing, and
    # whoever runs the job has to know which they are.
    why = report.get("unread_why") or {}
    record["unread"] = {path: why.get(path) or "it could not be read" for path in sorted(report["unread"])[:scope.MAX_UNREAD]}
    # What the tree leaves out, with whose it is: what a failing check's output is searched for.
    record["removed"] = {"source": {name: found["source"][name] for name in found["remove"] if name in found["source"]},
                         "resources": {name: found["resources"][name] for name in found["remove"] if name in found["resources"]},
                         # Only where there are any: the files beside capabilities kept whole that no candidate holds.
                         **({"kept": {name: found["kept"][name] for name in found["remove"] if name in found["kept"]}}
                            if any(name in found["kept"] for name in found["remove"]) else {})}
    if violations:
        # Known from the files alone, and said before any check runs. A tree in which kept code uses nothing
        # of a removed capability says nothing here: like the events beside it, this one names a finding.
        removed = sorted({name for item in violations for name in item["capabilities"]})
        ex._event(job_dir, "baseline", f"The scope baseline: {len(violations)} places in kept code use a name of a "
                  "capability the selection removes" + (" (" + _some(removed) + ")" if removed else "")
                  + f"; {totals['violations_at_import']} of them fail when their module is imported, which fails "
                  "every check that imports that module, the others when the function that holds them is called "
                  "or their file is run as a program. "
                  "The job's record names each: file, line, name. No author is lent what they need.",
                  event_codes=["scope_boundary_violations"])
    # What the original's checks read, before anything runs that could change it: a recipe (one that installs
    # into an environment the original shares) or the control run in the original's own worktree. Checks that
    # run in the tree alone run beside the original, as a candidate's do.
    fingerprint = _fingerprint(ctx, original, plan) if config["prepare_checks"] else None
    if config["prepare_checks"]:
        from ..check_executor import EXCLUDED
        before = ex._candidate_tree(tree)
        recipes = ex.checks_api._checks(ex._replace(copy.deepcopy(config["prepare_checks"]),
                                                    {**ctx.paths(), "worktree": str(tree)}))
        rows = [ex.checks_api._run_check(tree, {"network": True, **check}) for check in recipes]
        missed = sum(row["status"] != "passed" and row.get("reason") != EXCLUDED for row in rows)
        if missed or ex._candidate_tree(tree) != before:
            return _ScopeUnavailable("recipes_not_passed" if missed else "recipe_changed_the_tree", status="not_prepared",
                                     detail=(f"{missed} of {len(rows)} preparation recipes did not pass there" if missed
                                             else "a recipe changed its files"),
                                     recipes=len(rows), recipes_not_passed=missed)
    try:
        check_executor.remember(config, baseline.get("checks"))  # the time the batch asks a node for
        # The job's own recipes ran in the tree, just above, and passed (and in the original's, at its freeze):
        # each is read as a job reads a tree its preparation built (builds).
        built = builds(config)
        compared = ex.scoped.verify_capability_scope(tree, baseline["baseline_path"], allow_execution=True, _built=built)
        failed, undecided = scope.failing(compared)
        chance, unseen, other, shared = [], [], [], set()
        named = lambda found: [check["name"] for check in ex.scoped._all_checks(plan) if check["name"] in found]
        if failed:
            # A second time in the tree: what fails there once and not twice the same way fails for the machine or
            # the moment, and nothing else would ever run the check there again. A check whose second run gave no
            # verdict is neither kept nor called a chance failure (``unseen``).
            first = failed
            again = ex.scoped.verify_capability_scope(tree, baseline["baseline_path"], allow_execution=True,
                                                      _check_names=named(first), _built=built)
            failed, chance = scope.repeated(first, *scope.failing(again))
            unseen = sorted(set(first) - set(failed) - set(chance))
        if failed:
            # And once on the unchanged original.
            fingerprint = fingerprint or _fingerprint(ctx, original, plan)
            control = ex.scoped.verify_capability_scope(original, baseline["baseline_path"], allow_execution=True,
                                                        _check_names=named(failed), _built=built)
            there, open_there = scope.failing(control)
            failed, other = scope.confirmed(failed, there, open_there)
            shared = set(other) & set(there)  # those that fail on the original too: the evidence against the scope
    except check_executor.CheckExecutorUnavailable as error:
        # The compute node the batch was to run on cannot be used. The capture itself returned, and nothing moves
        # the job's checks for this step: it is left out, and said.
        return _ScopeUnavailable("check_node_unavailable", error)
    if fingerprint is not None:
        try:
            guard.unchanged(fingerprint, _fingerprint(ctx, original, plan), "the scope baseline")
        except guard.OriginalChanged as error:
            # What was compared is evidence of neither state of the original. Not raised: the baseline this
            # capture returned is on record, and the seal finds it stale and captures it again by itself.
            return _ScopeUnavailable("original_changed", error)
    # Whether what fails in the tree is said to fail for the scope (scope_baseline.strip's ``sound``): not while
    # a kept file cannot be imported there, since the checks that import it lose everything whatever they need.
    blocking, sound = report["blocking"], report["sound"]
    entries = {name: {"cases": item["cases"], "exit_code": item["exit_code"], "attributed": sound,
                      # What a run printed that lost no case and ended with exit status 0 (both runs in the tree
                      # printed the same, or the check is not here: scope.repeated): a candidate is excused only
                      # for the same output (scope.explains).
                      **({"output_sha256": item["digests"]}
                         if not item["cases"] and item["exit_code"] == 0 and item["digests"] else {}),
                      "missing": scope.missing(item["output"], project, found, plan),
                      "batch": record["checks"].get(name, {}).get("batch", run["batch"])}
               for name, item in failed.items()}
    # A check an earlier run found stays unless this run says otherwise of it: it passes in the tree (in the
    # first run or, the same way or at all, not in the second), or it fails on the unchanged original too, which
    # is the evidence that the failure is the machine's. A run of it that gave no verdict, in the tree or on the
    # original, says nothing: what the earlier run showed stands.
    passed = scope.passing(compared)
    settled = passed | set(chance) | shared
    merged = {**{name: item for name, item in record["checks"].items() if name not in settled}, **entries}
    attributed = {name: item for name, item in merged.items() if item.get("attributed") is True}
    fresh = [name for name in entries if name not in record["checks"]]
    # What counts toward the limit: each check this run newly shows failing in the tree, twice, and passing on
    # the unchanged original, whether or not the tree attributes it. Each is a scope problem an author would be
    # paid for. The kept files that block a tree are not counted in its place: one file that cannot be imported
    # there may fail most of a job's checks, and the files counted, such a job never stopped.
    findings = len(fresh)
    if merged or chance or unseen or other or undecided or not sound:  # a run that found nothing says no event: its record and result do
        cases = sum(len(item["cases"] or ()) for item in attributed.values())
        capabilities = _scope_whose(plan, attributed.values())  # an earlier run's entries are the record's, from disk
        blocked = " and ".join(part for part in (
            f"{len(blocking)} kept files still import removed code where they are imported" if blocking else "",
            f"{len(report['unread'])} kept files could not be read for what they import" if report["unread"] else "") if part)
        said = (f"The scope baseline: {len(attributed)} of the retained checks fail on the original once what the "
                f"selection removes is taken out ({cases} cases lost"
                + (", for what belongs to " + _some(capabilities) if capabilities else "") + "). No author can repair "
                "them without writing a removed capability back: one that a candidate fails only as the original "
                "fails it here is never sent to an author, and a delivery reports it as a gap of the scope; one that "
                "a candidate fails in another way stays its author's. The job's record names each check and, where "
                "its output names something as missing, what that is."
                if attributed else "The scope baseline: no retained check is said to fail for the scope.")
        ex._event(job_dir, "baseline", said
                  + (" " + blocked + f", so the tree cannot say what a check needs: the {len(merged) - len(attributed)} "
                     "checks that fail in it are attributed to nothing and stay their authors' to make pass. Those of "
                     f"them that this run found count toward the limit ({findings}); the record names the files that "
                     "still import removed code and those that could not be read, each with why it was not."
                     if not sound else "")
                  + (f" {len(chance)} more failed there once and did not fail the same way in a second run there, "
                     "so not for the scope." if chance else "")
                  + (f" {len(unseen)} more failed there once and gave no verdict in a second run there." if unseen else "")
                  + (f" {len(other)} more failed there and were not confirmed by a run on the unchanged original, "
                     "so not for the scope." if other else "")
                  + (f" {len(undecided)} gave no verdict there." if undecided else ""),
                  event_codes=["scope_baseline_failed" if merged else "scope_baseline_undecided"])
    # Put on record last: what an event that could not be said leaves behind is the record as it was.
    record["checks"], record["blocking"] = merged, {**(record.get("blocking") or {}), **blocking}
    ran = sum(1 for row in compared.get("checks") or [] if row.get("scope") == "retained")
    return {"checks": ran, "failed": len(failed), "passed": len(passed), "new_findings": findings,
            "new_checks": len(fresh), "attributed": sound, "blocking": len(blocking),
            "not_repeated": len(chance), "no_second_verdict": len(unseen), "not_the_scopes": len(other),
            "undecided": len(undecided)}


def _some(names):
    """Capability ids as an event names them: the first SCOPE_TOLD, and how many more."""
    return ", ".join(names[:SCOPE_TOLD]) + (f" and {len(names) - SCOPE_TOLD} more" if len(names) > SCOPE_TOLD else "")


def _scope_run(run):
    """One run of the scope baseline as a result says it: its batch, how it ended and its counts."""
    return {key: run[key] for key in ("batch", "status", "reason", "checks", "failed", "passed", "new_findings",
                                      "attributed", "blocking", "not_repeated", "no_second_verdict", "not_the_scopes",
                                      "undecided", "recipes_not_passed", "stopped", "seconds")
            if key in run}


def _say_designed(ctx, baseline, reused):
    """The event that ends the capture a design owed, when its baseline holds the designed tests: what
    came of them is how many selected leaves still lack a valid test, which the capture's result says
    to its caller and no page shows. (The design said so itself while it captured inside its own
    step; the code is the one its commit's event has.)"""
    ex._event(ctx.job_dir, "baseline",
              ("A saved baseline of the original with the designed tests still holds, so no check ran" if reused
               else "The original baseline with the designed tests is captured")
              + f" ({baseline.get('verification_status')}): {len(baseline.get('leaf_coverage', {}).get('missing', []))} "
              "selected leaves are still without a valid test.", event_codes=["designed_tests_baseline"])


def fingerprint_said(baseline):
    """What a capture's result says of the fingerprint the baseline ``baseline`` (a capture's record)
    holds for: ``fingerprint_complete``, and for an incomplete one what it could not measure, counted
    by reason code (``unmeasured``: baseline_guard._unmeasured's reasons; the record names each
    thing), and ``recapture_after_preparation``: no capture reuses such a baseline, and once the
    candidate's environment is prepared no comparison uses it (baseline_guard.find), so the original
    baseline is captured again then, whole. {} for a record without a fingerprint (the shared
    layout's). Counts and codes only: a result names no file."""
    held = baseline.get("reuse_guard")
    if not isinstance(held, dict):
        return {}
    if held.get("complete"):
        return {"fingerprint_complete": True}
    counts = {}
    for item in baseline.get("unmeasured") or []:
        counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    return {"fingerprint_complete": False, "unmeasured": dict(sorted(counts.items())),
            "recapture_after_preparation": True}


def _say_incomplete(ctx, baseline):
    """An event when a captured baseline's fingerprint is incomplete, with why (fingerprint_said):
    the owner reads when the capture ends that this baseline will be captured again, not after the
    captures that followed (in one job three of four captures, each of 36 to 40 minutes, repeated
    the first for a directory link its build had left in the tree). Counts and reason codes only:
    the baseline's record names each thing under ``unmeasured``."""
    said = fingerprint_said(baseline)
    if said.get("fingerprint_complete") is not False:
        return
    counts = said["unmeasured"]
    ex._event(ctx.job_dir, "baseline", "The fingerprint of what this baseline's checks read is incomplete: "
              + (", ".join(f"{count} {reason}" for reason, count in counts.items()) if counts
                 else "something could not be measured")
              + " (the baseline's record names each under unmeasured). Nothing shows that what was not measured "
              "stays as it is, so no later capture reuses this baseline, and once the candidate's environment is "
              "prepared no comparison uses it: the original baseline is then captured again, every check and "
              "knockout of it.", event_codes=["baseline_fingerprint_incomplete"])


# Why a capture that followed a design took designed files out again, as its result says it
# (designed_tests_dropped's ``reason`` and ``also``): the original changed under the capture (the code of those
# files' rejections), a check of the project that passed before the designed files failed with them (the same),
# or a designed file's own check did not pass in the capture (the code of the job's event: its rejections have
# the trial's two codes). The job's pages say the cause in their own words by these (run_dashboard, run_flow).
DROPPED_FOR = ("original_changed_in_baseline", ex.BREAKS_CHECK, ex.FAILS_EVENT)


def _capture_designed(ctx, plan, force, for_time):
    """The capture that follows a design (execution._pending_designs: files were committed on the
    original since the job's last baseline), as ``(_capture's result, the job's plan, what was
    dropped or None)``. ``for_time``: a list of the caller's, which takes an entry for each capture
    this call makes once more for time alone (the fourth case), whichever way the call returns;
    the caller says their number in the result (``captured_for_time``). It settles the designs,
    one way or the other:

    - it returns: the baseline holds the designed tests. The candidate's worktree takes the
      designed commit (both worktrees hold the tests from here on), and the designs are settled.
    - the original changed under it (baseline_guard.OriginalChanged: a designed test left a file
      in the original's worktree, above all): that baseline is evidence of nothing, so none of
      those designs is kept (execution._drop_designs). The original is back at the commit before
      them, which is the tree the job seals again, plan.json and the readiness audit are that
      plan's again, and the call returns the baseline in force for it: the saved one when its
      fingerprint holds (no check runs), else a capture of the tree the job is back on, which is
      the job's ordinary capture (a change of the original under that one is raised, and the job
      waits for its owner).
    - nothing that was measured changed but the kind of compute node its checks ended on
      (baseline_guard.PlaceChanged): that capture is not kept either, and no design is at fault
      for it. The designs stay, their sessions were paid for, and the capture is made again by
      the job itself, on the kind it is on now, RECAPTURES times, as the job's first capture is
      (_first_capture); the result says how often (``captured_again``). After those the error is
      raised with the designs still waiting (``captures`` on it), and a resume makes the capture
      again.

    - it returns, and a designed check of those designs did not pass in it, or not the same way
      in every run (execution._designs_fail: it failed, a repeated run differed, or it ran out
      of its time, which is asked of the capture that is made once more before it counts: one
      run over the limit takes no file out, and the result says that such a capture was made,
      ``captured_for_time``; it counts a capture made for time alone, and not the capture after a
      drop, which asks a file that waits beside the ones that went and would be made without the
      time-out too). The trial of its design had passed the file; a job that widens runs the accepted
      files no more together before it commits them, and this capture is the first run of any
      job's designed files in the original's worktree. Such a check would stay in the baseline as
      one the original does not pass: those files go again, they alone (execution._drop_failing),
      and the capture is made once more with the others. Once: what the capture that follows says
      of a designed check stands, as it did before this end existed. Where none of the designed
      files is left, the call returns the baseline in force for the plan before them, as in the
      second case.

    - it returns, and a retained check of the project that passed in the capture before the
      designs fails in this one (execution._designs_break: a type check, a lint, a build, a run of
      the whole suite that reads a designed file it was not told of). The job put the cause on its
      original itself, so that capture is not kept either: the designed files go again
      (execution._drop_breaking), those of the leaves whose files the failing checks' output
      names where that can be told, and the capture is made once more with the others; where a
      check still fails then, or it cannot be told, none of the designs is kept and the call
      returns the baseline in force for the plan before them, as in the second case. (Before,
      the job went on with a check that "failed on the original" and was no criterion for any
      candidate: every comparison was unverified, and the delivery had gaps for it.)

    Any other end of the capture (a compute node that cannot be used, a stop) leaves the designs
    waiting: the capture is made again."""
    config, job_dir = ctx.config, ctx.job_dir
    progress = ex._progress(config)
    original = original_root(job_dir, progress)
    # ``partly``: what a first drop for a broken check took out while other designs stayed. ``drops``: every
    # drop of this call as it was made, each with its cause (a drop for a file's own failure may come before
    # or after one for a broken check: asked in that order of each capture, and each once).
    again, partly, drops = 0, None, []
    # ``anew``: the next capture is made, not taken from a saved one, because it is asked once more of the files
    # that ran out of their time (the record of the waiting designs lets it be asked once: execution._designs_fail).
    # Each such capture is entered in ``for_time`` where it is decided, and no return of this function says it:
    # the caller does, once.
    anew = False

    def went():
        """What this call dropped in all (``drops``, in the order they were made; None for none): the
        counts added, ``kept`` as the last drop left it, and why: ``reason`` is the cause of the first
        drop (DROPPED_FOR), and ``also`` lists the other causes, in order, where files went for more
        than one in this call."""
        if not drops:
            return None
        causes = list(dict.fromkeys(drop["reason"] for drop in drops))
        return {"tests": sum(drop["tests"] for drop in drops),
                "performance": sum(drop.get("performance", 0) for drop in drops),
                **({"kept": drops[-1]["kept"]} if "kept" in drops[-1] else {}),
                "reason": causes[0], **({"also": causes[1:]} if causes[1:] else {})}

    def back(plan, base):
        """The job is on ``plan`` after designed files went: the candidate's worktree at ``base`` (the commit
        the job had before the designs), the original's seal, plan.json and the audit."""
        # A capture that was stopped after it gave the candidate's worktree the designed commit (the merge
        # below) left it ahead of that commit: it returns there, so no file of a dropped design stays in the
        # candidate. Before the seal that worktree holds the original alone, and takes the designed files
        # that stay with the capture that keeps them.
        if ex._text_git(ctx.worktree, "rev-parse", "HEAD") != base:
            ex._git(ctx.worktree, "reset", "--quiet", "--hard", base)
        ledger.set_head(progress, original=_sealed(original))
        _seal(ctx, progress)
        ex._save(job_dir / "plan.json", plan)
        ex._save(job_dir / "execution-readiness.json", _readiness(config, original, plan))
    while True:
        try:
            result, anew = _capture(ctx, plan, progress, force=force or anew), False
            failed, slow = ex._designs_fail(job_dir, result["baseline"])
            if failed:
                # Designed files did not pass on the original as committed: they go, they alone, and the others
                # are captured once more (asked once: the record of the waiting designs says that files went).
                base = ex._read(job_dir / ex.PENDING_BASE)["git_head"]
                plan, dropped = ex._drop_failing(config, job_dir, original, plan, failed, slow, result["baseline"])
                drops.append(dropped)
                back(plan, base)
                if ex._pending_designs(job_dir):
                    continue  # (a file that waits beside them is asked by the capture after this drop: not counted)
                return _capture(ctx, plan, progress, force=force), plan, went()  # (none of the designs is left)
            # The files that ran out of their time in this capture (no other went): nothing is taken out, and
            # the capture is made once more with them, a new one whatever a saved one says of this plan.
            ex._await_time(job_dir, result["baseline"], slow)
            if slow:
                anew = True
                for_time.append(result["artifact"])  # (the capture that saw the time-out: one more is made for it)
                continue
            broke = ex._designs_break(job_dir, result["baseline"])
            if broke:
                # The designed files broke a check of the project's own on the original: they go, the named
                # leaves' first and all of them where that does not mend it or cannot be told.
                base = ex._read(job_dir / ex.PENDING_BASE)["git_head"]
                plan, dropped = ex._drop_breaking(config, job_dir, original, plan, broke, whole=partly is not None)
                drops.append({**dropped, "reason": DROPPED_FOR[1]})
                back(plan, base)
                if dropped.get("kept"):
                    partly = dropped
                    continue
                return _capture(ctx, plan, progress, force=force), plan, went()
            break
        except guard.PlaceChanged as error:
            if again == RECAPTURES:
                error.captures = again + 1
                raise
            again += 1
            ex._event(job_dir, "baseline", "The baseline's checks ended on another kind of compute node than "
                      "its capture began on, so nothing of that capture is kept. Nothing the checks read changed "
                      "otherwise, and the designed tests stay: the job captures its baseline with them again by "
                      "itself, on the kind it is on now (" + str(again) + " of at most " + str(RECAPTURES)
                      + " times).", event_codes=["baseline_captured_again"])
        except guard.OriginalChanged as error:
            plan, dropped = ex._drop_designs(config, job_dir, original, error)
            drops.append({**dropped, "reason": DROPPED_FOR[0]})
            # A capture that was stopped after it gave the candidate's worktree the designed commit (the merge
            # below) left it ahead of the plan the job is back on: it returns with the original, so no file of
            # a dropped design stays in the candidate. Before the seal that worktree holds the original alone.
            if ex._text_git(ctx.worktree, "rev-parse", "HEAD") != plan["git_head"]:
                ex._git(ctx.worktree, "reset", "--quiet", "--hard", plan["git_head"])
            ledger.set_head(progress, original=_sealed(original))
            _seal(ctx, progress)
            ex._save(job_dir / "plan.json", plan)
            ex._save(job_dir / "execution-readiness.json", _readiness(config, original, plan))
            # With force as the caller gave it: a capture asked for regardless reuses no saved baseline here either.
            # (Some may have gone before, for a check of their own that did not pass or a check they broke.)
            return _capture(ctx, plan, progress, force=force), plan, went()
    # The candidate starts from the same commit, so both worktrees hold the designed tests.
    ex._git(ctx.worktree, "merge", "--quiet", "--ff-only", plan["git_head"])
    # The baseline's record before the designs are settled: a call stopped between the two leaves the designs
    # waiting, and the next capture finishes it (it reuses this baseline or captures again, merges, settles).
    # Settled first, a stopped call left the designed plan beside the baseline before it with nothing pending,
    # and a change of the original under the next capture could no longer drop the designs.
    ex._save(job_dir / "baseline-result.json", result["baseline"])
    ex._settle_designs(job_dir)
    return ({**result, "captured_again": result.get("captured_again", 0) + again} if again else result), plan, went()


PROBLEM_TEXT = 500  # characters of one problem a result names (a leaf list may be long; the leaves are listed apart)


def usability(config, plan, baseline, *, whole=True, job_dir=None):
    """What a controller decides the rest of the freeze from, of the original baseline ``baseline`` (a
    capture of ``plan``): whether it is a usable oracle the seal would keep (``usable``: safe, and
    without baseline_problems, checks by alias), the problems, how many knockouts it did not evaluate
    (pairs of a check and a leaf its knockout matrix left not_assessed: the budget ran out, the check
    is heavy or did not reproduce in an export), the selected leaves without a valid test (capability
    ids, the first acceptance.LISTED of them; missing_leaves counts them all, and a later round may
    pass the list as design_leaf_tests' leaves), the original tests still to migrate that no design
    call has given a designer, how many and by leaf (``original_tests_to_migrate``, for the job
    ``job_dir`` where there are some: a design call that names leaves designs for those leaves
    alone, so a controller that names only the leaves without a valid test leaves these to a
    seal after which they stay unverified) and how many cases of the original's checks are
    doctests of production docstrings (pinned: a candidate passes them only with the original's
    examples in those docstrings, which an author copies from the file it is lent). Counts, aliases
    and capability ids only. Under a diagnostic contract
    (``whole`` false: a selection of the requirements' checks) a baseline is no oracle of delivery:
    ``usable`` is None and no problem is named."""
    from .acceptance import LISTED, _check_aliases, pinned_docstring_examples
    problems = baseline_problems(config, baseline, _check_aliases(plan)) if whole else []
    coverage, matrix = baseline.get("leaf_coverage") or {}, (baseline.get("validity") or {}).get("matrix")
    pinned = pinned_docstring_examples(baseline)
    return {"usable": (not _unsafe(baseline) and not problems) if whole else None,
            "problems": [problem if len(problem) <= PROBLEM_TEXT else problem[:PROBLEM_TEXT] + " ..."
                         for problem in problems],
            **({"knockouts_not_evaluated": sum(pair.get("outcome") == "not_assessed" for pairs in matrix.values()
                                               for pair in pairs.values())} if isinstance(matrix, dict) else {}),
            "leaves_without_valid_test": sorted(coverage.get("missing") or [])[:LISTED],
            **({key: value for key, value in design_left(config, job_dir, plan, baseline).items()
                if key == "original_tests_to_migrate"} if job_dir is not None else {}),
            "docstring_example_cases": pinned["cases"] if pinned else 0}


def _baseline_summary(baseline):
    coverage = baseline.get("leaf_coverage", {})
    lost = _not_reproduced(baseline)
    return {"outcome": "failed" if _unsafe(baseline) else baseline.get("verification_status"),
            "unsafe": _unsafe(baseline), "leaf_coverage": coverage.get("status"),
            "missing_leaves": len(coverage.get("missing", [])),
            **({"checks_not_reproduced_in_export": len(lost)} if lost else {})}


def _not_reproduced(baseline):
    """The retained checks that pass on the original but not in a pristine export of its commit, or
    for which no export could be made (leaf_test_validity.assess): no knockout of them was tried,
    so they are a valid test of no leaf."""
    return sorted({issue["check"] for issue in (baseline.get("validity") or {}).get("issues", [])
                   if issue.get("code") == "check_not_reproduced_in_export"})


def _say_not_reproduced(ctx, baseline):
    """An event when retained checks cannot be reused as leaf tests, so that test design for their
    leaves is no surprise. The checks and what each printed are in the baseline record's validity
    issues: an event names neither."""
    lost = _not_reproduced(baseline)
    if lost:
        total = len((baseline.get("validity") or {}).get("checks", {}))
        ex._event(ctx.job_dir, "baseline", f"{len(lost)} of {total} retained checks pass on the original but not "
                  "in a pristine export of its commit (what such a check needs beyond the committed files is "
                  "missing there, or no export could be made): no knockout of them was tried, so they are a "
                  "valid test of no leaf. The baseline record names each under validity.issues "
                  "(check_not_reproduced_in_export), with the last line it printed.",
                  event_codes=["checks_not_reproduced_in_export"])


def unverified_on_original(baseline):
    """What the original's own run of the retained checks did not show for want of something in the
    test environment, counted from the original baseline's record; None when there is nothing of
    the kind (or no record that can be read).

    ``skipped``: the cases that were skipped (``cases``) and in how many checks, how many different
    reasons their reports state (leaf_test_validity.parse_junit's ``case_skips``) and how many
    cases the most frequent reason accounts for (``most``); ``modules``, where there are any, is
    how many of the cases are test modules that were skipped as a whole (pytest.importorskip at
    the top of the file), each of which a report counts as one case whatever number of tests it
    holds. A check whose every case was skipped is a gap already (check_executes_no_cases); one
    that skipped some passes and counts as verified, and nothing else adds its skipped cases up.

    ``missing_module``: the checks that did not pass and whose recorded outcome names an import
    that failed (ModuleNotFoundError or ImportError among the errors of their cases, or in what
    the plain output of a check without a case report says, see failure_digest), the cases that
    failed so (of the at most MAX_FAILED_CASES whose error a result keeps) and how many different
    modules the errors name. Such a check is a preexisting failure and no criterion; this says
    that the reason is the environment."""
    from ..failure_digest import _IMPORT_ERRORS
    try:
        results = ex.checks_api._load_baseline(Path(baseline["original_baseline_path"])).get("results", [])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    skipping, reasons, wholes, failing, cases, modules = [], {}, 0, 0, 0, set()
    for result in results:
        if not isinstance(result, dict) or result.get("status") == "not_run":
            continue
        skipped = (result.get("cases") or {}).get("skipped") if isinstance(result.get("cases"), dict) else None
        if type(skipped) is int and skipped > 0:
            skipping.append(skipped)
            for item in result.get("case_skips") or []:
                reasons[item["reason"]] = reasons.get(item["reason"], 0) + item["cases"]
                wholes += item.get("modules") or 0
        of_cases = list(result["case_errors"].values()) if isinstance(result.get("case_errors"), dict) else []
        of_output = result["output_errors"] if isinstance(result.get("output_errors"), list) else []
        absent = [[error for error in errors if isinstance(error, dict) and error.get("type") in _IMPORT_ERRORS]
                  for errors in (of_cases, of_output)]
        if result.get("status") != "passed" and any(absent):
            failing, cases = failing + 1, cases + len(absent[0])
            modules.update(error["missing"] for errors in absent for error in errors if isinstance(error.get("missing"), str))
    found = {**({"skipped": {"cases": sum(skipping), "checks": len(skipping), "reasons": len(reasons),
                             "most": max(reasons.values(), default=0), **({"modules": wholes} if wholes else {})}}
                if skipping else {}),
             **({"missing_module": {"checks": failing, "cases": cases, "modules": len(modules)}} if failing else {})}
    return found or None


def _say_unverified_on_original(ctx, baseline):
    """One event when the original's run skipped cases, or checks failed there for a module that
    could not be imported (unverified_on_original): the owner reads when the baseline is captured
    that part of the retained checks verifies nothing in this test environment, and why, instead
    of finding a gap in what was delivered hours later (in eight jobs of one series the original
    skipped 27 cases in five projects, and no record said so in one place).

    A warning: nothing here enters the baseline's own issues, where any entry makes the baseline
    unverified and keeps a delivery from succeeding, and most projects skip something. Counts only,
    as every event: the reasons are what tests printed and the modules are names of the project's
    code and of its dependencies, so the baseline's record holds them, with each check's result."""
    found = unverified_on_original(baseline)
    if not found:
        return

    def some(count, one, many):
        return f"{count} {one if count == 1 else many}"

    skipped, missing = found.get("skipped"), found.get("missing_module")
    said = []
    if skipped:
        said.append(some(skipped["cases"], "case", "cases") + " of " + some(skipped["checks"], "retained check", "retained checks")
                    + (" was skipped" if skipped["cases"] == 1 else " were skipped")
                    + (" (" + some(skipped["reasons"], "reason", "different reasons") + " stated, the most frequent for "
                       + some(skipped["most"], "case", "cases") + ")" if skipped["reasons"] else " (no reason stated)")
                    # A report holds one case for such a module, so the count understates what was not run.
                    + ("; " + some(skipped["modules"], "of these cases is a whole test module", "of these cases are whole "
                              "test modules") + " skipped at collection, counted as one case"
                       + ("" if skipped["modules"] == 1 else " each") + " whatever number of tests a module holds"
                       if skipped.get("modules") else ""))
    if missing:
        said.append(some(missing["checks"], "retained check", "retained checks") + " failed where a module could not be "
                    "imported (" + some(missing["cases"], "case", "cases") + ", "
                    + some(missing["modules"], "module", "modules") + " named)")
    ex._event(ctx.job_dir, "baseline", "On the original, " + " and ".join(said) + ". A skipped case verifies nothing "
              "and a check that fails on the original is no criterion, so this job verifies none of what they cover. "
              + (NODE_SKIPPED_WARNING if skipped and _node_selection(ctx) else
                 "This is a warning about the test environment (a package, a GPU build, a compiled extension or a device "
                 "that is not there) and no issue of the baseline.")
              + " The original baseline's record holds the reasons and "
              "the modules with each check's result (case_skips; missing, under case_errors and output_errors).",
              event_codes=["unverified_on_original"])


# What the warning says in place of "the test environment" where cases were skipped and the selected
# capabilities' source is all of the Node ecosystem: its test runners report a test the project itself skips
# without a reason. A selection of any other source, and one whose checks only failed for a missing module,
# reads the sentence it always read.
NODE_SKIPPED_WARNING = ("This is a warning and no issue of the baseline. A case that a test runner reports as skipped "
                      "without a reason is usually one the project itself skips or leaves to do (vitest's and the "
                      "Node test runner's it.skip and it.todo), and says nothing against the test environment: look "
                      "at the test before taking it for a package that is not installed or an add-on that was not "
                      "built.")


def _node_selection(ctx):
    """Whether the source the job's selected capabilities own is all of the Node ecosystem
    (rewrite.selected_ecosystem); False where the plan cannot be read."""
    try:
        return rewrite.selected_ecosystem(ctx.read("plan.json")) == "node"
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        return False


def _say_pinned_docstrings(ctx, baseline):
    """An event when cases of the retained checks are doctests of production docstrings
    (docstring_examples): a candidate passes them only with the original's examples in those
    docstrings. That is text of the original which every author copies from the files it is lent
    (source_reference names the objects in the index of each call's files), so the owner reads
    here, before any author ran, how many such cases there are. Counts only: an event names no
    case."""
    from .acceptance import pinned_docstring_examples
    found = pinned_docstring_examples(baseline)
    if not found:
        return
    ex._event(ctx.job_dir, "baseline", f"{found['cases']} cases of {found['checks']} retained checks are doctests of "
              "production docstrings. A candidate passes them only with the original's examples in those docstrings, "
              "unchanged. Every author call is lent the files that hold them and is told which objects they are: "
              "their examples are text of the original that an author copies.",
              event_codes=["docstring_examples_pinned"])


def _say_read_docstrings(ctx, baseline):
    """An event when the original's own code reads docstrings of the original when it runs
    (docstring_examples.read_at_run_time, as the original baseline keeps it): their wording is
    behavior that an author is told to copy unchanged where a kept capability reads it, so the
    owner reads here how many there are in the whole original (each capture says it, like the
    events beside it). It also says what the reading could not walk, by the kind of error, which
    names nothing: before, a file that could not be read was known to nobody. Counts only."""
    try:
        read = ex.checks_api._load_baseline(Path(baseline["original_baseline_path"])).get("docstrings_read_at_run_time")
    except (OSError, ValueError, KeyError, TypeError):
        return
    if not isinstance(read, dict) or not read:
        return
    if isinstance(read.get("unread"), str):
        ex._event(ctx.job_dir, "baseline", "The original's source could not be read for the docstrings its own code reads "
                  f"when it runs ({read['unread']}): no author is told of any, and the checks that compare what the "
                  "program prints are what holds a candidate to them.", event_codes=["docstrings_read_at_run_time_unread"])
        return
    objects, constants = (len(read.get(key)) if isinstance(read.get(key), dict) else 0 for key in ("objects", "constants"))
    unread = read.get("unread_files") if type(read.get("unread_files")) is int else 0
    if objects:
        # The number is of the whole original: which of them a kept capability reads is said to each author call.
        ex._event(ctx.job_dir, "baseline", f"In all its files that are no tests, the original's source reads {objects} of "
                  f"its docstrings when it runs, with {constants} string constants joined to them (a program that prints "
                  "one as its help or parses its options out of one). Where code of a kept capability reads one, its "
                  "wording is behavior: an author call is told of those, to copy them unchanged; nothing checks that by "
                  "itself.", event_codes=["docstrings_read_at_run_time"])
    if unread:
        kinds = read.get("unread_kinds") if isinstance(read.get("unread_kinds"), dict) else {}
        said = ", ".join(f"{kind} in {count}" for kind, count in sorted(kinds.items()) if isinstance(kind, str) and type(count) is int)
        ex._event(ctx.job_dir, "baseline", f"{unread} files of the original could not be walked for the docstrings its code "
                  "reads" + (f" ({said})" if said else "") + ": they name no docstring to any author.",
                  event_codes=["docstrings_read_at_run_time_unread"])


def _shared_design(ctx, report=None):
    """The shared layout's designed leaf tests, committed on the one worktree's branch (plugin's).
    ``report``: who is told where the design is (_designed)."""
    config, job_dir = ctx.config, ctx.job_dir
    plan, baseline = ctx.read("plan.json"), ctx.read("baseline-result.json")
    if _unsafe(baseline):
        ex._migration_targets(job_dir, plan)  # what no design can migrate is set aside all the same
        return {"outcome": "not_run", "reason": "unsafe_baseline"}
    call = {}
    designed = ex._freeze_designed_tests(config, plan, baseline, ctx.worktree, job_dir, call=call, progress=report)
    if designed is plan:
        return {"outcome": "not_run" if not (job_dir / "designed-tests.json").is_file() else "done",
                "plan_changed": False, "recapture_owed": False}
    ex._save(job_dir / "plan.json", designed)
    ex._save(job_dir / "execution-readiness.json", _readiness(config, ctx.worktree, designed))
    return {"outcome": "done", "plan_changed": True, "recapture_owed": True, "committed": _committed(call)}


@tool("design_leaf_tests", "freeze", "Design and review tests for selected leaves the baseline left without a "
      "valid test, and give each leaf's designer the original tests the conversion marked for migration, to rewrite "
      "through public entry points or leave out with a reason. Designers may also write scenario files, which only "
      "give inputs: what the original shows for each is what a candidate must show (with the policy's scenarios "
      "\"all\", also for leaves that have their valid tests). Commit the accepted files on the original. The step "
      "ends there and captures nothing: a call that committed files says recapture_owed, the baseline the job has is "
      "the one from before them, capture_baseline (the next step) captures it again with them, and seal_contract is "
      "refused until then. In a controller job it may be called again until the seal: "
      "each call designs only for leaves that still lack a valid test or have original tests left to migrate (and "
      "scenario files for a leaf no call gave a designer), and one with none returns not_run with the reason. Designs "
      "made in several calls pay one capture: a leaf that a call since the last capture gave a designer is no target "
      "until that capture says whether it still lacks a valid test. A call that ran designers lists per leaf "
      "what it accepted, rejected (by reason code) and migrated, and counts its sessions; one given leaves lists those "
      "it gave no designer, by why (not_targeted), and what it left for a later call (left: the leaves without a valid "
      "test, the original tests to migrate by leaf and the leaves for scenario files that no call has given a designer; "
      "after the seal no tool designs for them).",
      params={"leaves": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200,
                         "uniqueItems": True,
                         "description": "Capability ids of selected leaves: design only for those among the targets "
                                        "(leaves without a valid test, leaves with original tests to migrate and, with "
                                        "the policy's scenarios all, leaves for scenario files); null for every target. "
                                        "A controller job's. The result's not_targeted lists the named leaves that are "
                                        "no target, by why: awaiting_capture (a design since the last capture gave "
                                        "it a designer: capture_baseline first), awaiting_knockout (its test lacks "
                                        "only a knockout the baseline's time ran out before), has_valid_test, "
                                        "exempted, and for a leaf of C/C++, Rust or Go source whose tests are valid "
                                        "only without knockout evidence: no_build_shell (the tree gives that "
                                        "language no build shell), knockout_units_missing or "
                                        "knockout_units_unavailable (no knockout reaches its own source: the build "
                                        "shell builds none of its source files by itself, or the language's toolkit "
                                        "cannot say which it builds), toolchain_not_available, "
                                        "build_failed_on_original, shell_fails_in_edition or not_collected (no "
                                        "designed file of its language can be built in this job); designed_before "
                                        "(scenario files, given once a leaf), "
                                        "scenarios_not_offered, carried_without_test (the manifest carries it "
                                        "for want of a valid test: no author writes it), carried_for_scope (the "
                                        "manifest keeps it as the original's because the selected scope needs it: "
                                        "no author writes it), not_assessed."}},
      requires=_designable, effects="invoke_runner execute_checks create_branch write_evidence")
def design_original_tests(ctx, leaves=None):
    with _telling(ctx, "design_leaf_tests", stage="design") as report:
        return _designed(ctx, leaves, report)


def _designed(ctx, leaves, report=None):
    """design_leaf_tests' work; ``report`` says how far it is while it runs (design_original_tests):
    the design's own stages and rounds (leaf_test_design.design_tests' ``progress``)."""
    if _shared(ctx):  # committed once, on the one worktree
        if leaves is not None:
            raise Refused("In the shared layout tests are designed once, for every leaf: leaves is a controller job's")
        return _shared_design(ctx, report)
    config, job_dir = ctx.config, ctx.job_dir
    plan, baseline = ctx.read("plan.json"), ctx.read("baseline-result.json")
    if leaves is not None:
        from ..leaf_test_validity import selected_leaves
        unknown = sorted(set(leaves) - set(selected_leaves(plan)))
        if unknown:  # refused before anything runs: a name no target can have
            raise Refused("Not a selected leaf of this job: " + ", ".join(unknown[:5]) + " (leaves are capability ids)")
    if _unsafe(baseline):
        ex._migration_targets(job_dir, plan)  # what no design can migrate is set aside all the same
        return {"outcome": "not_run", "reason": "unsafe_baseline"}
    progress = ex._progress(config)
    original = original_root(job_dir, progress)
    call = {}
    designed = ex._freeze_designed_tests(config, plan, baseline, original, job_dir, leaves=leaves, call=call,
                                         progress=report)
    if designed is not plan:
        # The step ends at its commit. What it committed is kept for the capture that follows (which drops the
        # design when the original changes under it), the original's new tree is the one sealed from now on, and
        # the plan is the designed one: the baseline on record is now one of the plan before it (capture_owed).
        ex._pend_design(job_dir, plan, call["committed"])
        ledger.set_head(progress, original=_sealed(original))
        _seal(ctx, progress)
        ex._save(job_dir / "plan.json", designed)
        ex._save(job_dir / "execution-readiness.json", _readiness(config, original, designed))
    # What the designers' and reviewers' sessions of this call did, leaf by leaf and in counts, and the leaves it was
    # named that it gave no designer, by why (the owner's decision 68: never dropped without a word).
    counted = sessions(call["directory"], own=call["directory"].name == "design") if "directory" in call else None
    # And what its leaves left for a later call: the targets no call has given a designer yet.
    left = design_left(config, job_dir, designed, baseline) if leaves is not None else {}
    seen = {**(_designed_leaves(call) if call.get("recorded") else {}),
            **({"sessions": counted} if counted else {}),
            **({"not_targeted": call["not_targeted"]} if call.get("not_targeted") else {}),
            # The test runner the design's command names and that is not installed (reason test_runner_not_installed).
            **({"runner": call["runner"]} if call.get("runner") else {}),
            **({"left": left} if left else {})}
    if not call.get("recorded"):  # no designer ran: why not
        return {"outcome": "not_run", "reason": call.get("reason", "no_target"), "plan_changed": False, **seen}
    # Designers ran (designed-tests.json keeps every call's record). Whether a capture is owed is the job's
    # records' to say: this call's commit, or an earlier one's that no capture has followed yet.
    return {"outcome": "done", "plan_changed": designed is not plan,
            "recapture_owed": capture_owed(ctx.state) is not None,
            **({"committed": _committed(call)} if designed is not plan else {}), **seen}


def _committed(call):
    """What a design call committed on the original, counted (its ``committed``, execution._freeze_designed_tests):
    test files (the ones kept as pinned among them), scenario files and performance files."""
    committed = call["committed"]
    scenarios = sum(1 for test in committed["accepted"] if test.get("scenario"))
    return {"tests": len(committed["accepted"]) - scenarios, "scenarios": scenarios,
            "performance": (committed.get("performance") or {}).get("files", 0)}


CODE = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")  # a reason code of a rejection: snake case, no text of a session


def _designed_leaves(call):
    """This design call's results leaf by leaf (its record, execution._freeze_designed_tests' ``call``),
    each leaf it gave a designer once (``per_leaf``, at most acceptance.LISTED of them, in id order;
    ``per_leaf_omitted`` counts the rest): the tests accepted and kept as pinned, the rejected ones by
    reason code (the first of a rejection's reasons, which is its code; the text after it, which a
    session or reviewer wrote, is never named), the scenario files apart (``scenarios``), the
    performance files apart too (``performance``: accepted, and rejected by reason code; they are
    no tests of the leaf, and only a job with performance acceptance on has any) and how the
    original tests given to migrate now stand (``migration``: migrated, excluded, unverified).
    Whether a leaf still lacks a valid test is the next capture's to say (its result's
    ``leaves_without_valid_test``): the design ends before it."""
    from .acceptance import LISTED
    record, migration = call["record"], call.get("migration") or {}
    rows = {}

    def row(leaf):
        return rows.setdefault(leaf, {"leaf": leaf, "accepted": 0, "pinned": 0, "rejected": {}})
    for leaf in record.get("leaves") or []:
        row(leaf)
    for key in ("accepted", "pinned"):
        for test in record.get(key) or []:
            item = row(test.get("capability"))
            if test.get("scenario"):
                item.setdefault("scenarios", {"accepted": 0, "pinned": 0, "rejected": {}})[key] += 1
            else:
                item[key] += 1
    for test in record.get("rejected") or []:
        reasons = test.get("reasons") or []
        code = reasons[0] if reasons and isinstance(reasons[0], str) and CODE.fullmatch(reasons[0]) else "other"
        item = row(test.get("capability"))
        counts = (item.setdefault("scenarios", {"accepted": 0, "pinned": 0, "rejected": {}})["rejected"]
                  if test.get("scenario") else
                  item.setdefault("performance", {"accepted": 0, "rejected": {}})["rejected"]
                  if test.get("performance") else item["rejected"])
        counts[code] = counts.get(code, 0) + 1
    for test in record.get("performance") or []:  # the accepted performance files (a job with performance acceptance on)
        row(test.get("capability")).setdefault("performance", {"accepted": 0, "rejected": {}})["accepted"] += 1
    for leaf, counts in migration.items():
        row(leaf)["migration"] = counts
    listed = [rows[leaf] for leaf in sorted(rows, key=str)]
    return {"per_leaf": listed[:LISTED], **({"per_leaf_omitted": len(listed) - LISTED} if len(listed) > LISTED else {})}


def verifier_tokens(root, protected, plan):
    """What the verifier's own files count toward the size of every candidate of the job (rewrite.verifier_tokens),
    for its record of them (rewrite-state.json: ``verifier_tokens``, there when it is more than nothing): the
    files ``protected`` and the configuration integration keeps, read in the original's tree ``root`` and
    counted as ``plan``'s measurement of the original counted them. None where that cannot be read or
    counted: the record then names no number, every author is told the whole candidate's target as before,
    and the job's own measurement decides as it always does."""
    try:
        return rewrite.verifier_tokens(root, protected, plan["size_measurement"]["inventory"])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def settle_owed(state):
    """What the job settles before its seal for the capabilities it cannot verify here
    (untested.decide's record), or None: before the seal, with a baseline of the job's plan on
    record (one that is stale says nothing yet of the plan's leaves), once in a job, and never in a
    pair's draft job, which captures no baseline of its own and whose main job decides."""
    from .. import pair, untested
    if state.checkpoint or pair.role(state.config) == "draft" or _settled(state):
        return None
    record = untested.read(state.job_dir)
    if record is not None:
        return record  # of a step that wrote its record and did not return: the step is taken again (settle_untested)
    try:
        plan, baseline = ex._read(state.job_dir / "plan.json"), ex._read(state.job_dir / "baseline-result.json")
    except (OSError, ValueError):
        return None
    if capture_owed(state):
        return None
    try:
        root = ex._job_worktree(state.config) if layout(state.config) == "shared" else original_root(
            state.job_dir, state.progress)
    except (Refused, ex.CheckpointInvalid):
        root = None
    return untested.decide(plan, baseline, root)


def _settled(state):
    """Whether the job's settle step returned: once it has, the job settles nothing again."""
    return any(op["tool"] == "settle_untested" and op["status"] == "ok" for op in state.history)


def _settles(state):
    """settle_untested's requirement: before the seal, once a baseline is on record, once, and never
    in a pair's draft job (it validates nothing, so every capability would read as unverifiable)."""
    from .. import pair
    if pair.role(state.config) == "draft":
        return "A draft job settles nothing: its main job decides what the edition keeps and leaves out"
    if state.checkpoint:
        return "The job's contract is already frozen"
    if not (state.job_dir / "baseline-result.json").is_file():
        return "Run capture_baseline first"
    if _settled(state):
        return "The job settled once what it cannot verify here; what a later capture still finds is rewritten and marked"
    return None


def _say_settled(job_dir, record, wide=False):
    """The events of what the job kept and left out for want of verification (settle_untested), each
    with the capabilities by the group of their cause: what is left out first, since that is what
    an edition's reader must know; then what is kept; then, where the test environment is the
    cause, the advice. The first of them says when more than half of the selected source is so."""
    from ..capabilities import GROUPS
    words = {"environment": "the test environment could not run their checks",
             "hardware": "this machine has not the hardware they need", "no_valid_test": "they have no valid test"}

    def some(entries):
        return str(len(entries)) + (" selected capability" if len(entries) == 1 else " selected capabilities")

    def by_cause(entries):
        return "; ".join(words[group] + ": " + _some([entry["capability"] for entry in entries if entry["group"] == group])
                         for group in GROUPS if any(entry["group"] == group for entry in entries))
    share = 100 * record["unverified_tokens"] / record["selected_tokens"] if record["selected_tokens"] else 0.0
    much = (" That is more than half of the selected source (" + format(share, ".0f") + "% of its tokens): the "
            "edition this job makes is mostly not what it rewrites and verifies." if share > 50 else "")
    carried, dropped = record["carried"], record["dropped"]
    if dropped:
        tokens = sum(entry["tokens"] for entry in dropped)
        ex._event(job_dir, "baseline", "This edition does not hold " + some(dropped) + ", which cannot be verified "
                  "on this machine (" + by_cause(dropped) + "): " + str(tokens) + " tokens of the original. The job "
                  "planned again without " + ("it" if len(dropped) == 1 else "them") + " and captures its baseline "
                  "once more. To have such a capability in the edition, as the original's code, run with "
                  "untested=keep or name its paths under carry=." + much,
                  event_codes=["untested_capabilities_dropped"])
    if carried:
        needed = [entry["capability"] for entry in carried if entry["reason"] == "needed_by_kept"
                  and not entry.get("undecided")]
        unread = [entry["capability"] for entry in carried if entry.get("undecided")]
        blind = len(record.get("undecided_checks") or ())
        dim = len(record.get("undecided_files") or ())  # staying files that may import more than was read
        files = sum(len(entry["files"]) for entry in carried)
        ex._event(job_dir, "baseline", some(carried) + " cannot be verified on this machine and " + (
                  "is" if len(carried) == 1 else "are") + " kept as the original's code (" + by_cause(carried)
                  + "): " + str(files) + (" file" if files == 1 else " files") + " that no author writes. "
                  + ((str(len(needed)) + " of them would not be in this edition, but code or a check that stays needs "
                      + ("it" if len(needed) == 1 else "them") + " (" + _some(needed) + "). ") if needed else "")
                  # Not "needed": nothing was read. A check without a declared Python input and without a
                  # runtime record says nothing of what it imports.
                  + ((str(len(unread)) + " of them would not be in this edition, and nothing was found that needs "
                      + ("it" if len(unread) == 1 else "them") + ", but that is not decided: " + str(blind)
                      + (" check that stays says" if blind == 1 else " checks that stay say") + " nothing of what "
                      + ("it needs" if blind == 1 else "they need") + " (no declared Python input, no record of "
                      "the modules it loaded), so " + ("it is" if len(unread) == 1 else "they are") + " kept ("
                      + _some(unread) + "). The job's record names the checks; declare their inputs to have this "
                      "decided. ") if unread and not dim else "")
                  # The same, where a staying file of another language may import more than could be read (a
                  # computed import, a file that was not read whole), with the checks beside it or without.
                  + ((str(len(unread)) + " of them would not be in this edition, and nothing was found that needs "
                      + ("it" if len(unread) == 1 else "them") + ", but that is not decided: "
                      + ((str(blind) + (" check that stays says" if blind == 1 else " checks that stay say")
                          + " nothing of what " + ("it needs" if blind == 1 else "they need") + ", and ") if blind else "")
                      + str(dim) + (" file that stays" if dim == 1 else " files that stay") + " may import more than "
                      "could be read, so " + ("it is" if len(unread) == 1 else "they are") + " kept ("
                      + _some(unread) + "). The job's record names them. ") if unread and dim else "")
                  # ``wide``: the job's freeze runs the wider way, whose capture after a settle that left nothing
                  # out is asked without force and takes the baseline the job has where it can (advice._freeze).
                  + ("The job planned again; the capture that follows takes the baseline the job has for the new plan "
                     "where it would read the same of that plan, with no check run, and captures once more otherwise."
                     if wide and not dropped else "The job planned again and captures its baseline once more.")
                  + ("" if dropped else much),
                  event_codes=["untested_capabilities_carried_in_freeze"])
    stopped = [entry["capability"] for entry in carried if STOPPED in (entry["reason"], entry.get("cause"))]
    broken = [entry["capability"] for entry in carried if entry["group"] == "environment" and entry["capability"] not in stopped]
    if broken:
        ex._event(job_dir, "baseline", ADVICE + " (" + _some(broken) + ")",
                  event_codes=["untested_environment_advice"])
    if stopped:
        ex._event(job_dir, "baseline", STOPPED_ADVICE + " (" + _some(stopped) + ")",
                  event_codes=["untested_environment_advice"])


# What a job says, in an event and in its result, of the capabilities it keeps because the test environment
# could not run their checks: nothing is wrong with the machine, and a second run can verify them.
ADVICE = ("Capabilities are kept as the original's code because their checks fail or run no case on the original in "
          "this test environment: repair the test environment and run again to have them rewritten and verified")
# And of those it keeps because a stopping signal ended a check of theirs on both of its starts (the reason
# check_stopped, in a job of a local pair): the check did not fail and nothing is to be repaired.
STOPPED = "check_stopped"
STOPPED_ADVICE = ("Capabilities are kept as the original's code because a process stopped a check of theirs twice (a "
                  "stopping signal ended both of its starts), which says nothing about the original: run again to have "
                  "them rewritten and verified")


@tool("settle_untested", "freeze", "Before the seal, once: apply the owner's policy (untested_capabilities: keep, "
      "the default, rewrite or drop) to the selected capabilities the baseline leaves without a valid test. Kept: "
      "their files join the manifest's carry and no author writes them (always so where the test environment is the "
      "cause, and where code or a check that stays needs the capability). Dropped: they leave the job's selection. The job "
      "plans again, and capture_baseline (force) then captures the baseline of that plan; in parallel mode with "
      "widen, after a settle that left nothing out, capture_baseline without force takes the baseline the job has "
      "for that plan where a capture would read the same of it, and runs no check for it. With the policy rewrite, "
      "or with nothing to settle, it returns not_run. It stops the job when no selected capability would be left "
      "to rewrite.",
      requires=_settles, effects="write_state")
def settle_untested(ctx):
    from .. import untested
    config, job_dir = ctx.config, ctx.job_dir
    plan = ctx.read("plan.json")
    original = ctx.worktree if _shared(ctx) else original_root(job_dir, ex._progress(config))
    # A step that wrote its record and was stopped before it saved the plan (its worker died between the
    # two): the record stands, since every plan the job makes applies it already, and the step only plans
    # and saves again. Deciding anew would decide on a baseline of the plan before, for a plan that may be
    # neither.
    record = untested.read(job_dir)
    if record is None:
        if capture_owed(ctx.state):
            raise Refused("The baseline on record is not the job's plan's: capture_baseline first, which says which "
                          "capabilities are without a valid test")
        record = untested.decide(plan, ctx.read("baseline-result.json"), original, failed=ex._failed_in_capture(job_dir))
    if record is None:
        return {"outcome": "not_run", "reason": "nothing_to_settle"}
    def left(record):
        """``record``, unless nothing would be rewritten with it: an edition of kept and missing code alone
        is no result of a job, which stops with that reason."""
        if record["nothing_left"]:
            names = sorted(entry["capability"] for entry in (*record["carried"], *record["dropped"]))
            raise ex.BaselineUnusable(
                "No selected capability can be verified on this machine: every one would be kept as the original's "
                "code or left out of the edition (" + _some(names) + "), and nothing is left to rewrite. Repair the "
                "test environment, select other capabilities, or run with untested=rewrite to have them rewritten "
                "with no test")
        return record
    left(record)
    # The checks that fail for the scope already, by the user's own selection: what fails beside them in the
    # capture after this step fails for what the step leaves out (_scope_after_settle).
    from .. import scope_baseline
    failing = sorted((scope_baseline.load(job_dir) or {}).get("checks") or ())
    if failing and record["dropped"] and "scope_checks" not in record:
        record = {**record, "scope_checks": failing}
    from ..execution_readiness import ReadinessBlocked
    was_ready = ctx.read("execution-readiness.json").get("status") == "ready"

    def planned(record):
        """The job's plan with ``record`` and its readiness audit, or None where the audit refuses the plan
        or finds it no longer ready though the plan before was: a drop must never make a selection that a
        reviewed selection's audit would refuse (a check left with a capability on each side, a capability
        left without its behavior contract)."""
        ex._save(job_dir / untested.RECORD, record)
        try:
            settled = ex._replan(config, original, plan["manifest"], like=plan)
            readiness = _readiness(config, original, settled)
        except ReadinessBlocked:
            if not record["dropped"]:
                raise
            return None
        return None if record["dropped"] and was_ready and readiness.get("status") != "ready" else (settled, readiness)
    try:
        found = planned(record)
        if found is None:
            # What the step would have left out is kept instead, as what stays needs it: decided again with
            # nothing dropped, on the same plan and baseline.
            (job_dir / untested.RECORD).unlink(missing_ok=True)
            record = left(untested.decide(plan, ctx.read("baseline-result.json"), original, keep_all=True,
                                          failed=ex._failed_in_capture(job_dir)))
            found = planned(record)
            if found is None:
                raise Refused("The plan with what the job keeps is not ready, and it leaves nothing out")
        settled, readiness = found
        ex._save(job_dir / "execution-readiness.json", readiness)
    except Exception:
        # The plan was refused, or the step was stopped: nothing was settled, and the plan on record stands.
        # (A worker that is killed outright leaves the record: the step that follows its resume plans again.)
        (job_dir / untested.RECORD).unlink(missing_ok=True)
        raise
    ex._save(job_dir / "plan.json", settled)
    _say_settled(job_dir, record, wide=ex._freeze_wide(config))
    return {"outcome": "done", "policy": record["policy"],
            "carried": [entry["capability"] for entry in record["carried"]],
            "dropped": [entry["capability"] for entry in record["dropped"]],
            "needed_by_kept": [entry["capability"] for entry in record["carried"] if entry["reason"] == "needed_by_kept"
                               and not entry.get("undecided")],
            # Kept because a check that stays says nothing of what it needs: not decided, and not "needed".
            **({"undecided": [entry["capability"] for entry in record["carried"] if entry.get("undecided")],
                "undecided_checks": len(record.get("undecided_checks") or ())}
               if any(entry.get("undecided") for entry in record["carried"]) else {}),
            **({"left": record["left"]} if record.get("left") else {}), "recapture_owed": True}


def _performance_for_edition(job_dir, plan):
    """Before the seal freezes the job's performance contract: what belongs to a capability the plan
    no longer selects leaves it (performance.for_edition), with one event. That is a capability
    the job itself left out after the contract was written (settle_untested): its benchmarks would
    be measured on a candidate that has not its code, fail there, and ask authors for a repair.
    Nothing is done for a job without a contract, and a contract that cannot be read is left as it
    is: every comparison says that of it (contract_not_readable)."""
    from .. import performance
    try:
        contract = performance.contract(job_dir)
        edition = None if contract is None else performance.for_edition(contract, plan["selection"]["kept"])
    except (ValueError, KeyError, TypeError):  # no contract by its shape: nothing of a seal depends on it
        return
    if edition is None or edition is contract:
        return
    performance.write_contract(job_dir, edition)
    out = edition["not_in_edition"]
    ex._event(job_dir, "baseline", "The performance contract no longer holds what belongs to "
              + _some(out["capabilities"]) + ", which " + ("is" if len(out["capabilities"]) == 1 else "are")
              + " not in this edition: " + str(out["files"]) + (" benchmark file" if out["files"] == 1 else " benchmark files")
              + " with " + str(out["benchmarks"]) + (" benchmark" if out["benchmarks"] == 1 else " benchmarks") + " ("
              + str(out["criteria"]) + (" criterion" if out["criteria"] == 1 else " criteria") + ")"
              + ((", and " + str(len(out["claims"])) + (" claim reads" if len(out["claims"]) == 1 else " claims read")
                  + " not measured (capability_not_selected)") if out.get("claims") else "")
              + ". They are not measured and are no failure of a candidate.",
              event_codes=["performance_not_in_edition"])


@tool("seal_contract", "freeze", "Check the baseline is current (one a comparison would use now; blocked otherwise: "
      "capture_baseline again) and usable, create the authoring workspace and verification bundle, and "
      "seal the first checkpoint. A controller job's result lists the delivery-status caps already certain (caps: "
      "each a gap no tool can close, with its reason; null with caps_reason when they could not be computed).",
      requires=_in_order("seal_contract"),
      effects="write_state write_evidence")
def seal_contract(ctx):
    config, job_dir, worktree = ctx.config, ctx.job_dir, ctx.worktree
    paths = ctx.paths()
    plan, baseline = ctx.read("plan.json"), ctx.read("baseline-result.json")
    problem = _unsealable(ctx, plan, baseline) if ctx.state.strategy == "controller" else capture_owed(ctx.state)
    if problem:
        # Refused, before anything is written, as an unsafe baseline is (below): a design committed tests after
        # the last capture, or a controller job prepared the original, or what its checks read changed, and
        # every comparison would then refuse the baseline sealed here (or read the plan before the design from
        # it), while the bundle and the protected files came from it. A capture_baseline makes it current (the
        # advice takes one first). A fixed job owes one only after a design that committed files.
        raise Refused("The original baseline is not the one a comparison would use now: " + problem
                      + "; capture_baseline again before the seal")
    if _unsafe(baseline) and ctx.state.strategy == "controller":
        # Refused, before anything is written: a controller's batch ends here (capture_baseline returned
        # "failed" for it without ending the batch), and the job goes on with its next round. Raised, it
        # ended the job before its first checkpoint, for good. The fixed pipeline fails, as plugin's did.
        raise Refused("The original baseline is unsafe: its checks changed frozen inputs, so it is no oracle to seal "
                      "the contract on; capture_baseline again (force) once the cause is gone")
    readiness = ctx.read("execution-readiness.json")
    if "leaf_coverage" in baseline:
        readiness = {**readiness, "leaf_coverage": baseline["leaf_coverage"]}
    ex._save(job_dir / "baseline-result.json", baseline)
    ex._save(job_dir / "execution-readiness.json", readiness)
    if _unsafe(baseline):
        raise RuntimeError("Original baseline checks changed frozen inputs")
    # The controller reads this result and its instructions reach the author: checks by alias, never by name.
    from .acceptance import _check_aliases
    problems = baseline_problems(config, baseline, _check_aliases(plan) if ctx.state.strategy == "controller" else None)
    if problems and ctx.state.strategy != "controller":
        # Stop before authoring when no usable, repeatable oracle
        # exists; no checkpoint is written, since the baseline is never recaptured.
        if baseline.get("leaf_coverage", {}).get("status") == "blocked":
            raise ex.BaselineUnusable(problems[0])
        ex._require_behavior_baseline(config, baseline, stable_output=True)
    from .. import performance
    if performance.measures(config):
        # Only a job that measures its candidates against the original has a performance contract: a job
        # without the option asks for none, here as at every other reader of it (performance.measures).
        _performance_for_edition(job_dir, plan)
    wrapper = paths["baseline_path"] if _shared(ctx) else baseline["baseline_path"]
    frozen_files = [Path(paths["plan_path"]), Path(wrapper),
                    Path(baseline["original_baseline_path"]), job_dir / "baseline-result.json",
                    job_dir / "execution-readiness.json"]
    # What decides acceptance besides plan.json is sealed too: the record of the original checks the conversion
    # left out (a test still unverified is a gap), and in a controller job the stored plan of the owner's reviewed
    # contract, which acceptance is judged against while its requirements are in force (job_tools.contract).
    from .. import original_checks
    from ..performance import CONTRACT as performance_contract  # only a job with performance acceptance on has it
    from .. import scope_baseline  # only a job whose selection removes source has the record
    from ..untested import RECORD as settled_record  # only a job that kept or left out capabilities has it
    frozen_files += [job_dir / name for name in ("designed-tests.json", original_checks.FILE, performance_contract,
                                                 scope_baseline.RECORD, settled_record)
                     if (job_dir / name).is_file()]
    if ctx.state.strategy == "controller":
        from . import contract
        initial = contract.plan_path(job_dir, contract.INITIAL)
        records.write_bytes(initial, (job_dir / "plan.json").read_bytes())
        frozen_files.append(initial)
    # Carried files (the manifest's carry, of this selection) stay in every candidate as the verifier's, like
    # frozen inputs.
    from ..capabilities import carried_paths
    frozen = []  # test modules a check runs by name, frozen though their names say production source
    preserved = sorted(set(rewrite.protected_files(worktree, baseline, plan["inventory"], frozen,
                                                   carried=carried_paths(plan)))
                       | set(carried_paths(plan)))
    boundary = rewrite.make_workspace(job_dir / "authoring", plan)
    # What an author can check on its own drafts before handing them in (it runs no test).
    from ..author_selfcheck import install as install_selfcheck
    install_selfcheck(job_dir / "authoring", baseline.get("scope_evidence"), plan)
    # What those files count toward the size of every candidate, which no author's workspace holds: kept with the
    # record of them, so the size target an author compares its workspace with is the workspace's (verifier_tokens).
    counted = verifier_tokens(worktree, preserved, plan)
    # Where the job's designed tests stand in a directory among the source: the verifier's whole, in which an
    # author's file is refused (rewrite.integrate), so it is named to every author in the notice of the verifier's paths.
    designed = rewrite.designed_directories(plan)
    # Which paths the verifier fills, by name: an author cannot see them in its empty workspace.
    rewrite.install_verifier_files(job_dir / "authoring", preserved, baseline, frozen, counted, designed)
    ex._save(job_dir / "rewrite-state.json", {**boundary, "protected_files": preserved,
                                              **({"frozen_test_modules": sorted(frozen)} if frozen else {}),
                                              **({"verifier_tokens": counted} if counted else {}),
                                              **({"designed_test_directories": designed} if designed else {})})
    frozen_files.append(job_dir / "rewrite-state.json")
    frozen_files.extend(job_dir / "authoring" / name for name in rewrite.control_snapshot(job_dir / "authoring"))
    bundle_path = job_dir / "verification-bundle.json"
    from ..verification_bundle import export_verification_bundle
    try:
        receipt = export_verification_bundle(worktree, wrapper, bundle_path)
    except ValueError as error:
        # Portable v1 intentionally supports fewer environments than core
        # verification. Keep the original comparison authoritative and make
        # unavailable delivery evidence explicit, never a synthetic pass.
        receipt = {"schema_version": 1, "status": "unavailable", "reason": str(error)}
    ex._save(job_dir / "bundle-receipt.json", receipt)
    frozen_files.append(job_dir / "bundle-receipt.json")
    if receipt.get("status") != "unavailable":
        frozen_files.append(bundle_path)
    progress = ex._progress(config)  # the initial state; in the final set with the head the freeze kept
    ex._checkpoint(config, "frozen", ex._file_hashes(frozen_files), 0, progress=progress)
    if (job_dir / scope_baseline.TREE).exists():  # no design tries a file in it any more: its record is what stays
        scope_baseline.remove(Path(config["root"]), job_dir / scope_baseline.TREE)
    # The freeze ended without a word, and a bundle that could not be exported, or a baseline a controller
    # job seals although it is no usable oracle, was in this result alone, which no page shows. Counts and
    # the bundle's status only: the receipt keeps why, and the result which checks (by alias). Said after
    # the checkpoint, so at most once: a job stopped between the two resumes after this step and does not
    # say it (before the checkpoint it would say "sealed" too early, and again when a freeze is resumed).
    bundle = receipt.get("status", "exported")
    ex._event(job_dir, "baseline", f"The contract is sealed: {len(preserved)} verifier-owned files; the verification "
              "bundle is " + ("unavailable, which is no pass: the comparison with the original stays the evidence."
                              if bundle == "unavailable" else str(bundle) + ".")
              + (f" The original baseline is no usable oracle ({_unusable_said(config, baseline, problems)})."
                 if problems else ""), event_codes=["contract_sealed"])
    _say_untested(ctx, plan, baseline)
    _say_weakly_tested(ctx, plan, baseline)
    caps = {}
    if ctx.state.strategy == "controller":
        # The delivery-status caps that are certain now (acceptance.seal_caps): gaps no tool of the job can close.
        caps = _seal_caps(ctx, plan, readiness, baseline, problems)
    return {"outcome": "done", "protected_files": len(preserved), "bundle": bundle,
            # Production source by their names, frozen as the original's: a check runs them by name as its tests.
            **({"frozen_test_modules": sorted(frozen)} if frozen else {}),
            **({"baseline": "unusable", "problems": problems} if problems else {}), **caps}


def untested_capabilities(plan, baseline, settled=None):
    """The selected capabilities that have no valid test when the contract is sealed, by what becomes
    of them: ``carried`` (every file of theirs is under the manifest's ``carry``, so every candidate
    holds them as the original's and no author writes them) and ``rewritten`` (an author writes
    them, or a part of them, and no check of the job fails when what it writes is wrong), with the
    manifest's ``policy`` for them (capabilities.untested_policy). The files decide, not the
    declaration: ``carried_capabilities`` says why a capability is carried and is the manifest's
    to leave out, as every manifest written before it did, and a capability whose files no author
    may write was reported as "rewritten all the same".
    Without a valid test: a selected leaf the baseline's leaf coverage lists as missing (no check
    of it survived no knockout, and none could be designed), and a selected capability that owns
    files and that no retained check covers; and a carried leaf the coverage exempts from needing
    one, which is listed under ``carried`` like the others and again under ``exempted`` (the key
    is there only then). An exempted leaf that an author writes is not listed, as before: its
    exemption is the coverage's own finding. None when there is none of any kind.

    A capability is carried by its host before the review, or by the job itself at the end of its
    freeze, with the capabilities it leaves out (settle_untested, once; ``settled``: the job's
    record of that, untested.read). What a capture after that still finds without a valid test is
    rewritten, as it always was, and that is said loudly: in an event at the seal (_say_untested)
    and in the delivery's result. A capability the job kept in part (a file of it is also a file of
    a capability an author writes, and stays that capability's) is listed as carried.

    Beside the two lists, where there is something to say: ``dropped``, the capabilities that are
    not in this edition because they cannot be verified here (left out by the host before the
    review: the plan's dropped_capabilities; or by the job); ``by_cause``, every capability that
    is carried or dropped for want of verification by the group of its reason (capabilities.GROUPS
    without chosen); ``carried_in_freeze``, ``dropped_in_freeze`` and ``needed_by_kept`` for what
    the job settled (``needed_by_kept``: something that stays needs it; ``undecided`` with
    ``undecided_checks``: nothing was found that needs it, and that many checks that stay say
    nothing of what they need, so it is kept undecided); and ``advice`` when the test environment
    is a cause (ADVICE: repair it and run again; STOPPED_ADVICE where a check was only stopped)."""
    from ..capabilities import GROUPS, carried_for_scope, dropped_report, reason_group, untested_policy, wholly_carried
    kept = set(plan["selection"]["kept"])
    coverage = baseline.get("leaf_coverage") or {}
    whole = wholly_carried(plan)  # every file of it that holds anything is carried
    # An exemption settles whether a strict job is stopped for a leaf, never what is said of it. A carried
    # leaf the coverage exempts (its owner's coverage_exemptions, as a strict job that carries for want of a
    # test must name it; a graph contract's internal capability) has no valid test either, and was in neither
    # list: such a delivery said nothing of a capability that nothing verifies. It is carried, and marked.
    # Not one kept because the selected scope needs it (capabilities.carried_for_scope): no test is designed for it
    # by its definition, and the result names it under carried_files.for_scope, not as one without a valid test.
    scoped = carried_for_scope(plan)
    exempted = (set(coverage.get("exempted") or []) & whole & kept) - scoped
    untested = sorted((((set(coverage.get("missing") or []) | set(plan.get("unverified_capabilities") or [])) & kept)
                       | exempted) - scoped)
    kept_now, left_out = (settled or {}).get("carried") or [], (settled or {}).get("dropped") or []
    partly = {entry["capability"] for entry in kept_now if entry.get("shared")}
    before = dropped_report(plan)
    dropped = sorted({entry["capability"] for entry in (*before, *left_out)})
    # Also where the last capture leaves nothing without a valid test: what the job kept at its freeze is said
    # (a capability kept in part can come out of that capture with a valid test, and the result said nothing).
    if not untested and not dropped and not kept_now:
        return None
    carried = [name for name in untested if name in whole or name in partly]
    # Why each is carried or dropped: the manifest's declaration (a host's, or the job's own for what it kept
    # whole), the job's record for what it kept in part, and the two lists of what is left out.
    reasons = {entry["capability"]: (entry["reason"], entry.get("cause"))
               for entry in (*(plan["manifest"].get("carried_capabilities") or ()), *kept_now, *before, *left_out)}
    groups = {name: reason_group(*reasons[name]) for name in (*carried, *dropped) if name in reasons}
    by_cause = {group: sorted(name for name, found in groups.items() if found == group)
                for group in GROUPS if group != "chosen" and group in groups.values()}
    needed = sorted(entry["capability"] for entry in kept_now if entry["reason"] == "needed_by_kept"
                    and not entry.get("undecided"))
    unread = sorted(entry["capability"] for entry in kept_now if entry.get("undecided"))
    # The advice by what is to be done: repair the environment, or only run again (a check that was stopped).
    stopped = {name for name in by_cause.get("environment", ()) if STOPPED in reasons[name]}
    advice = [*([ADVICE] if set(by_cause.get("environment", ())) - stopped else []), *([STOPPED_ADVICE] if stopped else [])]
    return {"policy": untested_policy(plan["manifest"]), "carried": carried,
            "rewritten": [name for name in untested if name not in carried],
            **({"exempted": sorted(exempted)} if exempted else {}),
            **({"dropped": dropped} if dropped else {}),
            **({"by_cause": by_cause} if by_cause else {}),
            **({"carried_in_freeze": sorted(entry["capability"] for entry in kept_now)} if kept_now else {}),
            **({"dropped_in_freeze": sorted(entry["capability"] for entry in left_out)} if left_out else {}),
            **({"needed_by_kept": needed} if needed else {}),
            # Kept because a check that stays says nothing of what it needs (how many such checks): nothing
            # was found that needs them, and nothing could be read. Apart from ``needed_by_kept``.
            **({"undecided": unread, "undecided_checks": len((settled or {}).get("undecided_checks") or ())}
               if unread else {}),
            **({"advice": " ".join(sentence + "." for sentence in advice)} if advice else {})}


def weakly_tested_capabilities(plan, baseline):
    """The selected capabilities whose every valid test is one by the weaker knockout: the
    capability's code is what the original's preparation built, its checks fail in an export
    that is not lent the built product, and no knockout of a function shows that a check would
    notice a wrong result (the baseline's leaf coverage, ``validated_by_withheld_product``;
    leaf_test_validity.WITHHELD). Sorted; [] where there is none, and for a baseline that says
    nothing of it. Such a capability counts as tested (it is none of untested_capabilities, and
    no test is designed for it), so who decides by the job's record has to be told apart: in an
    event at the seal (_say_weakly_tested) and in the delivery's result."""
    listed = (baseline.get("leaf_coverage") or {}).get("validated_by_withheld_product")
    kept = set(plan["selection"]["kept"])
    return sorted(name for name in listed if isinstance(name, str) and name in kept) if isinstance(listed, list) else []


def _say_weakly_tested(ctx, plan, baseline):
    """One event when selected capabilities end the freeze with no other valid test than one by
    the weaker knockout (weakly_tested_capabilities), with the first capability ids (_some).
    Before, only the baseline's own record said it (a warning of its leaf coverage), which no
    event, page or delivery read: an author rewrote such a capability and it was accepted like
    one whose tests were shown to watch its functions."""
    found = weakly_tested_capabilities(plan, baseline)
    if not found:
        return
    one = len(found) == 1
    ex._event(ctx.job_dir, "baseline",
              str(len(found)) + (" selected capability has" if one else " selected capabilities have")
              + " no other valid test than one by the weaker knockout (" + _some(found) + "): "
              + ("its" if one else "their") + " code is what the original's preparation built, and "
              + ("its" if one else "their") + " checks fail when that built product is withheld. That shows that the "
              "checks need the product, not that they would notice a wrong result of it: no function of "
              + ("it" if one else "them") + " could be knocked out. An author rewrites "
              + ("it" if one else "them") + " all the same, and the delivery lists "
              + ("it" if one else "them") + " under validated_by_withheld_product.",
              event_codes=["capabilities_validated_by_withheld_product"])


def _say_untested(ctx, plan, baseline):
    """One event when selected capabilities end the freeze without a valid test
    (untested_capabilities): how many are carried unchanged and how many are rewritten all the
    same, each with the first capability ids (_some). In one job 6 of 8 capabilities had no
    valid test and all 8 were rewritten, 70.8% of the job's time, and the record said so only as
    a gap of the delivery. A job settles once, before this seal, what it cannot verify here
    (settle_untested): where the owner's policy is not to rewrite, the event says why these are
    rewritten all the same. What the job left out is said by its own event, not here."""
    from .. import untested
    found = untested_capabilities(plan, baseline, untested.read(ctx.job_dir))
    if not found or not (found["carried"] or found["rewritten"]):
        return
    carried, rewritten = found["carried"], found["rewritten"]

    def some(names):
        return str(len(names)) + (" selected capability" if len(names) == 1 else " selected capabilities")
    said = []
    if rewritten:
        said.append(some(rewritten) + " without a valid test " + ("is" if len(rewritten) == 1 else "are")
                    + " rewritten all the same (" + _some(rewritten) + "): no check of this job fails when what an "
                    "author writes for " + ("it" if len(rewritten) == 1 else "them") + " is wrong, and the delivery "
                    "lists " + ("it" if len(rewritten) == 1 else "them") + " as rewritten without a valid test. "
                    + ("The manifest asks for that (untested_capabilities: rewrite)." if found["policy"] == "rewrite" else
                       "The owner's policy for such a capability is " + found["policy"] + ", which a job applies "
                       "once, before its seal, to what is settled by then. " + ("This one was" if len(rewritten) == 1
                                                                                 else "These were")
                       + " not: a test of it only awaits a knockout that the baseline's time ran out before, every "
                       "file of it is also a file of a capability an author writes, or the capture after the job "
                       "settled found it. A next run settles it; to keep it now, name its paths under carry=."))
    if carried:
        exempted = found.get("exempted") or []
        said.append(some(carried) + " without a valid test " + ("is" if len(carried) == 1 else "are")
                    + " carried unchanged (" + _some(carried) + "): no author writes "
                    + ("it" if len(carried) == 1 else "them") + ", and the delivery lists "
                    + ("it" if len(carried) == 1 else "them") + " as carried, not verified by a valid test."
                    + (" " + str(len(exempted)) + " of them " + ("is" if len(exempted) == 1 else "are")
                       + " exempted from needing a valid test (" + _some(exempted) + "): that keeps a strict policy "
                       "from stopping the job, and changes nothing of what is listed." if exempted else ""))
    ex._event(ctx.job_dir, "baseline", " ".join(said),
              event_codes=[code for code, names in (("untested_capabilities_rewritten", rewritten),
                                                    ("untested_capabilities_carried", carried)) if names])


# What computing the caps may raise on records it cannot read whole or on a bug in reading them (_seal_caps): never a
# stop, which a worker's signal raises wherever its main thread is (execution.JobStopped, and the RuntimeError of a
# watchdog that could not track the job's processes) and which must end the call as it ends any other.
UNCOMPUTED = (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError)


def _seal_caps(ctx, plan, readiness, baseline, problems):
    """A controller job's seal's caps, as its result carries them: {"caps": acceptance.seal_caps}. They are
    computed once the checkpoint is sealed, so what goes wrong while they are (a record of the original
    checks or the original baseline's that cannot be read, a bug: UNCOMPUTED) seals nothing less: the result
    says the caps could not be computed, and why, with null caps and their ``caps_reason`` (the owner's
    decision 69; the error's kind alone: its words may name a check or a path). The contract stays sealed,
    and every round's context still says where the job stands against delivery (its acceptance summary).
    A stop that arrives meanwhile ends the call as a stop, as after any other checkpoint."""
    from .. import original_checks
    from .acceptance import coverage_observation, seal_caps
    try:
        return {"caps": seal_caps(ctx.config, plan, coverage=coverage_observation(plan, readiness), baseline=baseline,
                                  problems=problems, original=original_checks.load(ctx.job_dir, plan))}
    except UNCOMPUTED as error:
        # Said in the result alone (the journal keeps it): an event could itself be refused here (a cancellation).
        return {"caps": None, "caps_reason": "The delivery-status caps could not be computed (" + type(error).__name__
                + "); the contract is sealed all the same, and each round's acceptance says where the job stands "
                  "against delivery"}
