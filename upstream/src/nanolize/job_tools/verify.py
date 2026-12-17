# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify: the owner's delivery checks, the behavior comparison, installation and performance.

The evidence tools are observations (see _observe). Each needs only the job's sealed
workspace, so they run in any order, as often as the caller likes and before the first
candidate (the worktree is then the unchanged original and the binding names no candidate);
and none runs on a candidate that lost what the owner's preparation recipes had left beside
its source until it is prepared again (_unprepared).
Each call keeps what it saw as one artifact bound to the worktree it ran on and seals it in
the job's checkpoint; no call replaces an earlier observation, and none decides anything.
A failing check is a result; a worktree or binding (check environment) that changed under the
observation is an error, and nothing of that call is kept. The run page's records in
``attempts/<n>/`` (n is the current candidate's attempt, 0 before the first) show the newest
observation of each kind.

A fixed job keeps plugin's records (job_tools.pipeline): its delivery checks are run by plugin's
kernel, worded and recorded as plugin's, its comparison keeps the screen as it compared and the
report the decision reads, and each record is also the job's own copy, whose digests the adopted decision checks
(decide.adopt). Which steps run on a candidate, and in which order, is the fixed strategy's.

compare_performance is the one evidence tool only some jobs have: those whose owner turned
performance acceptance on (performance.enabled). It measures a behavior-accepted candidate against
the original on the frozen benchmarks; what a job makes of its record is performance_evidence.
The count files of such a job are count checks of its contract (capabilities.count_checks): the
behavior comparison runs them and keeps them apart, and compare_performance reads them from it.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy

from .. import execution as ex
from .. import performance, performance_commands, performance_evidence, records
from .. import rewrite_stages as stages
from ..check_executor import EXCLUDED, NOT_RUN_HERE
from ..rewrite_policy import size_target_allows_delivery
from . import Refused, builds, freeze, layout, ledger, pipeline, tool


def _hashes(*paths):
    return {str(path): digest for path, digest in ex._file_hashes(paths).items()}


# Observations of the job's sealed worktree.

LISTED = 100  # the check ids one result lists; the artifact keeps every row
CHECK_NAMES = {"type": ["array", "null"], "items": {"type": "string", "maxLength": 100}, "minItems": 1,
               "maxItems": 1000, "uniqueItems": True}
TIMING_LIMITS = ["Durations describe these runs only: compare the same workload on the same machine, more than "
                 "once, before claiming that performance is preserved."]


def _workspace(state):
    """An observation needs the job's sealed workspace: no candidate, no earlier step, and it may
    be repeated. Sealed, because before seal_contract the contract may still change (designed
    tests) and no tree is sealed to bind what was observed to. And, where the owner configured
    preparation recipes, a candidate that holds what they leave beside its source (_unprepared)."""
    if not state.checkpoint:
        return "The job has no sealed workspace to observe yet"
    return _unprepared(state)


def _unprepared(state):
    """Why nothing may observe the candidate now, or None: its preparation is due
    (freeze.preparation_due). A save took out what the owner's preparation recipes had left beside
    the source (a built extension, a copied binary, a link to a directory, a directory a recipe
    made) and no preparation has run since, or the one that ran did not pass and is made once
    more, or did not end with every recipe. Every check that needs what is missing would fail for it, and the record would read as
    the code's: an author would be asked to repair what no code can. So run_checks,
    compare_behavior, check_installation, compare_performance and run_benchmark refuse until
    prepare_environment(target=candidate) has run, whoever calls them. A job never waits for that
    by itself: the preparation is its mainline's next step, before any of these
    (strategies.advice._prepares), also between two calls of a controller's batch. The reason
    counts what is missing and names no path: a controller's agent reads it."""
    due = freeze.preparation_due(state)
    if due is None:
        return None
    lacks = ("The candidate's worktree lacks " + str(len(due["missing"])) + " of the files, links and directories "
             "the owner's preparation recipes leave beside its source (a save writes a candidate's files anew and "
             "removes them), and a check that needs one would fail for that and not for the code. "
             if due["missing"] else "")
    unfinished = ("The candidate's last preparation did not end with every recipe (its worker was stopped inside "
                  "it, or it was made with some of the recipes while one was due), so what the recipes leave may be "
                  "half made. " if due.get("unfinished") else "")
    failed = ("The candidate's preparation did not pass, and the job makes it once more before anything observes "
              "this candidate: what a check finds after a recipe that failed may be the recipe's doing and not "
              "the code's. " if due["failed"] else "")
    changed = ("The candidate holds other files than its last preparation ran on (a save since), so what the "
               "owner's recipes built there is of other code, and a check that runs it would say nothing of this "
               "candidate's. " if due.get("changed") else "")
    return (lacks + changed + unfinished + failed + "Run prepare_environment with target candidate first (the job's mainline takes that "
            "step by itself before it observes a new candidate)")


def _not_built(ctx):
    """What the job says of a candidate whose preparation did not pass to the comparison that
    follows, or None: verification.CANDIDATE_NOT_BUILT or verification.PREPARATION_LIMIT
    (freeze.not_built says when, and which).

    A candidate that does not build is a wrong candidate, not an unmeasured one: no check of it
    runs, every retained check has failed for that reason and the comparison is regressed,
    whatever path the program of a check has, whichever way its command starts it (as its first
    word, or through a shell) and whatever an earlier build left where a check would find it. The
    worktree still holds what was built from other code (the original's, where it was the
    freeze's, or the candidate's before), or, after a build that takes its products away,
    nothing. Before, a check that ran such a program passed, the comparison read checks_passed
    and only the delivery carried a gap; where the failed build left no program, a check that
    started it by its first word ended the job ("frozen inputs changed"), and the same command
    behind a shell regressed and was repaired.

    One exception: a preparation that was ended for a limit (its time, its memory) or could not be
    started says nothing of the candidate. Its comparison runs no check either, and is
    unverified: a gap, never a regression.

    No directory is listed and no process is started for the answer: it is read from the job's
    own records of its preparations."""
    from .. import verification
    found = freeze.not_built(ctx.state)
    if found is None:
        return None
    return verification.CANDIDATE_NOT_BUILT if found["ended"] == "failed" else verification.PREPARATION_LIMIT


def _comparable(state):
    """compare_behavior's requirement: the sealed workspace (_workspace) and, in a controller job, a
    contract in force that owes no freeze step (contract.pending: its original baseline), so the
    comparison is made with what that contract froze."""
    problem = _workspace(state)
    if problem or not ledger.enabled(state.config):
        return problem
    from . import contract
    owed = [step["step"] for step in contract.pending(state)]
    return ("The contract in force still needs " + " and then ".join(owed) + " before a comparison (contract.refreeze "
            "lists it)") if owed else None


def _number(state):
    """The current candidate's attempt number, 0 before the first candidate. Plugin's stages keep the
    records the run page reads in ``attempts/<number>``."""
    candidate = ledger.candidate(state)
    return int(candidate.rsplit("-", 1)[1]) if candidate else 0


def _records(ctx):
    return ctx.job_dir / "attempts" / str(_number(ctx.state))


def seal(ctx):
    """Seal the artifacts this call saved in the job's checkpoint: the committed record is committed
    again with their digests among its sealed evidence and is otherwise unchanged (so nothing else
    is sealed again), in the three steps of execution._checkpoint. Recovery then refuses a job
    whose observation changed, and a resumed job verifies nothing again: the journal still names
    the artifact under the binding it was observed on."""
    record = ex._committed_checkpoint(ctx.job_dir)[0]
    saved = [ctx.job_dir / ledger.ROOT / (item["id"] + ".json") for item in ctx.saved]
    record["artifact_hashes"] = {**record["artifact_hashes"], **ex._file_hashes(saved)}
    name = str(record["attempt"]) + "-" + record["phase"] + ".json"
    ex._save(ctx.job_dir / "checkpoints" / name, record)
    ex._save(ctx.job_dir / "checkpoint-seal.json", {"sha256": records.digest(record), "record": name})
    ex._save(ctx.job_dir / "checkpoint.json", record)


def _observe(ctx, step, kind, look):
    """Run ``look()`` on the job's worktree and keep the record it returns as one sealed artifact
    of ``kind``; returns (the record, the artifact's id).

    The record is evidence for the binding the call's journal line gets only when it was made on
    exactly that: the worktree is the checkpoint's sealed tree, a clean commit, before anything
    runs, plugin's candidate protection holds afterwards (files a check added are removed, any
    other change to the tree is refused) and the binding (above all the check environment) is the
    one the call started with. Anything else raises and keeps nothing."""
    tree = ctx.checkpoint["candidate_tree"]
    if not tree["tracked_clean"]:  # a commit is what deliver ships
        raise ex.CheckpointInvalid("The job's sealed worktree differs from its commit; it is no candidate to observe")
    if ex._candidate_tree(ctx.worktree) != tree:
        raise RuntimeError("The job's worktree is not its sealed candidate; resume the job to return to it")
    bound = ledger.binding(ctx.state)
    # Everything observed on this candidate is of one side: its comparison, the owner's delivery checks, the
    # installation checks and its arm of a measurement find one directory where a cache directory is declared,
    # this commit's, and nothing of the original's or of another candidate's (check_sandbox.sided).
    from .. import check_sandbox
    with check_sandbox.sided("candidate", key=tree["head"]):
        record = look()
    ex._keep_candidate(ctx.config, ctx.checkpoint, tree, _records(ctx), step)
    if ledger.binding(ctx.state) != bound:
        raise RuntimeError("The job's binding (its check environment, contract or revisions) changed during " + step
                           + "; what ran is not evidence")
    ctx.save(kind, record)
    seal(ctx)
    return record, ctx.saved[-1]["id"]


def _pipeline_records(ctx, name, record):
    """Save a fixed job's record of the current candidate where plugin's pipeline keeps it: in the
    attempt's records, which the run page reads, and as the job's own copy; returns the digests
    of both, which the adopted decision checks are unchanged (decide.adopt)."""
    paths = (ctx.job_dir / name, _records(ctx) / name)
    for path in paths:
        ex._save(path, record)
    return _hashes(*paths)


def _run(ctx, check_names, step, message, stop=False):
    """Run the checks ``check_names`` name (every one without names) as they are, all of them
    whatever fails, and keep the run as a ``checks`` artifact. Returns the tool's result and each
    check's duration by id. With ``stop`` (the fixed pipeline's way) the run ends at the first
    delivery check that does not pass: the checks after it do not run, the record names it
    (``stopped_at``) and its ``all_passed`` is false.

    A caller names checks by the ids it is shown, never by their names: check-N is the contract's
    N-th behavior check (only a retained one runs) and candidate-check-N the owner's N-th delivery
    check. The artifact keeps the two apart, as rows of the checks' own results: ``results`` for
    the delivery checks (what plugin's candidate-checks record holds) and ``behavior`` for the
    behavior checks, which a run without the original cannot compare. Its ``all_passed`` is
    plugin's: whether every delivery check the owner configured passed, and None when this run
    left one out, since nothing is known of a check that did not run. A delivery check the owner
    excluded because it cannot be executed here (check_executor.EXCLUDED) runs in no run: it does
    not stop one, and ``all_passed`` is of the others. Acceptance lists it as not run (a gap), and
    a fixed job's delivery is no success without it (deliver._excluded_checks). So it is with a
    delivery check whose batch got no GPU on a compute node (check_executor.NO_GPU: the
    scheduler refused the request or did not start it in time): it did not run, the run goes on,
    and the delivery lists it as not run for that reason (deliver._no_gpu_checks)."""
    config, plan = ctx.config, ctx.read("plan.json")
    scope = ex.scoped._partition(plan)
    behavior = {"check-" + str(index): ex.checks_api.with_case_report(check)
                for index, check in enumerate(ex.scoped._all_checks(plan), 1) if scope[check["name"]] == "retained"}
    owner, paths = config.get("candidate_checks") or [], ctx.paths()
    verified = ex._progress(config).get("verified_attempt")  # a fixed job's: the feedback that led to this candidate
    if verified:
        paths["feedback_path"] = str(ctx.job_dir / "attempts" / str(verified) / "feedback.json")
    # Each with the asset and cache directories the manifest declares, where it names none itself, as the
    # behavior checks beside it carry them (scoped.with_directories).
    delivery = {"candidate-check-" + str(index): ex.scoped.with_directories(plan["manifest"], check)
                for index, check in enumerate(
                    ex.checks_api._checks(ex._replace(copy.deepcopy(owner), paths)) if owner else [], 1)}
    known = {**behavior, **delivery}
    unknown = [name for name in check_names or [] if name not in known]
    if unknown:
        raise Refused("Not a check this job runs: " + ", ".join(unknown[:5]) + " (name the contract's retained behavior "
                      "checks check-N and the owner's delivery checks candidate-check-N)")
    chosen = [name for name in known if check_names is None or name in check_names]
    fixed = pipeline(config)  # plugin's event names the attempt
    ex._event(ctx.job_dir, "candidate_checks", message, **({"attempt": _number(ctx.state)} if fixed else {}))
    rows = {}

    # A fixed job's run of every delivery check, stopping at the first failure, is plugin's kernel, which
    # keeps the job's own record of them.
    plugins = fixed and stop and chosen == list(delivery)

    def passed(name):  # a delivery check that did not run for where the checks run does not count against the others
        return rows[name]["status"] == "passed" or rows[name].get("reason") in NOT_RUN_HERE

    def look():
        stopped = None
        if plugins:
            ex._checks_phase(ctx.worktree, owner, paths, ctx.job_dir / "candidate-checks.json", on_node=True,
                             manifest=plan["manifest"])
            rows.update(zip(chosen, ex._read(ctx.job_dir / "candidate-checks.json")["results"]))
            stopped = next((name for name in rows if not passed(name)), None)
        if not plugins:
            # One batch where the job's checks run (a compute node, or here), in order.
            ran = ex.checks_api.run_each(ctx.worktree, [known[name] for name in chosen],
                                         [index for index, name in enumerate(chosen) if name in delivery] if stop else None)
            rows.update(zip(chosen, ran))
            if stop:
                stopped = next((name for name in chosen if name in rows and name in delivery and not passed(name)), None)
        statuses = {row["status"] for row in rows.values()}
        return {"results": [rows[name] for name in chosen if name in rows and name in delivery],
                "behavior": [rows[name] for name in chosen if name in rows and name in behavior],
                "all_passed": False if stopped else (all(passed(name) for name in delivery)
                                                     if all(name in rows for name in delivery) else None),
                "scope": "full" if len(chosen) == len(known) else "targeted",
                "status": ("not_run" if not rows else "passed" if statuses == {"passed"}
                           else "failed" if "failed" in statuses else "inconclusive"),
                **({"stopped_at": stopped} if stopped else {})}
    record, artifact = _observe(ctx, step, "checks", look)
    evidence = {}
    if fixed:  # plugin's record of the owner's delivery checks
        evidence = _pipeline_records(ctx, "candidate-checks.json",
                                     {"results": record["results"], "all_passed": record["all_passed"]})
    elif record["all_passed"] is not None:  # what the run page shows of the delivery checks
        ex._save(_records(ctx) / "candidate-checks.json", record)
    missed = [{"id": name, "status": row["status"], "exit_code": row["exit_code"]}
              for name, row in rows.items() if row["status"] != "passed"]
    return ({"outcome": record["status"], "scope": record["scope"], "artifact": artifact, "checks": len(rows),
             "passed": len(rows) - len(missed), "not_passed": missed[:LISTED], "not_passed_total": len(missed),
             **({"stopped_at": record["stopped_at"]} if "stopped_at" in record else {}),
             **({"evidence": evidence} if fixed else {})},
            {name: row.get("duration_seconds") for name, row in rows.items()})


@tool("run_checks", "verify", "Run checks on the current worktree as they are (no comparison with the original): "
      "in a controller job without check_names the owner's delivery checks (not_run with reason not_configured when "
      "the owner configured none), in a fixed job every retained behavior check and delivery check. check_names runs "
      "only those: check-N ids of the contract's retained behavior checks and candidate-check-N ids of the owner's "
      "delivery checks, never check names. Every one runs, whatever fails, unless stop_at_first_failure ends the run "
      "at the first delivery check that does not pass. timing adds how long each check took.",
      params={"check_names": {**CHECK_NAMES, "minItems": 0}, "stop_at_first_failure": {"type": "boolean",
                                                                                        "default": False},
              "timing": {"type": "boolean", "default": False,
                         "description": "Also return each check's duration in seconds (seconds, by id), an observation "
                                        "of this run, never a claim about performance."}},
      requires=_workspace, effects="execute_checks write_evidence")
def observe_checks(ctx, check_names=None, stop_at_first_failure=False, timing=False):
    controller = ledger.enabled(ctx.config)
    message = "Running the retained behavior checks and the owner's delivery checks."
    if controller and check_names is None:
        # A controller job's comparison runs the behavior checks; what run_checks adds is the owner's delivery
        # checks (plan section 7, change 6). A run of all of them is the evidence acceptance reads (ledger.current).
        owner = ctx.config.get("candidate_checks") or []
        if not owner:
            return {"outcome": "not_run", "reason": "not_configured", "checks": 0}
        check_names = ["candidate-check-" + str(index) for index in range(1, len(owner) + 1)]
        message = "Running the owner's delivery checks."
    if pipeline(ctx.config):  # a fixed job runs the owner's delivery checks alone, as plugin's pipeline words it
        message = "Running additional owner-configured delivery checks."
    result, seconds = _run(ctx, check_names, "candidate checks", message, stop=stop_at_first_failure)
    if controller and result["outcome"] == "not_run":
        result["reason"] = "no_target"  # check_names named none
    return {**result, **({"seconds": seconds, "limitations": list(TIMING_LIMITS)} if timing else {})}


@contextmanager
def _counting(ctx):
    """Say how far the comparison's checks are while they run, in the job's public record and never in an
    event (freeze._telling: ``step_progress``, taken out when the step ends): ``checks`` holds how many
    checks the batch has (``total``), how many have their result (``done``), how many may run beside each
    other now (``at_once``: the checks the baseline marked as safe run in private copies, as many at once
    as the job's check workers; every other check runs in the tree, one at a time) and, for a batch a
    compute node runs, ``place``: of such a batch only its start is known here
    (verification.PROGRESS). Counts and an enum, as the knockouts of a capture report theirs."""
    from .. import verification
    with freeze._telling(ctx, "compare_behavior", stage="checks") as report:
        token = verification.PROGRESS.set(lambda **counts: report(checks=counts))
        try:
            yield
        finally:
            verification.PROGRESS.reset(token)


def _retained(plan, check_names):
    """The manifest names of the retained behavior checks ``check_names`` name by their check-N ids.
    A count check of the plan (capabilities.count_checks) may be named the same way: a targeted
    comparison then runs it with the behavior checks it names."""
    checks = plan["manifest"]["checks"]
    retained = {check["name"] for scope in ("retained", ex.scoped.COUNT) for check in plan["checks"].get(scope, [])}
    ids = {"check-" + str(index): check["name"] for index, check in enumerate(checks, 1) if check["name"] in retained}
    unknown = [name for name in check_names if name not in ids]
    if unknown:
        raise Refused("Not a retained behavior check of the contract: " + ", ".join(unknown[:5])
                      + " (name checks by their check-N ids, as behavior_obligations and the issue handoff do)")
    return [ids[name] for name in ids if name in check_names]


def _cleared(plan, report):
    """Whether ``report`` is a screen (a targeted comparison) that found nothing to repair: plugin's
    pipeline then compares every retained check on the same commit."""
    found = ex.classify_verification_failures(plan, report)
    return report.get("verification_scope") == "targeted" and not found["repairable"] and not found["unsafe"]


@tool("compare_behavior", "verify", "Compare the current worktree with the frozen original baseline, once: every "
      "retained check, or only those check_names names by their check-N ids of the contract (never check names). "
      "A comparison that leaves a retained check out is targeted and is never acceptance. Blocked while the contract "
      "in force still owes a freeze step (its baseline). A controller job's result also names the "
      "checks it left unverified, by why, the capabilities a full comparison under the complete contract left "
      "unverified when nothing else keeps it from passing, with their causes (no_valid_test, no_criterion and "
      "no_case_on_original are settled once the contract is sealed: no later comparison changes them), and the size "
      "it measured, and cleared says a targeted comparison found "
      "nothing to repair and nothing unsafe: its outcome is never checks_passed, as the checks it left out are "
      "unverified (it is unverified, or regressed where one of its named checks gave no verdict on the candidate). "
      "In a job with performance acceptance the comparison also runs the count checks, which are no behavior "
      "checks and fail no comparison (one that leaves a count check out is targeted all the same): count_checks "
      "says how many there are, which failed on this code (failed, by check-N id, and failed_capabilities, the "
      "capabilities those are of) and how many this comparison "
      "did not establish (not_established: it left them out, their run decided nothing, or the original itself did "
      "not pass them). A repair "
      "of behavior is told a failed one by itself, beside its failed checks, when its request names that check's "
      "capability (every one when it names none); one of a capability the request does not name waits for the "
      "performance repair. On a candidate whose behavior is "
      "accepted they are repaired after compare_performance, as the perf-N findings of its record. "
      "On a candidate whose preparation did not pass, no check runs and not_built says why: candidate_not_built "
      "(its recipes failed by their own exit, or changed its source, where they passed on the original: the "
      "candidate does not build, so every retained check has failed, the outcome is regressed, and a repair is "
      "told where the build failed) or candidate_preparation_limit_reached (a recipe was ended for a limit or "
      "could not be started: nothing is known of the candidate, and the outcome is unverified). A check that "
      "starts a program the recipes build has failed for candidate_not_built as well where the candidate's "
      "preparation passed and left no such program.",
      params={"check_names": CHECK_NAMES}, requires=_comparable, effects="execute_checks write_evidence")
def observe_behavior(ctx, check_names=None):
    plan, fixed = ctx.read("plan.json"), pipeline(ctx.config)
    names = None if check_names is None else _retained(plan, check_names)
    previous = ledger.latest(ctx.state, "verification")[1] if fixed and names is None else None
    ex._event(ctx.job_dir, "verifying", "Targeted repair checks cleared; running all retained checks on this commit."
              if previous is not None and _cleared(plan, previous) else
              "Comparing this candidate with the original frozen checks and source budget.")
    screen, used = {}, {}
    unbuilt = _not_built(ctx)

    def look():
        # The original baseline the original's state supports now (none: the call is blocked),
        # guarded for the length of the comparison (see freeze.original_baseline).
        # What the job's scope baseline found failing on the original without the removed capabilities (only a
        # job that froze such failures has any): a check that fails here only as it fails there is not held
        # against the candidate (repair_policy.SCOPE_FAILURE), so no author is ever asked to repair it.
        from ..scope_baseline import failures
        scope = failures(ctx.job_dir)
        with freeze.original_baseline(ctx) as baseline, _counting(ctx):
            report = ex.scoped.verify_capability_scope(ctx.worktree, baseline["baseline_path"], allow_execution=True,
                                                       **({} if names is None else {"_check_names": names}),
                                                       # The job's two words of its own tree: that its recipes build
                                                       # it (builds), and that this candidate's did not (_not_built).
                                                       **({"_built": True} if builds(ctx.config) else {}),
                                                       **({"_not_built": unbuilt} if unbuilt else {}),
                                                       **({"_scope_failures": scope} if scope else {}))
        used["baseline"] = baseline["artifact"]
        # Held to the bound a comparison is read with before anything keeps it: the ledger's artifact, the
        # attempt's record and a fixed job's copies are this one record, and each must be readable again.
        ex.checks_api.keep_comparison_readable(report)
        screen.update(report)  # plugin's record of a screen, as it compared
        boundary = ctx.read("rewrite-state.json")
        report["rewrite_evidence"] = {key: value for key, value in boundary.items() if key != "protected_files"}
        return report
    report, artifact = _observe(ctx, "verification", "verification", look)
    scope, evidence = report.get("verification_scope", "full"), {}
    if not fixed:
        ex._save(_records(ctx) / ("verification.json" if scope == "full" else "targeted-verification.json"), report)
    else:
        # Plugin's records: the screen as it compared, and the comparison its decision reads (a full one,
        # or a screen that found something to repair) in the attempt's records and as the job's copy.
        if scope != "full":
            ex._save(_records(ctx) / "targeted-verification.json", screen)
        if scope == "full" or not _cleared(plan, report):
            evidence = _pipeline_records(ctx, "verification.json", report)
    found = ex.classify_verification_failures(plan, report)
    failed = [check["id"] for check in found["failed_checks"]]
    return {"outcome": report.get("status"), "scope": scope, "artifact": artifact, "baseline": used["baseline"],
            # Only where the candidate's preparation did not pass and no check ran for it (_not_built): why.
            **({"not_built": unbuilt} if unbuilt else {}),
            "failures": ex._failure_count(ex._unresolved_failures(plan, report)), "unsafe": found["unsafe"],
            "failed_checks": failed[:LISTED], "failed_checks_total": len(failed),
            "failed_capabilities": found["failed_capabilities"], "unverified_checks": len(found["unverified_checks"]),
            # Whether a screen cleared (_cleared), for either job: it never ends checks_passed (decision 40). What a
            # controller reads beside: the checks it left unverified and why, and the size it measured (no measurement
            # of its own).
            "cleared": _cleared(plan, report),
            **({"evidence": evidence} if fixed else {"unverified": unverified(found), "size": measured_size(report),
                                                     **unverified_capabilities(report, _diagnostic(ctx)),
                                                     **count_checks(found)})}


def count_checks(found):
    """What a controller job's comparison says of the count checks it ran with the behavior checks
    (classify_verification_failures' count_checks; {} for a job whose contract has none): how many
    there are, by check-N id those that failed on the compared code (at most LISTED), the
    capabilities those are of (``failed_capabilities``, at most LISTED: what a repair's request
    names to be told their findings, performance_evidence.counted_feedback), and how many
    the comparison did not establish (it left them out, their run decided nothing, or the original
    itself did not pass them). They are no behavior checks: none of them is a failed check, an
    unverified one or a failure of the comparison."""
    listed = found.get("count_checks") or []
    missed = [item for item in listed if item["status"] == "failed"]
    return {"count_checks": {"total": len(listed), "failed": [item["id"] for item in missed][:LISTED],
                             "failed_total": len(missed),
                             "failed_capabilities": sorted({name for item in missed for name in item["capabilities"]})[:LISTED],
                             "not_established": sum(item["status"] == "not_established" for item in listed)}} \
        if listed else {}


def unverified(found):
    """The retained checks a comparison left unverified (classify_verification_failures' unverified_checks),
    by why: missing_result, original_baseline_not_passed, verification_timed_out and the other reasons the
    repair policy gives, each with at most LISTED check-N aliases of the contract in force."""
    reasons = {}
    for item in found["unverified_checks"]:
        reasons.setdefault(item["reason"], []).append(item["id"])
    return {reason: ids[:LISTED] for reason, ids in sorted(reasons.items())}


def _diagnostic(ctx):
    """Whether the contract in force selects some of the requirements' checks (contract.whole)."""
    from . import contract
    return not contract.whole(freeze._contract(ctx.state)[0])


def unverified_capabilities(report, diagnostic=False):
    """What a full comparison that is unverified for nothing but capabilities it left unverified says of
    why (acceptance.capabilities_alone): those capabilities (at most LISTED, and how many; one that has
    a check and is unverified only for a capability it holds is left to that one) and the causes its obligation ledger
    gives (acceptance.obligation_causes: no_valid_test, no_criterion, no_case_on_original, or unverified
    for anything else). {} for any other comparison, and under a diagnostic contract (``diagnostic``):
    what a selection of the checks leaves unverified the complete contract may verify.

    Before, such a result read outcome unverified, 0 failures, 0 unverified checks and nothing else: a
    controller could not tell a comparison that no later one improves on from one worth repeating."""
    from . import acceptance
    if diagnostic or not acceptance.capabilities_alone(report):
        return {}
    uncovered = set((report.get("plan") or {}).get("unverified_capabilities") or ())  # no check covers these
    named = sorted(item["id"] for item in report.get("capability_results") or []
                   if isinstance(item, dict) and item.get("status") == "unverified" and isinstance(item.get("id"), str)
                   and (not item.get("blocked_by_children") or item["id"] in uncovered))
    return {"unverified_capabilities": named[:LISTED], "unverified_capabilities_total": len(named),
            "unverified_causes": acceptance.obligation_causes(report)}


def measured_size(report):
    """The size a comparison measured of the candidate (capability_verification's actual_size and
    budget_status), as a controller reads it: the total tokens, the size target, the original's total
    and the share retained, whether the measurement is complete and ``status``: met, unmet or unverified
    (an incomplete measurement). Numbers and flags only."""
    actual = report.get("actual_size") or {}
    numbers = {key: actual[key] for key in ("total_tokens", "target_tokens", "baseline_tokens", "retained_percent")
               if type(actual.get(key)) in (int, float)}
    return {**numbers, "complete": actual.get("complete") is True, "status": report.get("budget_status", "unverified")}


@tool("check_installation", "verify", "Build and check the current worktree in a fresh isolated Python environment "
      "with the owner's installation checks (not_configured without them).", requires=_workspace,
      effects="execute_checks create_environment write_evidence")
def observe_installation(ctx):
    def look():
        installation = ex._installation_phase(ctx.config, _number(ctx.state))
        # Installation builds from a private copy; changing that copy's inputs is as
        # untrustworthy as changing the candidate itself, and no rewrite can repair it.
        if installation.get("source_and_contract_unchanged") is False:
            raise RuntimeError("Installation checks changed source, tests, dependencies, resources or HEAD")
        return installation
    installation, artifact = _observe(ctx, "installation checks", "installation", look)
    # Not run: every step passed but those its owner excluded because they cannot be executed here, as a
    # controller job's result says (every not_run a controller reads carries its reason).
    skipped = installation.get("status") == "not_run" and ledger.enabled(ctx.config)
    return {"outcome": installation.get("status"), **ex._installation_summary(installation), "artifact": artifact,
            **({"reason": EXCLUDED} if skipped else {})}


def bound_acceptance(ctx, base=None):
    """What decides whether the current candidate is behavior-accepted, from the evidence bound to
    it, as (the comparison, whether the owner's delivery checks passed, the installation): what
    compare_performance reads. In a fixed job these are the candidate's own records in plugin's
    places (the comparison None while none is saved there); in a controller job the newest
    observations of the candidate's code (ledger.current, as acceptance reads
    them: also those made on another candidate with the same files, and only a full comparison and
    a run of every owner delivery check), where a kind that was never observed counts only when the
    owner configured nothing to observe. ``base`` (a controller job's alone): another saved
    candidate, for the same of its code (ledger.of_base), as a call that starts from it is judged."""
    config, state = ctx.config, ctx.state
    if pipeline(config):
        directory = _records(ctx)
        report, checks = directory / "verification.json", directory / "candidate-checks.json"
        return (ex._read_comparison(report) if report.is_file() else None,
                ex._read(checks)["all_passed"] if checks.is_file() else False,
                ex._load_installation(config, _number(state)))
    report, checks, installation = (ledger.of_base(state, kind, base)[1]
                                    for kind in ("verification", "checks", "installation"))
    return (report, checks["all_passed"] is True if checks else not config.get("candidate_checks"),
            installation or {"status": None if config.get("installation_checks") else "not_configured"})


def _original(ctx):
    """Where the commit that holds the job's benchmark files is: the original's own worktree, or (a
    fixed job's one worktree holds the candidate by now) that commit of the same repository."""
    return ctx.worktree if layout(ctx.config) == "shared" else freeze.original_root(ctx.job_dir, ctx.state.progress)


def _lent(ctx):
    """What the arms of a performance measurement are lent of the original's tree beside its commit:
    ``{"prepared": ...}``, the entries the original's preparation left beside the source as the
    job's sealed baseline recorded them (baseline_guard._prepared), where it recorded any; {} for
    a job without preparation recipes, and where the baseline's record cannot be read."""
    try:
        lent = ex._read(ctx.job_dir / "baseline-result.json").get("prepared")
    except (OSError, ValueError, AttributeError):
        lent = None
    return {"prepared": lent} if lent else {}


def _built_told(ctx, record):
    """``record`` (a comparison's, as performance.compare made it) with what an author may be told
    of a benchmark program that did not build on the candidate, on each benchmark that failed so
    (``build_told``: performance_commands.author_places of the benchmark's ``build``).

    The record's ``build`` keeps every place the compiler named, for the owner. What an author may
    read of them is decided here, where the job knows which files the candidate's author wrote
    (freeze._own_files: the record of the candidate that was measured, which is the job's current
    one): the places in those files with the bytes that were built, and how many more lie in the
    benchmark's own files. The evidence side passes that on and reads no state
    (performance_evidence._build_told). A record without such a benchmark is returned as it is.

    The same for the files that were taken out of the candidate's tree before a command claim's
    build, on each criterion that did not pass and keeps them (``removed_told``:
    performance_commands.author_removed of the benchmark): the ones among them that the
    candidate's author wrote, each with why it went (performance_evidence._removed_told)."""
    own = None
    for item in record.get("benchmarks") or []:
        if isinstance(item, dict) and item.get("reason") == "build_failed" and isinstance(item.get("build"), dict):
            own = freeze._own_files(ctx.state) if own is None else own
            item["build_told"] = performance_commands.author_places(item["build"], own)
        if isinstance(item, dict) and isinstance(item.get("removed_files"), list):
            own = freeze._own_files(ctx.state) if own is None else own
            item["removed_told"] = performance_commands.author_removed(item, own)
    return record


@tool("compare_performance", "verify", "Measure the current candidate against the original on the frozen "
      "performance benchmarks, both in one batch on one machine, once the evidence bound to it shows behavior "
      "acceptance (a full passing comparison, the owner's delivery checks and installation); otherwise records why "
      "not. The result names the failed benchmarks by perf-N id with their capability and how much slower they ran. "
      "A comparison that passed or failed stands for its code: called again it is returned (repeated) and "
      "nothing is measured, in a controller job also for a candidate saved again with the same files; an "
      "inconclusive one is made again. The count checks of the contract are not run here: what they showed is "
      "read from that full comparison, which ran them. In a job that measures what the project itself declares "
      "the result also lists the claims by id with how each ended (claims). A job whose manifest declares the "
      "project's own benchmark commands measures those too, both sides in turns (commands: each number with how it "
      "ended and how much worse the candidate is), and measures them alone for a candidate whose full comparison "
      "showed no failure and left gaps (behavior not_fully_verified; the designed benchmarks wait for the "
      "acceptance). Such a result is information: its outcome is inconclusive whatever the numbers showed, it is "
      "no acceptance and asks for no repair. A command whose program is built is built on both sides before it "
      "runs (builds: how each side's build ended). A criterion of it ends error with build_failed where the "
      "benchmark program did not build on the candidate, which nothing timed: that is the candidate's, and a "
      "performance repair is told the lines of its own files that the compiler named. One ends error with "
      "over_limit where the candidate's run was ended because its processes became too many or held too much "
      "memory. Only a job whose owner turned "
      "performance acceptance on, and whose project declares performance, has this tool (disabled for a job "
      "without it; not_declared, with nothing measured, where the project declares none: that is no gap).",
      requires=_workspace, effects="execute_checks write_evidence", available=performance.held)
def observe_performance(ctx):
    config, state = ctx.config, ctx.state
    if not performance.enabled(config):
        return {"outcome": "disabled"}  # the job has no performance acceptance: nothing is saved or sealed
    if performance.undeclared(config):
        # The project declares no performance, so there is nothing to hold a candidate to: no export, no
        # batch, no record. The job's result says so, and it is no gap (performance_evidence.missed).
        return {"outcome": performance.NOT_DECLARED}
    plan, fixed = ctx.read("plan.json"), pipeline(config)
    report, passed, installation = bound_acceptance(ctx)
    # Timing a candidate the next repair replaces says nothing of the one that will be delivered,
    # and the original has nothing to be compared with.
    behaves = report is not None and _number(state) > 0 and stages.checks_accepted(plan, report, passed, installation)
    accepted = behaves and size_target_allows_delivery(report)
    # A comparison that decided for this candidate (passed, or failed after the kernel confirmed it in
    # the same batch) stands for it: the call answers with that record and measures nothing. Times
    # vary from run to run, and a candidate that ran slower must not become one that holds the
    # original's performance by being measured until a run falls inside the tolerance; a resumed job
    # also does not pay for a measurement it has. An inconclusive one may be made again. It stands
    # whatever was observed since: a call made while the newest comparison is a screen or a delivery
    # check just failed saves nothing either, or its "nothing ran" would be the candidate's newest
    # record and the candidate would be measured a second time. In a controller job it stands for the
    # candidate's code, as every kind of evidence does (ledger.current): a candidate saved again with
    # the same files (a restore, a selection, a save of unchanged drafts) is not measured anew, so
    # saving a slower candidate again is no way to a second reading either.
    entry, decided = ledger.current(state, "performance")
    # A record of the command claims alone (performance_evidence.unverified: made while this code's behavior
    # comparison left gaps) stands as soon as it measured the claims at all, whatever it decided: the
    # project's command is not run again for the same code and the same gaps. It is no comparison of an
    # accepted candidate, whose designed benchmarks it did not measure: for that one the call measures in full.
    labelled, found = performance_evidence.unverified(decided), performance_evidence.status(decided)
    repeated = (found in {"passed", "failed"} or labelled and found in performance_evidence.MEASURED) \
        and not (labelled and accepted)

    def look():
        # What no candidate changes is said first, whatever the evidence of this one shows: a job that froze
        # nothing to measure against measures nothing for any candidate. Asked while the candidate's behavior
        # was not accepted, such a job answered that the acceptance was pending, which reads as a measurement
        # that waits, and hid that no criterion had been frozen at all (field report: a project whose three
        # GPU claims froze none said "behavior acceptance pending" to the end).
        try:
            contract = performance.contract(ctx.job_dir)
        except ValueError:
            # A file that is there and is no contract measures nothing. That is a record like any
            # other and a gap of the delivery, not an error that ends the job: no performance
            # shortfall fails a job.
            return performance.not_evaluated("contract_not_readable")
        if performance.unusable(contract):
            # The job froze no contract, or only the one its design step wrote when it began and no design
            # ended after (performance.unusable): nothing is announced, and nothing is measured.
            return performance.not_evaluated(performance.unusable(contract))
        # Counted as the seal's cap counts them (acceptance._unmeasurable: the contract's summary), and in
        # the files themselves, which are what a comparison measures.
        held = bool(performance_evidence.controller_context(config, {}, contract)["criteria"]) or any(
            case.get("criterion") for item in contract.get("files") or () for case in item.get("cases") or ())
        if held and not accepted:  # which of the two it waits for: an accepted candidate is not called unaccepted
            if not behaves and performance_commands.criteria(contract) and report is not None and _number(state) > 0 \
                    and performance_evidence.gaps_alone(plan, report, passed, installation):
                # The behavior comparison of this candidate ran in full, showed no failure and left gaps (a
                # leaf without a valid test, a check that is no criterion): no repair replaces the candidate
                # for that, and no later comparison accepts it. The project's own benchmark command is
                # measured all the same, and the record says what it is a measurement of. Field report: a
                # GPU project whose behavior stayed unverified for one leaf had no performance figure at all.
                ex._event(ctx.job_dir, "performance",
                          "Measuring this candidate against the original on the project's own benchmark commands, "
                          "both in one batch on one machine. Its behavior is not fully verified, and the record "
                          "says so; the designed benchmarks wait for the behavior acceptance.")
                return _built_told(ctx, performance.compare(
                    config, plan, contract,
                    original={"root": str(_original(ctx)), "commit": contract["original_git_head"], **_lent(ctx)},
                    candidate={"root": str(ctx.worktree), "commit": ctx.checkpoint["candidate_tree"]["head"]},
                    deadline=ex._deadline(config), verified=False))
            return performance.not_evaluated("size_not_measured" if behaves else "behavior_acceptance_pending")
        ex._event(ctx.job_dir, "performance",
                  # Nothing runs, and nothing waits for this candidate's behavior: the comparison's record
                  # says no_criteria, as it does for an accepted candidate.
                  "No performance criterion was frozen for this job: no designed benchmark became one, so "
                  "nothing is measured for this candidate or any other, whatever its behavior comparison shows."
                  if not held else
                  # Nothing is timed: every criterion of the contract is a count test, which the comparison ran.
                  "Reading this candidate's performance criteria from its behavior comparison: the frozen "
                  "contract holds count tests alone, which ran with the behavior checks."
                  if performance.counts_alone(contract, plan) else
                  "Measuring this candidate against the original on the frozen "
                  "performance benchmarks, both in one batch on one machine.")
        # ``report`` is the full behavior comparison of this code (it is what shows the acceptance): the
        # count files ran with it, and what they showed is read from it, not run again.
        return _built_told(ctx, performance.compare(
            config, plan, contract,
            original={"root": str(_original(ctx)), "commit": contract["original_git_head"], **_lent(ctx)},
            candidate={"root": str(ctx.worktree), "commit": ctx.checkpoint["candidate_tree"]["head"]},
            deadline=ex._deadline(config), behavior=report))
    record, artifact = (decided, entry["id"]) if repeated else _observe(ctx, "performance comparison", "performance", look)
    ex._save(_records(ctx) / "performance.json", record)  # the owner's record of this candidate, which the run page reads
    evidence = {}
    if fixed and report is not None:  # folded into the comparison report the adopted decision reads
        evidence = _pipeline_records(ctx, "verification.json", {**report, "performance": record})
    return {**performance_evidence.result(record, artifact), **({"repeated": True} if repeated else {}),
            **({"evidence": evidence} if fixed else {})}


@tool("run_benchmark", "verify", "Run the checks check_names names (check-N and candidate-check-N ids, never check "
      "names) as run_checks does and report how long each took. A duration is an observation of this run, never a "
      "claim about performance.",
      params={"check_names": {**CHECK_NAMES, "type": "array"}}, required=("check_names",), requires=_workspace,
      effects="execute_checks write_evidence")
def observe_benchmark(ctx, check_names):
    result, seconds = _run(ctx, check_names, "benchmark checks", "Timing owner-authorized checks.")
    return {**result, "seconds": seconds, "limitations": list(TIMING_LIMITS)}
