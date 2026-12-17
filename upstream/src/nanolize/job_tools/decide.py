# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide: plugin's repair policy decision for a fixed job, recorded as plugin's pipeline records it.

The fixed strategy adopts the policy's advice unconditionally: evaluate_acceptance(adopt=true)
(``adopt``) takes a candidate verified in this session through plugin's behavior acceptance and
seals the verified checkpoint with the author's next feedback, then decides what follows it
(execution._repair_decision: repair, restore a saved candidate, or stop and deliver)
or what follows refused author output, and records the decision (repair.json, feedback, events,
the stop, the final rejection) and the job's next phase. What ran in the session is read from
its journal (``round_of``), as plugin's pipeline read it.

A job that holds its candidates to the original's performance has one more verification step
(``verify_steps``): compare_performance, after the installation check. Its record is folded
into the comparison report the decision reads, so the decision is
still a function of that report; the author's next feedback then carries what was measured
(``_told_performance``).
"""
from __future__ import annotations

from .. import execution as ex
from .. import performance, performance_evidence, rewrite
from .. import rewrite_stages as stages
from . import OWNER, RESTORING, Refused, pipeline
from .freeze import carried  # what a checkpoint it replaces sealed, sealed again


def _tell_overlap(ctx, progress, feedback):
    """feedback.original_overlap, as a controller job's author reads it, once the job tells its authors
    that their files are compared with the original: the limits and the drafts' numbers."""
    from .. import original_overlap
    if original_overlap.active(ctx.config, progress):
        authoring = ctx.job_dir / "authoring"
        drafts = ex._draft_files(authoring)
        told = original_overlap.feedback(
            ctx.config, progress, original_overlap.measure(ctx.config, authoring, drafts) if drafts else None)
        if told:
            feedback["original_overlap"] = told


def _told_performance(config, progress, plan, report, feedback, action):
    """Add to an author's next ``feedback`` what the performance comparison folded into ``report``
    established, in a job that judges performance and once a comparison measured the candidate:
    the status for every call; for a performance repair (``action``, the decision's next step) the
    findings, whose capabilities' original files head the ones that call is lent
    (source_reference.asked).

    Before anything was measured, a repair of behavior is told the count criteria that its behavior
    comparison (``report``) showed failing (performance_evidence.counted_feedback): the count files
    ran with the behavior checks, so the author repairs both in one call."""
    record = (report or {}).get("performance")
    if not performance.enabled(config):
        return
    if performance_evidence.status(record) == "not_measured":
        if action == "behavior_repair":
            try:
                contract = performance.contract(config["job_dir"])
            except ValueError:
                contract = None
            counted = performance_evidence.counted_feedback(config, plan, contract, report)
            if counted:
                feedback["performance"] = counted
        return
    if action != "performance_repair":
        feedback["performance"] = performance_evidence.author_feedback(plan, record, findings=False)
        return
    spent = performance_evidence.repairs(config, progress)
    feedback["performance"] = performance_evidence.author_feedback(plan, record, max(0, spent["max"] - spent["used"] - 1))


def _stage_feedback(config, progress, action):
    """The stage's part of the author's next feedback, as the job's switches word it."""
    # Not in a job whose project declares no performance: nothing is measured there, so nothing is said of it.
    return stages.feedback(progress, action, progress.get("reverted_failures"), performance=bool(performance.told(config)))


def evidence(config, state, rejection=None):
    """The decision's inputs: (attempt, plan, report, installation, candidate_passed, rejection).

    After rejected output (``rejection``, the refused call's result) the evidence is the last
    verified candidate's (none before the first one) and the attempt is the rejected one, so
    attempt limits count it; otherwise the checkpoint's verified candidate's.
    """
    plan = ex._read(state.job_dir / "plan.json")
    if rejection:
        verified = state.progress.get("verified_attempt")
        if not verified:
            return rejection["attempt"], plan, None, None, False, rejection
        report, installation, _, passed = ex._verified_evidence(config, verified)
        return rejection["attempt"], plan, report, installation, passed, rejection
    attempt = state.checkpoint["attempt"]
    report, installation, _, passed = ex._verified_evidence(config, attempt)
    return attempt, plan, report, installation, passed, None


def default_decision(config, state, rejection=None):
    """The fixed policy's decision for ``state`` (read-only), or None before any verified candidate."""
    attempt, plan, report, installation, passed, _ = evidence(config, state, rejection)
    if report is None:
        return None
    return ex._repair_decision(config, plan, report, passed, installation, attempt)


def _after_verification(ctx):
    config, job_dir = ctx.config, ctx.job_dir
    attempt, plan, report, installation, passed, _ = evidence(config, ctx.state)
    repair = default_decision(config, ctx.state)
    if repair.get("wait_for_budget"):
        # Out of time or tokens with nothing accepted: no stop is recorded and nothing is delivered.
        # The job keeps its candidates and evidence and waits for its owner (execution.budget_wait).
        raise ex.budget_wait(repair["wait_for_budget"])
    progress = ex._progress(config)
    stopped = ex._record_stop(job_dir, progress, repair, attempt)
    if not repair["retry"]:
        ex._save(job_dir / stages.STATE, progress)  # Delivery reads the stop reason.
        return _result("deliver", repair)
    if not stopped:  # The stop event announced its restore.
        slowed = (repair.get("performance") or {}).get("failed") or []  # benchmark ids; none in a job without them
        spent = performance_evidence.repairs(config, progress) if performance.enabled(config) else None
        ex._event(job_dir, {"behavior_repair": "repairing", "restore_best": "restore"}.get(
                  repair["next_action"], repair["next_action"]),
                  "Performance is not preserved on " + str(len(slowed)) + " benchmark" + ("" if len(slowed) == 1 else "s")
                  + "; starting performance repair " + str(spent["used"] + 1) + " of " + str(spent["max"]) + "."
                  if repair["next_action"] == "performance_repair" else
                  "The optimization made a benchmark do worse than on the saved candidate; restoring the saved "
                  "candidate. A fresh full verification follows."
                  if repair["next_action"] == "restore" and progress["phase"] == "task_optimization"
                  and repair["behavior_accepted"] and slowed else
                  "The performance repair broke behavior; restoring the saved candidate. A fresh full verification "
                  "follows."
                  if repair["next_action"] == "restore" and progress["phase"] == "performance_repair" else
                  "Restoring the saved generated candidate; a fresh full verification follows."
                  if repair["next_action"] == "restore" else
                  "Restoring the repair candidate with the fewest failing tests; a fresh full verification follows."
                  if repair["next_action"] == "restore_best" else
                  "Repairing failed capabilities; local code growth is allowed. Screen affected checks, then run full acceptance."
                  if repair["failed_checks"] else "Delivery checks failed; starting an owner-bounded repair.",
                  failed_checks=[check["id"] for check in repair["failed_checks"]],
                  failed_capabilities=repair["failed_capabilities"],
                  unverified_checks=len(repair["unverified_checks"]))
    progress = ex._schedule_next(progress, repair, plan, attempt)
    ex._save(job_dir / stages.STATE, progress)  # sealed by the next author call or restore
    return _result(repair["next_action"], repair)


def _after_rejection(ctx, refused):
    config, job_dir = ctx.config, ctx.job_dir
    attempt, plan, report, installation, candidate_passed, _ = evidence(config, ctx.state, refused)
    attempt_dir = job_dir / "attempts" / str(attempt)
    record = ex._read(attempt_dir / "rejection.json")
    exit_code = record["runner_exit_code"]
    rejection = {key: value for key, value in record.items() if key not in {"attempt", "phase", "runner_exit_code"}}
    progress = ex._progress(config)
    unavailable = rejection["reason"] == "runner_unavailable"
    codes = ex._rejection_codes(rejection)
    summary = "Generated output was rejected (" + ", ".join(codes) + "); "
    verified = progress.get("verified_attempt")
    from .. import original_overlap
    authoring = job_dir / "authoring"
    if (not verified and original_overlap.held(progress) and rejection["reason"] != original_overlap.REASON
            and not ex._attempt_available(config, attempt) and ex._draft_files(authoring)):
        # Drafts were sent back for repeating the original, and the author call that was to rewrite
        # them ended without anything to save while the owner's attempts allow no other. The drafts in
        # the workspace are taken as they are, as they would have been without the comparison: the
        # fixed pipeline saves what an author call left (strategies.fixed), so the next step is that
        # save, which refuses nothing more for the original (no author call is possible), and the
        # candidate is verified and decided on like any other. Once in a job, and only while nothing was
        # verified: with a verified candidate the job delivers that one, as after any refused output. A
        # job that ran out of time or tokens waits for its owner as it always did: resumed, its author
        # is called again.
        from .authoring import drafts_before
        mode = record.get("phase") or progress["phase"]
        repair = {"retry": False, "next_action": None, "reason": "saving_refused_drafts", "attempt": attempt,
                  "max_attempts": config.get("max_attempts", 1), "rejected_output": rejection["reason"]}
        ex._save(attempt_dir / "repair.json", repair)
        stages.save_drafts(authoring, drafts_before(job_dir, attempt + 1))
        original_overlap.released(progress)
        progress["author_call"] = {"attempt": attempt + 1, "mode": mode, "status": "completed",
                                   "exit_code": 0, "seconds": 0.0, "charge": "after"}
        ex._checkpoint(config, "frozen", ctx.checkpoint["frozen_hashes"], attempt,
                       [attempt_dir / "repair.json", *carried(ctx.checkpoint)], progress=progress)
        ex._event(job_dir, "output_rejected", summary + "no author attempt remains, so the drafts that were sent "
                  "back for repeating the original are taken as they are.", attempt=attempt, event_codes=codes)
        return _result(mode, repair)
    if verified:
        repair = default_decision(config, ctx.state, refused)
        if repair.get("wait_for_budget"):
            raise ex.budget_wait(repair["wait_for_budget"])
        ex._record_stop(job_dir, progress, repair, attempt)
    else:
        report, installation = {}, {}
        reason = ("attempt_limit_reached" if not ex._attempt_available(config, attempt)
                  else "token_limit_reached" if not ex._tokens_left(config)
                  else "time_exhausted" if not ex._author_time_left(config) else "retrying_rejected_output")
        retry = reason == "retrying_rejected_output"
        repair = {"retry": retry, "next_action": progress["phase"] if retry else None, "reason": reason,
                  "attempt": attempt, "max_attempts": config.get("max_attempts", 1)}
    repair["rejected_output"] = rejection["reason"]
    ex._save(attempt_dir / "repair.json", repair)
    frozen_hashes = ctx.checkpoint["frozen_hashes"]
    if not repair["retry"]:
        # This attempt is counted for good: a resume delivers or stops, never reruns it.
        progress["final_rejection"] = {"attempt": attempt, "reason": rejection["reason"]}
        ex._checkpoint(config, "frozen", frozen_hashes, attempt,
                       [attempt_dir / "repair.json", *carried(ctx.checkpoint, ledger_of=job_dir)], progress=progress)
        ex._event(job_dir, "output_rejected", summary + ("too little time remains for another author call"
                  if repair["reason"] == "time_exhausted" else "the owner's token limit is spent"
                  if repair["reason"] == "token_limit_reached" else "the owner's limit on performance repairs is spent"
                  if repair["reason"] == "performance_repair_limit_reached"
                  else "the owner's limit on behavior repairs is spent"
                  if repair["reason"] == "repair_limit_reached" else "no author attempt remains")
                  + (", so the last verified candidate is delivered." if verified else "."),
                  attempt=attempt, event_codes=codes)
        if not verified and repair["reason"] == "token_limit_reached":
            raise ex.TokenBudgetExceeded("The rewrite runner output was rejected and the owner's token limit is "
                                         "spent: " + rejection["message"])
        if not verified and repair["reason"] == "time_exhausted":
            raise ex.JobBudgetExceeded("The rewrite runner output was rejected and too little job time remains "
                                       "for another author call: " + rejection["message"])
        if not verified:
            raise ex.RejectedOutputLimit("The rewrite runner output was rejected and the configured attempt budget "
                                         "was exhausted: " + rejection["message"], rejection["reason"])
        return _result("deliver", repair)
    feedback = rewrite.safe_feedback(plan, report, exit_code, candidate_passed, installation, assertions=True,
                                     ruled=rewrite.own_releases_ruled(plan, ctx.job_dir / "authoring"))
    feedback["repair_strategy"] = _stage_feedback(config, progress, repair["next_action"])
    _told_performance(config, progress, plan, report, feedback, repair["next_action"])
    feedback["rejected_output"] = {"attempt": attempt, "runner_exit_code": exit_code, **rejection}
    _tell_overlap(ctx, progress, feedback)
    if verified:
        ex._schedule_next(progress, repair, plan, attempt)
    _seal_feedback(ctx, attempt, attempt_dir / "author-feedback.json", feedback, progress)
    # A stop restores a saved candidate: no author call follows, so nothing pauses.
    restoring = repair["next_action"] in RESTORING
    paused = not restoring and (unavailable or (config.get("max_attempts") is None
                                                and progress["consecutive_rejections"] >= ex.MAX_CONSECUTIVE_REJECTIONS))
    ex._event(job_dir, "output_rejected", summary + (
        "a saved candidate is restored instead of calling the author again." if restoring else
        "the job pauses; resume it once the runner can run again." if unavailable else
        "after " + str(progress["consecutive_rejections"]) + " rejections in a row the job pauses until the owner resumes it."
        if paused else "the author receives feedback and tries again."), attempt=attempt, event_codes=codes)
    if paused:
        raise ex.RunnerOutputRejected(
            rejection["message"] + "; resume the job once the runner can run again." if unavailable else
            "The rewrite runner output was rejected " + str(progress["consecutive_rejections"])
            + " times in a row (last: " + rejection["message"] + "); fix the runner, then resume.",
            rejection["reason"])
    return _result(repair["next_action"], repair)


def _seal_feedback(ctx, attempt, path, feedback, progress):
    """Seal author feedback in a frozen checkpoint of ``attempt``, then install it (see execution._checkpoint).
    The ledger's artifacts the checkpoint it replaces sealed are sealed again (freeze.carried)."""
    ex._save(path, feedback)
    checkpoint = ex._checkpoint(ctx.config, "frozen", ctx.checkpoint["frozen_hashes"], attempt,
                                carried(ctx.checkpoint, ledger_of=ctx.job_dir), progress=progress,
                                control_feedback=path)
    ex._install_control_feedback(ctx.job_dir, checkpoint)


def _result(action, repair):
    return {"outcome": action, "action": action, "reason": repair.get("reason"),
            "stop_reason": repair.get("stop_reason"), "attempt": repair.get("attempt"),
            "behavior_accepted": repair.get("behavior_accepted")}


VERIFY = ("run_checks", "compare_behavior", "check_installation")  # plugin's order, each once
MAKES = ("run_agent", "save_candidate", "restore_candidate", "merge_candidate_parts", "select_candidate")


def verify_steps(config):
    """The verification steps of a candidate of the job with ``config``, in order, each once: plugin's
    (VERIFY), and in a job that holds its candidates to the original's performance the performance
    comparison after them: it reads the installation check's record. Not in a job whose project
    declares no performance (performance.undeclared): nothing can be measured there, so no step
    asks for it, and the job's steps are those of a job without performance acceptance."""
    if not performance.held(config):
        return VERIFY
    return (*VERIFY, "compare_performance")


def round_of(state):
    """Where this session's round of a fixed job stands, from its journal: (kind, op, verified).

    ``kind`` is "decided" after the adopted decision (``op``), "refused" after refused output
    nothing decided yet, "candidate" after a new candidate (``op``, the call that made it), or
    None when this session has none of these (a resumed job: its checkpoint says what follows).
    ``verified`` holds the verification steps that finished since, oldest first. Only this
    session counts, as in plugin's pipeline: a resumed job verifies its candidate again."""
    done = []
    for op in reversed(state.ops):
        if op.get("kind") == OWNER or op["status"] != "ok":
            continue
        tool, outcome = op["tool"], op.get("outcome")
        if tool == "evaluate_acceptance" and (op.get("params") or {}).get("adopt"):
            return "decided", op, done[::-1]
        if tool in MAKES and outcome == "rejected":
            return "refused", op, done[::-1]
        if tool in MAKES and tool != "run_agent" and outcome == "done":
            return "candidate", op, done[::-1]
        if tool in verify_steps(state.config):
            done.append(op)
    return None, None, done[::-1]


def unverified(verified, config=None):
    """The verification steps still to run on the candidate, in plugin's order, after the ``verified``
    ones (see round_of). A comparison counts once it compared every retained check, or screened
    and found something to repair; a screen that cleared is followed by the full comparison.
    ``config``: the job's, for its steps (verify_steps); without one, plugin's."""
    finished = {op["tool"] for op in verified if op["tool"] != "compare_behavior"
                or not (op.get("result") or {}).get("cleared")}
    return [name for name in verify_steps(config) if name not in finished]


def adopt(ctx):
    """Record the repair policy's decision for a fixed job exactly as plugin's pipeline does: for a
    candidate verified in this session, its behavior acceptance (the accepted candidate kept in
    accepted/, the repair round and its best candidate in best/), the verified checkpoint with the
    author's next feedback and the decision (repair.json, feedback.json, the events); for refused
    output, the decision after it, sealed with the author's feedback or as the final rejection.
    The decision then schedules the job's phase, which the next author call or restore follows.
    A verified checkpoint this session has not decided on (a resumed job) is decided again."""
    if not pipeline(ctx.config):
        raise Refused("Only a fixed job adopts the advice; a controller job decides itself")
    kind, op, verified = round_of(ctx.state)
    if kind == "refused":
        return _after_rejection(ctx, op["result"])
    if kind == "decided":
        raise Refused("This session adopted the decision on attempt " + str(op["result"].get("attempt")) + " already")
    if ctx.state.phase == "edited":
        missing = unverified(verified, ctx.config)
        if missing:
            raise Refused("Verify the candidate first: " + ", ".join(missing))
        _accept(ctx, verified)
    elif ctx.state.phase != "verified":
        raise Refused("Nothing to adopt: the advice follows a verified candidate or refused output")
    return _after_verification(ctx)


def _accept(ctx, verified):
    """Plugin's behavior acceptance of the candidate's evidence, sealed in the verified checkpoint
    with the author's next feedback (installed once sealed)."""
    config, job_dir, checkpoint = ctx.config, ctx.job_dir, ctx.checkpoint
    attempt = checkpoint["attempt"]
    attempt_dir = job_dir / "attempts" / str(attempt)
    plan = ctx.read("plan.json")
    report = ex._read_comparison(attempt_dir / "verification.json")
    installation = ex._load_installation(config, attempt)
    candidate_passed = ex._read(attempt_dir / "candidate-checks.json")["all_passed"]
    exit_code = ctx.read("runner-result.json")["exit_code"]
    hashes = {}
    for op in verified:
        hashes.update(op["result"].get("evidence", {}))
    # Nothing was sealed, published or fed back since the edited checkpoint.
    ex._frozen_unchanged({**checkpoint["frozen_hashes"], **checkpoint["artifact_hashes"], **hashes})
    # What a runner wrote beside the control inputs is no part of the snapshot; a checkpoint sealed
    # before the snapshot left it out may still name it (execution._validate_candidate reads it the same way).
    sealed = {name: digest for name, digest in checkpoint["authoring_files"].items() if not rewrite.runner_output(name)}
    if rewrite.authoring_snapshot(job_dir / "authoring") != sealed:
        raise RuntimeError("Verification changed the generated authoring snapshot")
    progress = ex._progress(config)
    accepted = stages.checks_accepted(plan, report, candidate_passed, installation)
    if accepted:
        # In a job that judges performance the remembered candidate is ranked by it before its size,
        # and an optimization that does worse than the remembered one on a benchmark never takes its place.
        ranked = performance_evidence.remembered(config, report)
        stages.remember(job_dir, progress, report, attempt, ranked,
                        None if ranked is None else performance_evidence.slower_by(report.get("performance")),
                        bool(performance_evidence.worse(config, report, progress.get("accepted"))))
    # A later rejected attempt is decided from this candidate's evidence.
    progress.update(verified_attempt=attempt, verified_phase=progress["phase"])
    ex._save(job_dir / stages.STATE, progress)
    report["rewrite_progress"] = stages.public_progress(progress, accepted=accepted,
        budget_status=report.get("budget_status"),
        max_optimization_attempts=config.get("max_optimization_attempts", 0),
        performance=performance_evidence.progress_fields(config, report.get("performance"), progress))
    ex._save(job_dir / "verification.json", report)
    ex._save(attempt_dir / "verification.json", report)
    repair = ex._repair_decision(config, plan, report, candidate_passed, installation, attempt)
    if progress.get("stop_reason") is None and "behavior_repair" in {progress["phase"], repair["next_action"]}:
        # Every behavior-repair round counts, even one that ends repair or has nothing left
        # to repair. Verifier-side progress measure; it never reaches any author feedback.
        ex._track_repair_round(config, plan, report, progress, attempt)
        ex._save(job_dir / stages.STATE, progress)
        repair = ex._repair_decision(config, plan, report, candidate_passed, installation, attempt)
    ex._save(attempt_dir / "repair.json", repair)
    ex._save(attempt_dir / "feedback.json", ex._feedback(report, exit_code, candidate_passed, installation, repair))
    author_feedback = rewrite.safe_feedback(plan, report, exit_code, candidate_passed, installation, assertions=True,
                                            ruled=rewrite.own_releases_ruled(plan, job_dir / "authoring"))
    following = repair
    if repair.get("wait_for_budget"):
        # The job waits for its owner here. An author is called again only once budget was added,
        # and this sealed feedback is what that author reads: it describes the repair the policy
        # takes then, not the stop that never was recorded.
        following = ex._repair_decision(config, plan, report, candidate_passed, installation, attempt,
                                        time_left=True, tokens_left=True)
    author_feedback["repair_strategy"] = _stage_feedback(config, progress, following["next_action"])
    _told_performance(config, progress, plan, report, author_feedback, following["next_action"])
    left_out = rewrite.ignored_feedback(attempt_dir, job_dir / "authoring")
    if left_out:  # files of the author's that integration left out: the verifier provides its own there
        author_feedback["ignored_files"] = left_out
    unresolved = rewrite.unresolved_feedback(attempt_dir, job_dir / "authoring")
    if unresolved:  # paths the verifier's own settings in the candidate name, where the candidate holds no file
        author_feedback["unresolved_configuration_references"] = unresolved
    _tell_overlap(ctx, progress, author_feedback)
    # Feedback is a frozen author input: seal it first, then install it, so a
    # crash in between is completed on resume instead of refusing it. The observations the edited
    # checkpoint sealed (the ledger's artifacts) are sealed again: deliver carries them on.
    ex._save(attempt_dir / "author-feedback.json", author_feedback)
    sealed = ex._checkpoint(config, "verified", checkpoint["frozen_hashes"], attempt,
                            [job_dir / "runner-result.json", job_dir / "candidate-checks.json",
                             job_dir / "verification.json", attempt_dir / "feedback.json",
                             attempt_dir / "installation.json", attempt_dir / "repair.json",
                             *carried(checkpoint, ledger_of=job_dir)],
                            progress=progress, control_feedback=attempt_dir / "author-feedback.json")
    ex._install_control_feedback(job_dir, sealed)
