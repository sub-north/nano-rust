# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deliver: the job's terminal result for its current candidate.

deliver delivers the current candidate on the evidence of its code: the status is the delivery
acceptance report's (job_tools.acceptance), and without a full comparison of that code nothing is
delivered. Evidence observed on another candidate with the same files, contract, revisions and
check environment counts (ledger.current); the delivery record names where it was observed
(``reused_evidence``). ``require`` holds a delivery whose status falls short of it back, unchanged;
without a selected candidate a controller job's delivery selects the current one, and the checks the
agent flagged (manage.flag_check) are listed with the result. So is what the job's own agents said
and no check established: the questions nobody settled (``unknowns``, manage.unsettled) and the
reviewers' reports on record (``reviews``, _reviews: ids and counts, never a finding's text). Of
these only a question left blocked changes a status: it is a gap of the delivery (acceptance's
unresolved_unknowns), which is then completed_with_gaps at best. A fixed job delivers on the decision
it adopted (deliver(adopt=true), _adopted):
plugin's delivery of the candidate that decision ended on, with the status the repair policy's
stop gives it. Either validates the committed checkpoint, publishes only when the owner authorized
it and everything passed, writes the local report site and the private delivery copy, and records
the terminal event. A terminal result is never resumable.

A job that holds its candidate to the original's performance says in its result what the comparison
bound to the delivered candidate established (``performance``: numbers and enums,
performance_evidence.public). A comparison that did not pass is a gap of the delivery and never a
failure of the job: the status is then completed_with_gaps, and nothing is pushed.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from .. import execution as ex
from .. import original_checks, original_replay, performance, performance_evidence, records
from .. import rewrite_stages as stages
from ..repair_policy import STOP_REASONS
from . import Refused, acceptance, joins, ledger, pipeline, suggest, tool

UNFINISHED = {"running", "interrupted"}  # the statuses of an operation the journal has no op line for


# The program a push starts in the repository that receives it, where that is a directory on this machine: that
# repository is the owner's too, and what repository.NO_MAINTENANCE keeps from the command itself does not
# reach it (Git gives the program it starts there none of the command's settings). receive.autogc is the
# setting a receiving repository reads.
_RECEIVES_WITHOUT_MAINTENANCE = ("--receive-pack=git -c gc.auto=0 -c maintenance.auto=false "
                                 "-c receive.autogc=false receive-pack")


def _on_this_machine(address):
    """Whether Git reaches the push address ``address`` as a directory on this machine, by Git's own
    rule: a ``file://`` address, or one without a colon before its first slash."""
    colon, slash = address.find(":"), address.find("/")
    return address.startswith("file://") or colon < 0 or 0 <= slash < colon


def _push(config, head):
    """Push commit ``head`` as the job's result branch to the remote the owner authorized, which
    must still be the remote that was authorized; returns the branch's page when that remote is
    one GitHub repository.

    Where every address of the remote is a directory on this machine, the push starts none of
    Git's own maintenance in the repository that receives it (_RECEIVES_WITHOUT_MAINTENANCE). A
    server is asked for nothing but its own program: what it does with a push is its own. So is
    what a program does that the remote's owner set for it (``remote.<name>.receivepack``), or a
    helper that reaches it (``remote.<name>.vcs``): the push then names no program."""
    job_dir = Path(config["job_dir"])
    worktree = job_dir / "worktree"
    with ex._lock(job_dir / "control.lock"):
        ex._guard(config)
        remote_urls = ex._text_git(worktree, "remote", "get-url", "--push", "--all", config["publish_remote"])
        if hashlib.sha256(remote_urls.encode()).hexdigest() != config["publish_remote_sha256"]:
            raise RuntimeError("The authorized publishing remote changed")
        ex._event(job_dir, "publishing", "Publishing only this job's result branch to the authorized remote.")
    addresses = remote_urls.splitlines()
    own = any(ex._git(worktree, "config", "--get", "remote." + config["publish_remote"] + "." + key, check=False).returncode == 0
              for key in ("receivepack", "vcs"))
    receives = [_RECEIVES_WITHOUT_MAINTENANCE] if addresses and all(map(_on_this_machine, addresses)) and not own else []
    ex._git(worktree, "push", *receives, config["publish_remote"], head + ":refs/heads/" + config["branch"])
    return ex._github_branch_url(remote_urls, config["branch"]) if len(remote_urls.splitlines()) == 1 else None


def _size(report):
    """A comparison's size measurement as a result shows it: numbers and flags only."""
    size = {key: value for key, value in report.get("actual_size", {}).items()
            if isinstance(value, (int, float, bool)) and key in {
                "baseline_source_lines", "source_lines", "source_files", "retained_percent",
                "target_percent", "target_source_lines", "complete", "target_met",
                "baseline_tokens", "source_tokens", "configuration_tokens", "total_tokens",
                "target_tokens", "source_retained_percent"}}
    if report.get("actual_size", {}).get("metric") == "tokens":
        size["metric"] = "tokens"
        size["tokenizer"] = report["actual_size"]["tokenizer"]
    return size


def _strategy_summary(config, ctx):
    """The delivered result's strategy summary: the job's decisions, its finished operations and
    this delivery. An operation still running or interrupted (a start line without its op line)
    did not finish, and the run page, which reads the journal's own lines, does not count it."""
    from ..strategies import public_summary
    from ..strategies.controller import CALLER
    finished = tuple(op for op in ctx.state.history if op.get("status") not in UNFINISHED)
    # A delivery the controller's agent chose is one of its calls (each has the round that chose it).
    this = {"kind": "op", "caller": ctx.caller, **({"ref": True} if ctx.caller == CALLER else {})}
    return public_summary(config, ctx.state.decisions + finished + (this,))


def _adopted_deliverable(state):
    """Why the decision a fixed job adopted does not deliver now, or None: the decision this session
    adopted for its verified candidate is delivery, or the final rejection sealed one that delivers
    the last verified candidate (a resume delivers it as decided)."""
    from .decide import round_of
    progress, attempt = state.progress, state.checkpoint["attempt"]
    final = progress.get("final_rejection")
    if isinstance(final, dict) and final.get("attempt") == attempt and progress.get("verified_attempt"):
        return None
    if state.phase != "verified":
        return "No verified candidate to deliver"
    kind, op, _ = round_of(state)
    if kind != "decided" or op["result"].get("action") != "deliver":
        # The repair policy records why repair stopped; delivery's status depends on it.
        return "This session has not adopted delivery for this candidate (evaluate_acceptance(adopt=true) first)"
    return None


def _adopted(ctx):
    """Deliver as plugin's pipeline delivers the candidate its adopted decision ended on: the status the
    repair policy's stop and the delivery checks give it (deliver(adopt=true), the fixed strategy's)."""
    config, job_dir = ctx.config, ctx.job_dir
    attempt = ctx.checkpoint["attempt"]
    delivered_attempt = attempt if ctx.state.phase == "verified" else ctx.state.progress["verified_attempt"]
    plan, baseline = ctx.read("plan.json"), ctx.read("baseline-result.json")
    report, installation, exit_code, candidate_passed = ex._verified_evidence(config, delivered_attempt)
    repair = ex._repair_decision(config, plan, report, candidate_passed, installation, attempt)
    failed = ex._delivery_failed(report, candidate_passed, installation, repair)
    # The delivered candidate, before its result page, report hosting, export or push.
    head = ex._validate_checkpoint(config)["candidate_tree"]["head"]
    final_progress = ex._progress(config)
    stop = final_progress.get("stop_reason")
    # The performance comparison of the delivered candidate, which the owner's record of it keeps
    # whole. From here on the report holds its public numbers instead (and none in a job that does
    # not judge performance): the result page and the report site are made from the report.
    measured = report.pop("performance", None)
    judged = _performance(ctx, plan, measured, final_progress)
    if judged is not None:
        report["performance"] = judged
    # Current counters and why repair stopped, including attempts rejected after the
    # delivered candidate was verified; the result page and report show them too.
    report["rewrite_progress"] = stages.public_progress(final_progress, accepted=repair["behavior_accepted"],
        budget_status=report.get("budget_status"),
        max_optimization_attempts=config.get("max_optimization_attempts", 0),
        performance=performance_evidence.progress_fields(config, measured, final_progress))
    ex._result_view(config, plan, report, installation)
    ledger_complete = report.get("obligation_ledger", {}).get("summary", {}).get("complete") is True
    # What the delivered candidate still fails after its final, full verification.
    # A frozen-input violation on the delivered candidate is a failure, not a delivery.
    unresolved = (ex._unresolved_failures(plan, report)
                  if stop and not ex.classify_verification_failures(plan, report)["unsafe"] else [])
    if stop:
        # Owner-only details, saved before the terminal record. The public record
        # keeps counts only: check names, test ids and problems never enter it.
        ex._save(job_dir / "unresolved-failures.json", ex._unresolved_record(config, unresolved, delivered_attempt, stop))
    _code_quality(ctx, plan)
    # Original checks the conversion left out and nothing stands for: no failure, and no success either.
    left = (original_checks.load(job_dir, plan) or {}).get("summary", {})
    # A comparison that did not pass is a gap and never a failure: the job is not failed for it
    # (ex._delivery_failed does not read it), and it does not succeed with it either.
    slower = _performance_gap(config, measured, judged)
    # Delivery checks the owner excluded because they cannot be executed here: they did not run.
    owners = ex._read(job_dir / "attempts" / str(delivered_attempt) / "candidate-checks.json")
    excluded = _excluded_checks(owners)
    # And those whose batch got no GPU on a compute node: they did not run either, and are no failure.
    starved = _no_gpu_checks(owners)
    numbered = {check.get("name"): "candidate-check-" + str(index)
                for index, check in enumerate(config.get("candidate_checks") or [], 1) if isinstance(check, dict)}
    # Named by their ids, as every record of the job that others read names a check.
    without_gpu = ("delivery checks not run: %d whose batch got no GPU on a compute node (%s; no_gpu_within_wait_limit)"
                   % (len(starved), ", ".join(numbered.get(name, "?") for name in starved[:5])
                      + (" and %d more" % (len(starved) - 5) if len(starved) > 5 else ""))) if starved else None
    # Installation steps so excluded did not run either: the installation is not_run, no failure and no success.
    skipped = _excluded_checks(installation) if installation.get("status") == "not_run" else []
    # A name that a file kept as the original's imports from rewritten code and the candidate lacks: a gap of
    # this delivery too, as a controller job's acceptance has it (joins.gap_words).
    unjoined = joins.gap_words(config, job_dir, plan)
    status = ("delivered_with_failures" if unresolved else "failed" if failed
              else "succeeded" if report.get("status") == "checks_passed"
              and acceptance.baseline_ready(plan, baseline) and ledger_complete
              and installation.get("status") == "passed" and not left.get("unverified")
              and not slower and not excluded and not starved and not unjoined
              else "completed_with_gaps")
    # What a delivery whose checks all passed still lacks, in the summary's words.
    lacking = ([_left_out_words(left)] if left.get("unverified") else []) + (
        [slower] if slower else []) + ([unjoined] if unjoined else []) + (
        ["delivery checks not run: %d the owner excluded since they cannot be executed here" % len(excluded)]
        if excluded else []) + (
        [without_gpu] if starved else []) + (
        ["installation checks not run: %d the owner excluded since they cannot be executed here" % len(skipped)]
        if skipped else [])
    result_url = None
    publication_status = "not_requested"
    # A fork (see job_debug.fork) is a private debugging copy: it never publishes or exports.
    fork = bool(config.get("fork_of"))
    if fork:
        config = {**config, "publish_remote": None, "report_repository": None}
    publishable = status == "succeeded"
    if config["publish_remote"] and not publishable:
        publication_status = ("blocked_unresolved_failures" if unresolved
                              else "blocked_performance" if slower and not failed
                              else "blocked_missing_installation"
                              if not failed
                              and installation.get("status") == "not_configured"
                              else "blocked_verification_gaps")
    size = _size(report)
    unresolved_total = ex._failure_count(unresolved)
    unresolved_checks = sum(failure["check"] is not None for failure in unresolved)
    summary = (ex._STOP_TEXT[stop] + "; " + ex._unresolved_phrase(unresolved)
               + ". The candidate with the fewest failures is delivered for review."
               if status == "delivered_with_failures" else
               "Selected checks and installation passed. Code size is reported separately; functional repairs may exceed the initial size target." if status == "succeeded"
               else "Behavior acceptance passed; the source/configuration token target was not met. The checked candidate is preserved."
               if repair["behavior_accepted"] and report.get("budget_status") == "unmet"
               else "Delivered with gaps (" + "; ".join(lacking) + "); no full preservation claim is made."
               if status == "completed_with_gaps" and lacking and report.get("status") == "checks_passed"
               and acceptance.baseline_ready(plan, baseline) and ledger_complete
               and (installation.get("status") == "passed" or skipped)
               else "Candidate artifacts are available with verification gaps; no full preservation claim is made."
               if status == "completed_with_gaps"
               else "Behavior acceptance passed, but other delivery requirements did not; the behavior-accepted candidate is preserved."
               if repair["behavior_accepted"]
               else "The candidate did not satisfy all required checks or measurement requirements.")
    if status == "completed_with_gaps" and left.get("unverified") and _left_out_words(left) not in summary:
        # Another gap chose the sentence (no installation check, the default; a size target). The tests
        # nothing verified are a gap of their own, which a controller job's summary names beside the
        # others (_summary): the owner reads the summary on the run page, so it is said here too.
        summary += " One of the gaps: " + _left_out_clause(left) + "."
    if status == "completed_with_gaps" and slower and slower not in summary:
        summary += " One of the gaps: " + slower + "."  # and for the performance the candidate did not hold
    if status == "completed_with_gaps" and unjoined and unjoined not in summary:
        summary += " One of the gaps: " + unjoined + "."  # and for a name kept code imports that is gone
    if status == "completed_with_gaps" and starved and without_gpu not in summary:
        summary += " One of the gaps: " + without_gpu + "."  # and for the delivery checks that got no GPU
    result = {"summary": summary, "branch": config["branch"], "budget_status": report.get("budget_status", "unverified"),
              "verification_status": report.get("status", "unverified"), "size": size, "attempts": attempt,
              "size_target_policy": "advisory",
              "obligations_complete": ledger_complete, "installation": ex._installation_summary(installation)}
    if stop:
        result.update(stop_reason=stop, stalled_rounds=final_progress.get("stalled_rounds"),
                      best_attempt=final_progress.get("best_attempt"), unresolved_total=unresolved_total,
                      unresolved_checks=unresolved_checks)
    if exit_code:  # The checks decided; the runner's own status (runner.json) is only a warning.
        result["warnings"] = {"runner_exit_code": exit_code}
    result["rewrite_progress"] = report["rewrite_progress"]
    result["mode"] = "rewrite"
    result["capability_scope"] = "selected" if plan["selection"]["removed"] else "all_declared"
    result["scope_policy"] = "explicit"
    _result_details(ctx, config, job_dir, plan, head, result, report, measured, judged)
    _original_checks(job_dir, plan, result)
    _replayed(ctx, plan, result)
    # Pushed once the replay, which takes long, has ended: a delivery stopped during it has published nothing.
    if publishable and config["publish_remote"]:
        result_url = _push(config, head)
        publication_status = "published"
    if judged is not None:
        result["performance"] = judged
    result["publication_status"] = publication_status
    result["repair"] = {"policy": repair["policy"], "reason": repair["reason"],
                        "max_attempts": repair["max_attempts"], "completed_repairs": ex._progress(config)["repair_attempts"],
                        "failed_checks": [check["id"] for check in repair["failed_checks"]],
                        "failed_capabilities": repair["failed_capabilities"],
                        "unverified_checks": len(repair["unverified_checks"])}
    result["report_site"] = ex._deliver_report_site(
        config, reported_verification(report, result), installation, mapping_attempt=delivered_attempt,
        structure_index=reported_structure_index(job_dir, result.get("structure_index")))
    bundle = _bundle(job_dir, report)
    if bundle is not None:
        result["verification_bundle"] = bundle
    if result_url:
        result["url"] = result_url
    if status in {"succeeded", "completed_with_gaps", "delivered_with_failures"} and not fork:
        ex._export_delivery(config, head, status)
    # The loop ends only once the decision allows no retry; a resume cannot add
    # attempts or optimizations, so a terminal result is never resumable.
    ex._event(job_dir, "completed" if status == "delivered_with_failures" or not failed else "failed", summary,
              status=status, result=result, resume_available=False)
    return {"outcome": status, "attempt": delivered_attempt, "stop_reason": stop,
            "publication_status": publication_status}


def _result_details(ctx, config, job_dir, plan, head, result, report, measured, judged, baseline=None):
    """What both deliveries (_adopted, deliver_current) say in ``result`` once its first keys stand, in this
    order: a call may read what an earlier one wrote, and the order is that of the result's keys and of the
    events. ``report``: the verification the result is made from; ``measured``: the candidate's performance
    comparison (None: none) and ``judged`` its public numbers; ``baseline``: the original baseline the
    delivered comparison used, which only a controller job's delivery knows (_untested)."""
    _source_reference(job_dir, result)
    _draft_lending(config, result, ctx.state)
    _pair(config, result)
    _runtimes(config, result)
    _assertion_values(job_dir, result)
    _carried(plan, result)
    _carry_candidates(config, job_dir, plan, result)
    _untested(job_dir, plan, result, baseline)
    _edition(job_dir, plan, result)
    _carried_imports(config, job_dir, plan, result)
    joins.delivered(config, job_dir, plan, result)
    suggest.delivered(config, job_dir, plan, result, measured, judged, ctx.state)
    _trial(config, job_dir, result)
    _scope_drift(ctx, plan, head, result)
    _lacks(ctx, plan, head, result)
    _structure(config, plan, result)
    _structure_index(job_dir, plan, result)
    _signature_changes(report, result)
    _not_criteria(plan, report, result)


def _performance_gap(config, measured, judged):
    """The words of the gap of performance (performance_not_preserved, performance_not_measured) for
    a delivery whose candidate's comparison is ``measured`` (None: none) and whose public numbers
    are ``judged`` (_performance; None for a job that does not judge performance): never a failure.
    Nothing (falsy) where there is no such gap: the comparison passed, the job does not judge
    performance, its project declares none, or nothing of what it declares was owed a measurement,
    so that nothing was to be held (performance_evidence.gap)."""
    name = performance_evidence.gap(config, measured) if judged is not None else None
    return name is not None and _gap_words(
        name, performance_evidence.gap_detail(config, measured, judged["repairs"]["used"]))


def _performance(ctx, plan, record, progress):
    """result.performance for a delivery: the public numbers of the frozen benchmarks, of the
    comparison bound to the delivered candidate (``record``; None for none) and of the repairs the
    job spent on performance. None for a job that does not judge performance."""
    if not performance.enabled(ctx.config):
        return None
    try:
        contract = performance.contract(ctx.job_dir)
    except ValueError:  # no contract to count from; the comparison's record says why nothing was measured
        contract = None
    return performance_evidence.public(ctx.config, plan, record, contract, progress)


def _code_quality(ctx, plan):
    """Owner-only, saved with a delivery: what the delivered size is made of beside the total
    (code_quality.delivery_record). A delivery never waits on it: what cannot be measured is said."""
    from ..code_quality import delivery_record
    from ..code_size import _tokenizer, measure_code_size
    try:
        delivered = measure_code_size(ctx.worktree, original=plan["size_measurement"])
        record = delivery_record(Path(plan["root"]), plan["size_measurement"], ctx.worktree, delivered, _tokenizer())
        # How much of the delivered code is the original line for line, function by function, with
        # the two values the job marked by and how many saves it might refuse over them (none unless
        # its owner said so): the owner's to read, and the delivery's report states it.
        from .. import original_overlap
        overlap = original_overlap.owner_record(ctx.config, original_overlap.measure(
            ctx.config, ctx.worktree, delivered["inventory"]))
        if overlap is not None:
            record["original_overlap"] = {**overlap, "max_rewrites": original_overlap.setting(ctx.config)["max_rewrites"]}
    except (OSError, ValueError, RuntimeError, KeyError, LookupError) as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise  # the worker's own stop (its watchdog's, a hold) raised while the delivery was measured: no failure of it
        record = {"schema_version": 1, "status": "unavailable", "reason": type(error).__name__}
    ex._save(ctx.job_dir / "code-quality.json", record)


def _signature_changes(report, result):
    """Say in a delivery's result how many public names changed their signature or place, and in how
    many capabilities (the comparison's static count): something for the owner to confirm, by number."""
    from ..graph_contract import enabled
    changed = (report.get("contract_validation") or {}).get("signature_changes_by_capability") or []
    # Not for a graph-contract manifest: there only the external contract fixes names and places.
    if changed and not enabled((report.get("plan") or {}).get("manifest")):
        result["signature_changes"] = {"capabilities": len(changed),
                                       "public_names": sum(item.get("public_names", 0) for item in changed)}


def _not_criteria(plan, report, result):
    """Say in a delivery's result which retained checks were no criteria for it, by alias and why
    (repair_policy.NOT_CRITERIA): the original itself failed them or ran them unstably, so no
    candidate was judged by them. Absent when every retained check was a criterion."""
    aside = ex.classify_verification_failures(plan, report).get("not_criteria") or []
    if aside:
        result["not_criteria"] = {"checks": len(aside),
                                  "by_reason": {reason: sorted(item["id"] for item in aside if item["reason"] == reason)
                                                for reason in sorted({item["reason"] for item in aside})}}


def _carried(plan, result):
    """Say in a delivery's result what the verifier carried into the candidate unchanged (the
    manifest's carry): how many files and bytes are in the delivery that no author wrote and that
    neither side of the size comparison counts, and the capabilities the manifest declares carried
    with the reason of each (capabilities.carried_report). Absent when nothing is carried."""
    from ..capabilities import carried_paths, carried_report
    # Of this selection: a carried file of a capability that was left out is not in the delivery.
    names = set(carried_paths(plan, measured=True))
    carried = [entry for name, entry in plan.get("size_measurement", {}).get("excluded_files", {}).items()
               if entry.get("category") == "carried" and name in names]
    if carried:
        result["carried_files"] = {"files": len(carried), "bytes": sum(entry.get("bytes", 0) for entry in carried)}
        # Why, where the manifest says it (carried_capabilities): the capabilities carried for want of a valid
        # test apart from those their owner chose to keep. Ids and reason codes: the owner's notes stay private.
        try:
            declared = carried_report(plan, root=plan["root"])
        except (OSError, KeyError, TypeError, ValueError):
            declared = carried_report(plan)
        if declared and declared["capabilities"]:
            result["carried_files"].update({key: declared[key] for key in (
                "capabilities", "without_valid_test", "by_choice", "by_rule", "for_scope", "files_without_reason")
                if key in declared})
        # Why each file is kept, in files and tokens for each reason, and the capabilities that hold a file the
        # rule kept or the owner named, also where such a capability is kept only in part (before, a reason
        # reached the result for a wholly kept capability alone); and the manifest's carried files that went
        # with what the selection left out.
        result["carried_files"].update({key: declared[key] for key in ("by_reason", "left_out") if declared and key in declared})
        result["carried_files"].update({key: declared[key] for key in ("without_valid_test", "by_choice", "by_rule", "for_scope")
                                        if declared and declared.get(key)})
        _repository_size(plan, result, len(carried), names)


def _carry_candidates(config, job_dir, plan, result):
    """Say in a delivery's result, and in one event, what of the delivered edition could have been
    kept as the original's and was not: ``carry_candidates``, the groups the rule that finds
    device kernel code names (keep_rule.survey, by the recipes' declared inputs: what
    ``carry=auto`` would have kept, the other compiled code, kernels for the processor, and files
    that use a library no table knows), each ``{"paths", "files", "tokens", "kind", "by_rule",
    "capabilities", "hint"}`` as a conversion's report lists them. Without it a run whose
    compiled code was rewritten, or failed on it, ended with nothing that said the code could
    have been kept by one word of its owner. A group is named as far as it is still true here
    (keep_rule.candidates, of the selection): not what the job carried, and not a group of which
    every file went with a capability the selection left out. Nothing is said where there is
    none. A tree the rule cannot read, or not in its time, delays nothing: the result then has
    ``carry_candidates_unavailable`` with why (keep_rule.TIME_LIMIT, NOT_READ) and no list."""
    from .. import keep_rule
    listed, unread = keep_rule.candidates(plan, keep_rule.recipe_inputs(config), selected=True)
    if unread:  # the list is missing, not empty: said, so that nobody reads "no candidate" from its absence
        result["carry_candidates_unavailable"] = unread
    if not listed:
        return
    result["carry_candidates"] = listed
    kinds, files = {}, sum(item["files"] for item in listed)
    for item in listed:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    ruled = sum(item["by_rule"] for item in listed)
    ex._event(job_dir, "verifying", "Code of this edition that could have been kept as the original's and was not: "
              + str(len(listed)) + (" group" if len(listed) == 1 else " groups") + " (" + str(files)
              + (" file, " if files == 1 else " files, ") + str(sum(item["tokens"] for item in listed)) + " tokens; "
              + ", ".join(kind + " " + str(count) for kind, count in sorted(kinds.items())) + ")"
              + ("; carry=auto keeps " + str(ruled) + " of them" if ruled else "")
              + ". The result's carry_candidates names each with the path to give under carry= and what it is. Kept "
              "code is put into every candidate unchanged and no author writes it.",
              event_codes=["carry_candidates"])


def _repository_size(plan, result, files, names=None):
    """Beside the job's own size figure (``size``: what authors wrote against the original of it,
    with the carried files on neither side), the whole repository's: ``repository_size``, the same
    two numbers with the tokens of the carried files on both sides, since the delivery holds them
    as the original does. A job that carries much shows a strong reduction of its own while the
    repository shrinks far less (47.20% against 38.15% retained in one record), and the first
    number alone reads as the second. ``carried_files`` and ``counted_files`` say how many files
    are carried and how many of them could be counted (a binary resource holds no tokens: where
    the two differ the repository's figure leaves those out, as the job's does). ``names``: the
    carried files of this selection, which alone are counted. Absent where
    nothing is carried, where the size is not in tokens, or where the original cannot be read."""
    from ..code_size import carried_tokens
    size = result.get("size") or {}
    if size.get("metric") != "tokens" or type(size.get("baseline_tokens")) is not int or type(size.get("total_tokens")) is not int:
        return
    try:
        counted = carried_tokens(plan["root"], plan.get("size_measurement"), names)
    except (OSError, KeyError, TypeError, ValueError):
        counted = None
    if not counted:
        return
    from ..capabilities import repository_figure
    result["repository_size"] = {
        **repository_figure(size["baseline_tokens"], size["total_tokens"], counted["tokens"]),
        "carried_tokens": counted["tokens"], "carried_files": files, "counted_files": counted["files"]}


def _trial(config, job_dir, result):
    """Say in a delivery's result what the trial before the review found, where the job's state
    holds one of the commit the job started from and of the manifest its owner reviewed
    (check_trial.latest): counts only (check_trial.counts), since a result is public and the
    trial's findings name modules, checks and what tests printed. Absent without such a trial:
    none was made, or it was of another commit, repository (a draft job's clone has none) or
    manifest (one that was changed after the trial: the trial tried another plan), or it was made
    after the job was submitted (the time of the job's first event: another review of the same
    commit and manifest tried again while this job ran)."""
    from ..check_trial import counts, latest
    try:
        submitted = ex._read(Path(job_dir) / "public.json")["events"][0]["time"]
        found = latest(Path(job_dir).parent.parent, Path(config["root"]).resolve(), config["base_commit"],
                       config["selection"]["manifest_sha256"], before=submitted)
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return
    if found:
        result["trial"] = counts(found)


CARRIED_IMPORTS = "carried-imports.json"  # in the job directory: the import probe of the delivered candidate's carried modules


def _carried_imports(config, job_dir, plan, result):
    """Probe whether the carried Python modules of the delivered candidate still import beside what
    the authors wrote, held against the original (check_trial.carried_imports: a module that does
    not import in the candidate is imported the same way in the plan's commit, which the
    candidate's repository holds), and say it: the whole answer, which names the modules and what
    each import said, is the job's private record (CARRIED_IMPORTS); the result has counts, the
    capabilities whose carried modules import in the original and not in the candidate, and what
    the probe guards (``carried_files.import_probe``); and one event says such a failure, with
    those capabilities. A module that does not import in the original either is counted apart
    (``not_imported_on_original``: what a capability carried as not importable, as needing a GPU
    or as compiled code looks like here) and is no failure, and one the original could not be
    asked about is ``not_compared``. A carried capability without a valid test has no check that
    would show it, and its delivery has gaps whatever the probe says: the probe adds which
    carried code is broken, never a pass. Nothing here keeps a delivery from being made: a probe
    that cannot run is not tried."""
    if "carried_files" not in result:
        return
    from ..check_trial import carried_imports
    try:
        worktree = ex._job_worktree(config)
        found = carried_imports(plan, worktree, repository=worktree)
    except ex.WORKER_STOPS:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
        return
    if found is None:
        return
    ex._save(Path(job_dir) / CARRIED_IMPORTS, found)
    broken = sorted({entry["capability"] for entry in found["not_imported"] if entry.get("capability")})
    result["carried_files"]["import_probe"] = {
        "status": found["status"], "modules": found["modules"], "imported": found["imported"],
        "not_imported": len(found["not_imported"]),
        **{key: len(found[key]) for key in ("not_imported_on_original", "not_compared") if found[key]},
        "not_probed": found["not_probed"],
        **({"capabilities": broken} if broken else {}), "guards": found["guards"]}
    if found["not_imported"]:
        count = len(found["not_imported"])
        ex._event(job_dir, "verifying", str(count) + (" carried module does" if count == 1 else " carried modules do")
                  + " not import in the delivered candidate" + (" (of " + ", ".join(broken[:5]) + ")" if broken else "")
                  + ": " + ("it imports" if count == 1 else "each of them imports") + " in the original, here, with the "
                  "same interpreter and environment, so the original's code that was carried uses a name that the "
                  "rewritten code no longer has. The job's " + CARRIED_IMPORTS + " names each module and what its "
                  "import said. The probe finds a name that is gone, not one that is still there and behaves differently.",
                  event_codes=["carried_modules_not_importable"])


def _untested(job_dir, plan, result, baseline=None):
    """Say in a delivery's result which selected capabilities have no valid test and what became
    of them (freeze.untested_capabilities): ``carried`` (in the delivery as the original's:
    carried, not verified by a valid test) apart from ``rewritten`` (in the delivery as an author
    wrote them, with nothing that verifies them), and the manifest's ``policy`` for such
    capabilities. ``baseline``: the original baseline the delivered comparison used, which a
    controller job's delivery gives with the plan of its requirements now. Such a job captures
    again after its seal (an owner's authorization appended a check that is a valid test of a
    leaf), and the sealed baseline, which is read without one (a fixed job's is final), still
    listed that leaf as verified by nothing. Absent when every selected capability has a valid
    test, and where the baseline cannot be read. Beside it, ``validated_by_withheld_product``
    (only where there are any): the selected capabilities that count as tested by checks which
    only fail when the built product is withheld (freeze.weakly_tested_capabilities).

    The same baseline settles ``carried_files.without_valid_test``. What _carried put there is the
    manifest's word from before the review (a reason of capabilities.WITHOUT_TEST: its owner
    expected no valid test; not owner_choice, kept_by_rule or needed_by_scope, which are the
    owner's choices and stay under ``by_choice``, ``by_rule`` and ``for_scope``). Where the baseline holds a verdict on the leaves' tests, the list keeps only
    the capabilities that verdict leaves without a valid test, which are then under ``carried``
    here too: one job listed a capability there whose tests the same job had found valid, and had
    no ``untested_capabilities`` at all. A capability the list loses stays in
    ``carried_files.capabilities`` with its declared reason. Without a verdict (the job validates
    no leaf tests) nobody measured it, and the manifest's word stands."""
    from .. import untested
    from .freeze import untested_capabilities, weakly_tested_capabilities
    try:
        held = baseline if baseline is not None else ex._read(Path(job_dir) / "baseline-result.json")
        found = untested_capabilities(plan, held, untested.read(job_dir))
        weak = weakly_tested_capabilities(plan, held)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if found:
        result["untested_capabilities"] = found
    if weak:
        # Beside them, and none of them: the capabilities whose only valid tests are by the weaker knockout.
        result["validated_by_withheld_product"] = weak
    declared = (result.get("carried_files") or {}).get("without_valid_test")
    if declared and isinstance(held.get("leaf_coverage"), dict):
        result["carried_files"]["without_valid_test"] = [name for name in declared if name in ((found or {}).get("carried") or ())]


def _dropped_paths(job_dir, plan):
    """The files that are not in this edition because their capability could not be verified here,
    sorted: those only capabilities own that the host left out before the review for that reason
    (the manifest's dropped_capabilities, as far as the selection leaves them out) and those the
    job left out at the end of its freeze (untested.RECORD). What a reader of the delivery is told
    of them is ``dropped_capabilities``, so the comparison of what a delivery lacks passes over
    them."""
    from .. import untested
    # Read as far as the plan holds it: this list only spares a reader rows, and a plan that lacks a part of
    # it (a caller's own, an older one) is compared whole, never refused for it.
    selection = plan.get("selection") or {}
    kept, stays = set(selection.get("kept") or ()), set(selection.get("retained_files") or ())
    named = {entry.get("capability") for entry in (plan.get("manifest") or {}).get("dropped_capabilities") or ()
             if isinstance(entry, dict)}
    before = {path for node in plan.get("capabilities") or () if node.get("id") in named and node["id"] not in kept
              for path in node.get("files") or () if path not in stays}
    return sorted(before | {path for entry in (untested.read(job_dir) or {}).get("dropped") or ()
                            for path in entry.get("paths") or ()})


def _edition(job_dir, plan, result):
    """Say in a delivery's result what this edition does not hold because it could not be verified
    here, and what its size figure is made of.

    ``dropped_capabilities``: each capability that was left out for want of verification, with its
    reason and the reason's group, when it was left out (``before_submit``: by the host, the
    manifest's dropped_capabilities; ``freeze``: by the job, untested.RECORD), how many files it
    alone owned and their tokens in the original. Absent when there is none: a capability its user
    deselected is no such entry.

    ``size_parts``, where something was dropped so or is carried: ``rewritten`` (the tokens of
    the selected, uncarried part of the original, and what the delivery holds for them), ``dropped``
    (the tokens that are gone because those capabilities are not in this edition, and how many
    capabilities) and ``carried`` (the tokens and files kept unchanged). The job's ``size`` holds
    the whole original against the delivery, so that code which is merely left out read as
    compression: 332 tokens against 16 in a job that rewrote 23 of them and dropped 309."""
    from .. import untested
    from ..capabilities import dropped_report
    settled = untested.read(job_dir) or {}
    dropped = sorted([*dropped_report(plan), *({**entry, "when": "freeze"} for entry in settled.get("dropped") or ())],
                     key=lambda entry: entry["capability"])
    if dropped:
        result["dropped_capabilities"] = [{key: entry[key] for key in ("capability", "reason", "group", "when", "files", "tokens")}
                                          for entry in dropped]
    size, carried = result.get("size") or {}, result.get("carried_files")
    if not (dropped or carried) or size.get("metric") != "tokens" or type(size.get("total_tokens")) is not int:
        return
    whole = (result.get("repository_size") or {}).get("baseline_tokens")
    result["size_parts"] = {
        "rewritten": {"original_tokens": plan["selection"]["total_tokens"], "delivered_tokens": size["total_tokens"]},
        "dropped": {"tokens": sum(entry["tokens"] for entry in dropped), "capabilities": len(dropped)},
        "carried": {"tokens": whole - size["baseline_tokens"] if type(whole) is int and type(size.get("baseline_tokens")) is int
                    else 0, "files": (carried or {}).get("files", 0)}}


SCOPE_DRIFT = "scope-drift.json"  # in the job directory: the files of removed capabilities a delivery holds


def _scope_drift(ctx, plan, head, result):
    """Say in a delivery's result whether the delivered candidate holds files that the selection
    left out: files of the original that only removed capabilities own, found again at the same
    path in the commit ``head`` (scope_check.scope_drift). An author who is asked to repair a
    check that needs a removed capability can only write that capability back, and the delivery
    is then wider than the scope its owner chose: nothing refuses it, and this says it. The result
    holds how many files and of which capabilities; the paths are the owner's, in the job's
    SCOPE_DRIFT record. What the verifier itself keeps in every candidate is no drift: a carried
    file, and a file the seal protects (a test module a check runs by name). Absent, with no
    record, when there is none; a file written again under another name is not found.

    No delivery fails for this listing. A commit whose files Git does not list says nothing, and
    the delivery is what it was: Git's own words for it (ex._git raises them as a RuntimeError,
    and they name object files and worktrees of this machine) go nowhere. Two things can then
    stand that the texts do not promise, both only where the job's directory cannot be written:
    a record that cannot be written leaves the result with its counts and no record of the
    paths; and a record an earlier, interrupted delivery wrote stays where it cannot be removed
    and this delivery writes none over it (it found no such file, or could not list the commit)."""
    from .. import scope_check
    from ..source_reference import sealed
    record = ctx.job_dir / SCOPE_DRIFT
    try:
        record.unlink(missing_ok=True)  # one an earlier, interrupted delivery wrote describes no delivery
    except OSError:
        pass  # written over below where this delivery has such files
    try:
        names = ex._git(ctx.worktree, "ls-tree", "-r", "-z", "--name-only", head).stdout.decode().split("\0")
    except (OSError, RuntimeError, subprocess.SubprocessError, UnicodeError):
        return  # a list that cannot be read says nothing; the delivery is what it was
    kept_by_seal = sealed(ctx.job_dir) or {}
    held = {*kept_by_seal.get("protected_files", ()), *kept_by_seal.get("frozen_test_modules", ())}
    drift = scope_check.scope_drift(plan, [name for name in names if name not in held])
    if drift is not None:
        result["scope_drift"] = {"files": len(drift["files"]), "capabilities": drift["capabilities"]}
        try:
            ex._save(record, drift)
        except (OSError, ValueError):
            pass  # the paths are then in no record; the delivery says how many, and of which capabilities


LACKS = "delivery-lacks.json"  # in the job directory: every row of what a delivery lacks against the original


def _lacks(ctx, plan, head, result):
    """Say in a delivery's result what the delivered commit ``head`` lacks against the original
    (``lacks``, delivery_lacks.compare): the selected files with no file at the same path, the
    module paths that are gone, the public names that are defined nowhere and that nothing kept
    uses, those of them the contract names, and the functions that make fewer decisions on
    hardware or platform markers (each to be looked at, none a finding), and the original's other
    files (a README, a licence, examples, data, configuration) that the delivery has no file for,
    with how many of that kind differ; and the notes of what such a static list is and is not.
    Each list holds its first rows (delivery_lacks.shown: LIMIT,
    with ``omitted``), and names no file outside the selection. For an original that has Git
    submodules, ``submodules`` says how many of their entries the delivery carries and names any
    it has not (submodules_held). Where there is any row, the job's
    LACKS record holds every one, with the files that use a name that is gone, and one event says
    the counts. A comparison that gave no answer says so and why (``status`` not_computed).

    A record for the owner: no status, gap or publication reads it, and no author is shown it.
    Nothing here keeps a delivery from being made: the comparison parses code that nobody here
    wrote, so whatever it raises but the worker's own stop is "not computed", and a record that
    cannot be written leaves the result with its rows. A record an earlier, interrupted delivery
    wrote describes no delivery and is removed first."""
    from .. import delivery_lacks
    record = ctx.job_dir / LACKS
    try:
        record.unlink(missing_ok=True)
    except OSError:
        pass  # written over below where this delivery has rows
    try:
        # Without the files of the capabilities that are not in this edition because nothing here could
        # verify them: the result names those apart (dropped_capabilities), and they are no loss to look for.
        found = delivery_lacks.compare(plan, ctx.worktree, head, ignore=_dropped_paths(ctx.job_dir, plan))
    except ex.WORKER_STOPS:
        raise
    except Exception:  # a record for the owner never fails the delivery it describes
        found = delivery_lacks.not_computed("failed")
    result["lacks"] = delivery_lacks.shown(found)
    # The entries of the original's Git submodules are no files, so no list above speaks of them: how many
    # the delivery carries at the original's commits, and which it has not (only for an original that has any).
    try:
        held = submodules_held(ctx.worktree, ctx.config.get("base_commit") or plan.get("git_head"), head)
    except ex.WORKER_STOPS:
        raise
    except Exception:  # as above: a record never fails the delivery it describes
        held = None
    if held is not None:
        result["lacks"]["submodules"] = {
            **held, "note": "The Git submodules of the original are delivered as entries at the commits the original "
                            "pins them at, with its .gitmodules. None is fetched in a job: nothing of a submodule "
                            "was read, rewritten or verified."}
    if any((found.get("counts") or {}).values()) or found.get("other_files_changed"):
        try:
            ex._save(record, found)
        except (OSError, ValueError):
            pass  # the rows beyond the result's are then in no record; the result counts them
        ex._event(ctx.job_dir, "verifying", delivery_lacks.said(found["counts"], found.get("other_files_changed") or 0,
                                                                 found.get("compared"))
                  + " The result lists them (lacks); the job's " + LACKS + " holds every row.",
                  event_codes=["delivery_lacks"])


def reported_verification(verification, result):
    """``verification`` as the report site is made from it. Where the delivery found files of
    removed capabilities in the delivered code again (``scope_drift`` in ``result``), the report is
    told two numbers beside the verification: how many files, of how many removed capabilities
    (``scope_drift``: {"files", "capabilities"}). Counts alone: the paths stay in the job's
    SCOPE_DRIFT record and the capabilities' ids in the result. Where the job ran on more than one
    nanolize code (``runtime_history`` in ``result``, _runtimes), the report is told that history
    too, as the result has it. A delivery with neither hands the verification on as it is, and its
    report is the one it always was."""
    drift, history = result.get("scope_drift"), result.get("runtime_history")
    if not drift and not history:
        return verification
    return {**verification,
            **({"scope_drift": {"files": drift["files"], "capabilities": len(drift["capabilities"])}} if drift else {}),
            **({"runtime_history": history} if history else {})}


def _structure(config, plan, result):
    """Say in the delivery's result of a job whose manifest was bound to a structure index what the
    job read of the original's structure, and what that shows of its scopes.

    ``structure_sources``: which of its two sources the job could read (job_structure.sources: the
    import table of the original and the binding report beside the index; or the error for which
    it read none). A job that lacked one told its authors less than it could have, and nothing
    else says so to its owner.

    ``scope_references``, when there are any: the scopes of one dependency layer whose original
    files refer to each other (job_structure.scope_references: for each ordered pair the layer,
    the two scope ids, how many places and file pairs refer, whether the other refers back, and
    which source says so; no path; ``omitted_pairs`` where the list was cut). It describes the
    partition, which is cut by the declared dependencies: the scopes of one layer are taken to be
    independent, and this is where the original's code says otherwise. In a plan that says how
    it is cut, two parts of one group of capabilities may be such a pair: parts whose files
    import nothing of each other by the plan's tables lie in one layer.

    A job whose manifest has no block gets neither key."""
    from .. import job_structure
    read = job_structure.sources(config, plan)
    if read is None:
        return
    result["structure_sources"] = read
    found = job_structure.scope_references(config, plan)
    if found:
        result["scope_references"] = found


def structure_index(job_dir, plan):
    """Whether this job had a structure index, as its delivery says it in the result
    (``structure_index``): {"state", "reason"} (scope_check.structure_index). The report site
    is given the same two words and, for a job without an index, what that cost
    (reported_structure_index).

    ``bound`` when the plan's manifest carries the block of a bind. Otherwise the job's own record
    of the scope check its submission made (scope_check.JOB_RECORD in the job directory) says
    whether that check read an index: ``unbound`` where it did, ``none`` where it did not, each
    with the reason's code. ``unknown`` for an unbound manifest whose job keeps no such record,
    as when its review made no check: a delivery then says nothing (_structure_index). Nothing the
    host says enters it, and nothing of the record but the two words here: a run that went on without
    the index, or unbound, says so in what it delivers, whoever reads it."""
    from .. import scope_check
    try:
        record = ex._read(Path(job_dir) / scope_check.JOB_RECORD)
    except (OSError, ValueError):
        record = None  # no record, or none that can be read: nothing is claimed
    return scope_check.structure_index(plan.get("manifest") if isinstance(plan, dict) else None, record)


def reported_structure_index(job_dir, found):
    """``found`` (a result's ``structure_index``, or None) as the report site is given it.

    A job that ran without an index (``none``) also says there what that cost: the classes that
    the scope check of its Submit did not make for want of an index (``missing``) and the ones it
    made from the import table alone (``reduced``), under ``without_index``, as the job's own
    record of that check names them (scope_check.JOB_RECORD: ``report.without_index``). Names of
    the check's classes and nothing else of the record. The result keeps its two words, and every
    other state goes to the report as it is: a check that read an index lost nothing."""
    from .. import scope_check
    if not isinstance(found, dict) or found.get("state") != "none":
        return found
    try:
        record = ex._read(Path(job_dir) / scope_check.JOB_RECORD)
    except (OSError, ValueError):
        return found
    report = record.get("report") if isinstance(record, dict) else None
    listed = report.get("without_index") if isinstance(report, dict) else None
    if not isinstance(listed, dict):
        return found
    cost = {key: [name for name in scope_check.CLASSES if isinstance(listed.get(key), list) and name in listed[key]]
            for key in ("missing", "reduced")}
    return {**found, "without_index": cost} if cost["missing"] or cost["reduced"] else found


def _structure_index(job_dir, plan, result):
    """Say in a delivery's result whether the job had a structure index (structure_index): the
    state and the code of the reason, which the report site is given too. Absent for a job that
    does not know, an unbound manifest whose job keeps no record of a scope check (its review
    made none, or the check could not be made): such a result is what it always was, key for
    key, and a result without the key says exactly that."""
    found = structure_index(job_dir, plan)
    if found["state"] != "unknown":
        result["structure_index"] = found


# What every result declares of its authors' access to the original: each author call is lent,
# read-only, the original's files of the capabilities it works on; a runner contract keeps the
# rest of the original away from it, no operating system boundary.
SOURCE_BOUNDARY = "original_source_lent_read_only_not_os_sandbox"


def _source_reference(job_dir, result):
    """Say in a delivery's result what its author calls were lent of the original
    (source_reference.granted: the capabilities, how many files, and call by call what was lent,
    what a limit cut and how many files the session opened): ids and counts, no path. The
    declared boundary is the same for every delivery; the record is absent when no call was lent
    a file."""
    from ..source_reference import granted
    result["source_access_boundary"] = SOURCE_BOUNDARY
    given = granted(job_dir)
    if given:
        result["source_reference"] = given


def draft_import(config, state=None):
    """The ledger's record of the draft that is in a main job's code (the artifact ``draft_import``:
    the draft job, its candidate and scopes, and ``lending``, what that job's author calls were
    lent), for the delivery's report; None for a job that took no draft.

    Only the record that the sealed import names counts, and only for an import that ended
    imported or rejected (job_tools.pair.ledger_record): an artifact that an interrupted import
    left behind, or one of a draft that was not taken, describes nothing that was delivered.
    ``state``: the job's state when the caller has read it; a job that is no main job of a pair
    has no such record and its state is not read. A record that changed since it was saved is an
    integrity error, as for any artifact."""
    from .. import pair as parts
    if parts.role(config) != "main":
        return None
    from . import pair, read_state
    return pair.ledger_record(read_state(config) if state is None else state)


LENT_CALL = ("call", "workspace", "mode", "scope", "capabilities", "files", "bytes", "omitted", "opened",
             "overlap_percent")  # what source_reference.granted says of one call: ids and counts, no path


def _draft_lending(config, result, state=None):
    """Say in a main job's delivery result what the authors of the draft it took were lent of the
    original, beside what its own author calls were lent (``source_reference``): the code a main
    job delivers was first written by its draft job's authors, so the job's own calls alone would
    understate what the authors of the delivered code could read.

    ``result["draft_import"]``: the draft job and its candidate by id, and of that job's lending
    summary what ``source_reference`` holds of this job's (``author_calls``, ``capabilities``,
    ``files`` and ``calls``: call by call what was lent, what a limit cut and how many files the
    session opened): ids and counts, no path, and nothing else of the record (not its files). It
    is the record the report reads (draft_import), so the result and the report say the same.

    Present for a main job whose import of its draft is sealed as imported, or as rejected: a
    rejected draft's files stay as the drafts of the author call that follows, so that call wrote
    over them. A draft job whose authors were lent nothing is said with zero calls. Absent for a
    single job, for a draft job, and for a main job whose import was unavailable: it wrote the
    first implementation itself, and its own calls are all there is to say."""
    record = draft_import(config, state)
    if not isinstance(record, dict):
        return
    lending = record.get("lending") if isinstance(record.get("lending"), dict) else {}
    count = lambda key: lending[key] if type(lending.get(key)) is int else 0
    calls = lending.get("calls") if isinstance(lending.get("calls"), list) else []
    result["draft_import"] = {
        "draft_job_id": record.get("draft_job_id"), "candidate_id": record.get("candidate_id"),
        "author_calls": count("author_calls"),
        "capabilities": [name for name in lending.get("capabilities") or [] if isinstance(name, str)],
        "files": count("files"),
        "calls": [{key: call.get(key) for key in LENT_CALL} for call in calls if isinstance(call, dict)]}


def _pair(config, result):
    """Say in the delivery result of a local pair's main job what kind of pair delivered it
    (``result["pair"]``: job_tools.pair.local_result). Absent for every other job."""
    from . import pair
    found = pair.local_result(config)
    if found is not None:
        result["pair"] = found


def _runtimes(config, result):
    """Say in the delivery's result of a job its owner took onto other nanolize code while it ran
    (execution's adopt_runtime) which codes it ran on before the one that delivers it
    (``result["runtime_history"]``, execution.runtime_history: for each its version, 12 hex digits
    of its digest and the time it was left, oldest first). A delivery is otherwise read as the work
    of one code: the job's configuration is not delivered, and the event that said so has long left
    the record's newest hundred when a job of hours delivers. Absent for every other job."""
    history = ex.runtime_history(config)
    if history:
        result["runtime_history"] = history


def _assertion_values(job_dir, result):
    """Say in a delivery's result how many repair calls were told what failed assertions compared, of
    how many cases and of which checks (assertion_feedback.given: counts and aliases). Absent when
    no call was told any."""
    from .. import assertion_feedback
    told = assertion_feedback.given(job_dir)
    if told:
        result["assertion_values"] = told


def _deliverable(state):
    """Why deliver cannot run now, or None: without a candidate, and in a controller job without a
    full comparison of the current code, when that comparison saw frozen inputs change, or under a
    diagnostic contract, as the delivery acceptance report would refuse it (acceptance.UNDELIVERABLE).
    A comparison that saw frozen inputs change is refused for that, the report's reason, first, under
    a diagnostic contract too (the owner's decision 25) and under the complete one, where the delivery
    itself returned it and the tools table now says it before (decision 34). A fixed job delivers on
    the decision it adopted."""
    if not ledger.head(state.progress)["candidate"]:
        return "No candidate to deliver: save one and compare it first"
    if not ledger.enabled(state.config):
        return None
    entry, report = ledger.current(state, "verification")
    if entry is None:
        return acceptance.UNDELIVERABLE["not_compared"]
    if acceptance.frozen_inputs_changed(report):
        return acceptance.UNDELIVERABLE["frozen_evidence_changed"]
    from . import contract, freeze
    if contract.whole(freeze._contract(state)[0]):
        return None
    return acceptance.UNDELIVERABLE["diagnostic"]


# What deliver(require) asks of the delivery's status before it delivers anything.
REQUIRE = {"any": "any delivery", "no_failures": "no observed failure",
           "best_reachable": "no gap a tool can still close (each gap's closable is false; a failed comparison has "
                             "it only at the limit on behavior repairs, with nothing better left to restore)",
           "succeeded": "a succeeded delivery"}


def held_gaps(report):
    """Every gap of a delivery acceptance ``report`` as a delivery its require held back returns them:
    whether it is a failure and whether a tool can still close it, and where the report's detail says
    why that is so, the checks or steps its owner excluded because they cannot be executed here
    (``excluded``), the delivery checks whose batch got no GPU (``no_gpu``) and why the original
    baseline is not the one a capture would keep now (``stale``)."""
    details = report["details"]
    return [{"gap": name, "failed": details[name]["failed"], "closable": details[name]["closable"],
             **{key: details[name][key] for key in ("excluded", "no_gpu", "stale") if details[name].get(key)}}
            for name in report["gaps"]]


def _short_of(require, status, report):
    """The gaps that keep a delivery of ``status`` (its delivery acceptance ``report``) from what
    ``require`` asks, or [] when it reaches it: any, no_failures (no gap is a failure),
    best_reachable (no gap is closable: without a cap that is succeeded; a failed comparison is
    closable, acceptance.closable, until no repair is left for it and the job has nothing better
    than the candidate, and is then delivered with) or succeeded (no gap)."""
    details = report["details"]
    if require == "any" or status == "succeeded":
        return []
    if require == "no_failures":
        return [name for name in report["gaps"] if details[name]["failed"]]
    if require == "best_reachable":
        return [name for name in report["gaps"] if details[name]["closable"]]
    return list(report["gaps"])


def _bundle(job_dir, report):
    """What a delivery's result says of the verification bundle exported when the contract was
    sealed (bundle-receipt.json; None without one): its status and digest while it is of the
    baseline the delivered comparison (``report``) used, else ``{"status": "stale"}``. A later
    contract (an owner's authorization, a diagnostic selection), an original prepared again or a
    forced capture compares with another baseline, and a CI run of the sealed bundle would verify
    the first contract's checks, so it is not offered for this delivery."""
    path = Path(job_dir) / "bundle-receipt.json"
    if not path.exists():
        return None
    receipt = ex._read(path)
    if receipt.get("baseline_id") is not None and receipt["baseline_id"] != report.get("baseline_id"):
        return {"status": "stale"}
    return {key: value for key, value in receipt.items() if key in {"sha256", "bundle_sha256", "schema_version", "status"}}


def _excluded_checks(record):
    """The owner's checks that a run of them (a ``checks`` record, or an installation's) left out
    because their owner excluded them as unrunnable here (check_executor.EXCLUDED), by name: they
    did not run, and their run's ``all_passed`` is of the others (verify._run; an installation is
    ``not_run``), so no delivery is a success without them."""
    from ..check_executor import EXCLUDED
    return [row.get("name") for row in (record or {}).get("results") or [] if row.get("reason") == EXCLUDED]


def _no_gpu_checks(record):
    """The owner's delivery checks that a run of them (a ``checks`` record) did not run because their
    batch got no GPU on a compute node (check_executor.NO_GPU), by name: like the excluded ones
    they did not run, their run's ``all_passed`` is of the others, and no delivery is a success
    without them."""
    from ..check_executor import NO_GPU
    return [row.get("name") for row in (record or {}).get("results") or [] if row.get("reason") == NO_GPU]


def _left_out_words(counts):
    """The original checks that left acceptance, in the words of a summary: how many of their test
    functions nothing verified, and how many of those use only the public interface."""
    return ("original checks not verified: %d test functions of %d original checks left acceptance at conversion, "
            "%d of them use only the public interface" % (counts["unverified"], counts["checks"],
                                                           counts["public_unverified"]))


def _left_out_clause(counts):
    """The same as a clause of its own, for a summary whose sentence another gap chose."""
    return ("%d test functions of %d original checks that left acceptance at conversion were verified by nothing "
            "(%d of them use only the public interface)" % (counts["unverified"], counts["checks"],
                                                            counts["public_unverified"]))


def _gap_words(name, detail):
    if name in performance_evidence.GAPS:  # how the comparison with the original's performance ended
        return performance_evidence.gap_words(detail)
    if name == "unresolved_unknowns":  # the questions the job's agent left blocked, counted
        return "unresolved unknowns: %d recorded as blocked and not settled" % detail["count"]
    return _left_out_words(detail) if name == original_checks.GAP else name.replace("_", " ")


def _scope_baseline(job_dir, plan, result):
    """Say in a delivery's result what the job's scope baseline found (scope_baseline.counts): how
    many checks of kept capabilities the original fails once what the selection removes is taken
    out, how many of them for the scope and the cases those lose, how many kept files cannot be
    imported in that tree or could not be read, how many places in kept code use a name of a
    removed capability and how many of those fail at import, and the removed capabilities that
    have what is missed, by id. The result holds counts and capability ids, as for the drift
    (_scope_drift): it is in the job's public record, which the job route serves whole and a
    public review relays to every visitor. Which check, which file, line and name are the
    owner's, in the job's scope_baseline.RECORD. A capability id is one the plan removes, or it
    is not said.

    A check that the delivered candidate fails only as the tree shows it failing was set aside
    by its comparison: no criterion, no repair asked for, a gap of the scope (the result's
    not_criteria and acceptance's original_coverage_incomplete name those, by alias). A check
    the record holds that a candidate fails in a way of its own stays that candidate's. Absent
    for a job that made no scope baseline."""
    from .. import scope_baseline
    record = scope_baseline.load(job_dir)
    if record is not None:
        selection = plan.get("selection") if isinstance(plan, dict) else None
        result["scope_baseline"] = scope_baseline.counts(record, selection.get("removed") if isinstance(selection, dict) else ())


def _original_checks(job_dir, plan, result):
    """Save the job's record of the original checks its conversion left out and say in the result
    what became of them: totals, and counts per check (by alias) and per capability. Absent for a
    plan without the record. Returns the record's totals, or None."""
    record = original_checks.load(job_dir, plan)
    if record is None:
        return None
    record = original_checks.save(job_dir, record)
    result["original_checks"] = original_checks.view(record)
    return record["summary"]


def _replayed(ctx, plan, result):
    """Replay the original tests that the conversion left out, on the delivered code, and say in the
    result what the replay counted (original_replay): a measure made once the delivery is decided,
    which changes nothing of it and reaches no agent of the job. The record with the names is the
    owner's (original-replay.json). Nothing for a plan without left-out checks."""
    record = original_checks.load(ctx.job_dir, plan)
    if record is None:
        return
    if original_replay.settings(ctx.config) is not None:
        ex._event(ctx.job_dir, "original_replay",
                  "Replaying the original tests that the conversion left out of acceptance on the delivered code. "
                  "The result is reported; it changes no status.")
    replayed = original_replay.replay(ctx.config, plan, ctx.job_dir, ctx.worktree, record)
    ex._save(ctx.job_dir / original_replay.FILE, replayed)
    result["original_replay"] = original_replay.view(replayed)


def _summary(status, report, unresolved):
    """One public sentence for the delivery: its status in words, and the gaps or failures by name."""
    if status == "succeeded":
        return ("Selected checks and installation passed. Code size is reported separately; functional repairs may "
                "exceed the initial size target.")
    if status == "completed_with_gaps":
        return ("Delivered with gaps (" + ", ".join(_gap_words(name, report["details"][name]) for name in report["gaps"])
                + "); no full preservation claim is made.")
    # The comparison's failures are counted (as plugin words them); the other failures are named.
    other = [name.replace("_", " ") for name in report["gaps"] if report["details"][name]["failed"]
             and not (unresolved and name in {acceptance.COMPARISON, acceptance.RETAINED})]
    return "Delivered for review with failures: " + "; ".join(
        ([ex._unresolved_phrase(unresolved)] if unresolved else []) + other) + "."


REVIEWS = 50  # the reviewers' reports a delivery's result lists, the newest


def _reviews(ctx, candidate):
    """The reviewers' reports on record (run_agent and run_workspace_agents with role reviewer), oldest
    first and at most the newest REVIEWS, as a delivery of ``candidate`` lists them for the owner:
    each one's artifact, how many findings it holds, whether it is about the delivered code
    (``delivered_code``) and the candidate that holds the drafts it read (``candidate``: the
    delivered one where it is about that, else the first one saved from those drafts, None when
    none was or it cannot be told).

    A reviewer reads drafts, and the job's current candidate while it ran says nothing of them: a
    review made between an author call and its save read the next candidate's code, and one made
    before a repair read code the delivery no longer holds. So a report is about the delivered
    code when the drafts its call left (its receipt's ``generated_sha256``) are the ones the
    delivered candidate was saved from (the digest of its archive's files, the same record of the
    same files). A reviewer that changed files read drafts nobody can name afterwards (its changes
    were discarded and the call rejected), and so did one whose receipt holds no digest:
    ``delivered_code`` is None then. Ids and counts only: what a reviewer wrote stays in the
    artifact, which is the owner's to read (nanolize job-state JOB --artifact ID)."""
    history, index = ctx.state.history, ledger.index(ctx.state.history)
    reports = [item for item in index if item["kind"] == "review"][-REVIEWS:]
    if not reports:
        return []
    drafts = {item["id"]: records.digest(item["archive"]["files"]) for item in ledger.candidates(ctx.state)
              if isinstance((item.get("archive") or {}).get("files"), dict)}
    # Each reviewer call's receipt, by its operation and, for a call in a workspace, that workspace.
    seen, receipts = {item["seq"] for item in reports}, {}
    for item in index:
        if item["kind"] == "agent" and item["seq"] in seen:
            receipt = ledger.get(ctx.job_dir, history, item["id"])
            receipts[item["seq"], receipt.get("workspace_id")] = receipt
    listed = []
    for item in reports:
        report = ledger.get(ctx.job_dir, history, item["id"])
        receipt = receipts.get((item["seq"], report.get("workspace_id"))) or {}
        counts = (receipt.get("changes") or {}).get("counts")
        read = receipt.get("generated_sha256") if isinstance(counts, dict) and not any(counts.values()) else None
        delivered = None if read is None else read == drafts.get(candidate)
        listed.append({"artifact": item["id"], "findings": len(report.get("findings") or []),
                       "candidate": candidate if delivered else next(
                           (key for key, digest in drafts.items() if read is not None and digest == read), None),
                       "delivered_code": delivered})
    return listed


def _committed(ctx, checkpoint, candidate):
    """The commit of ``candidate``, which the export and the push ship, once the validated
    checkpoint shows that its sealed tree, which the evidence observed, is exactly that commit:
    no tracked change and no untracked resource. Anything else would ship other bytes than were
    observed, so it is an integrity error."""
    tree = checkpoint["candidate_tree"]
    commit = next(item["commit"] for item in ledger.candidates(ctx.state) if item["id"] == candidate)
    names = ex._git(ctx.worktree, "ls-tree", "-r", "-z", "--full-tree", "--name-only",
                    tree["head"]).stdout.decode().split("\0")
    if tree["head"] != commit or not tree["tracked_clean"] or set(tree["files"]) - set(names):
        raise ex.CheckpointInvalid("The job's sealed worktree is not the commit of " + candidate + "; nothing is "
                                   "delivered")
    # A Git submodule is no file of any capability: every one the original holds is delivered as it is held
    # there, an entry at the same commit, whatever was selected, and no candidate has one of its own.
    held = submodules_held(ctx.worktree, ctx.config["base_commit"], commit)
    if held is not None and (held["gone"] or held["moved"] or held["added"]):
        raise ex.CheckpointInvalid(
            "The Git submodules of " + candidate + " are not the original's (" + "; ".join(
                word + ": " + ", ".join(held[key][:5]) for key, word in (
                    ("gone", "no entry for"), ("moved", "kept at another commit"), ("added", "not in the original"))
                if held[key]) + "); nothing is delivered")
    return commit


def submodules_held(repository, original, delivered):
    """What the commit ``delivered`` holds of the Git submodules of the commit ``original``, both read
    out of ``repository`` (a job's candidate worktree), or None where neither commit has one:
    ``original`` (how many the original has), ``delivered`` (how many of them the delivery holds at
    the same commit), and the paths that are ``gone`` (no entry), ``moved`` (an entry at another
    commit) and ``added`` (an entry the original does not have), each sorted. A submodule is no
    file: nothing of one is read, and what is compared is the entry of the commit. Where Git does
    not say what a commit holds, that is a RuntimeError with the reason, never "none"."""
    before = ex.submodule_entries(repository, original, strict=True)
    after = ex.submodule_entries(repository, delivered, strict=True)
    if not before and not after:
        return None
    return {"original": len(before),
            "delivered": sum(after.get(name) == pinned for name, pinned in before.items()),
            "gone": sorted(set(before) - set(after)),
            "moved": sorted(name for name in set(before) & set(after) if before[name] != after[name]),
            "added": sorted(set(after) - set(before))}


@tool("deliver", "deliver", "Deliver the current candidate on the evidence of its code, with your reason. Its "
      "status (succeeded, completed_with_gaps or delivered_with_failures) is the delivery acceptance report's, whose "
      "gaps are recorded and whose failures are listed for the owner, as are the questions left open or blocked "
      "(record_unknown) and the reviewers' reports. When no candidate is selected it selects the "
      "current one. Blocked without a full comparison of this candidate's code, under a diagnostic contract, when that "
      "comparison saw frozen inputs change, or when the status falls short of require (the gaps are returned and "
      "nothing changes). Pushes only a succeeded delivery, and only to the remote the owner authorized.",
      params={"reason": {"type": "string", "minLength": 1, "maxLength": 2000},
              "adopt": {"type": "boolean", "default": False,
                        "description": "Fixed jobs only: deliver as the adopted decision says, with the status "
                                       "plugin's repair policy gives the candidate."},
              "require": {"type": "string", "enum": list(REQUIRE), "default": "any",
                          "description": "What the delivery must reach, else it is blocked with its gaps and nothing "
                                         "changes: any; no_failures (no observed failure); best_reachable (every "
                                         "remaining gap has closable false; a failed comparison has it only at the "
                                         "limit on behavior repairs, with nothing better left to restore); succeeded."}},
      required=("reason",), requires=_deliverable,
      effects="write_state write_evidence optional_push optional_publish_report")
def deliver_current(ctx, reason, adopt=False, require="any"):
    """The controller's delivery: the delivery acceptance report decides (job_tools.acceptance);
    plugin's kernel renders the result page and report site and makes the delivery copy. A fixed
    job delivers what its adopted decision says (_adopted).

    ``require`` is checked on the status the report gives before anything changes: one that falls
    short is returned blocked with the report's gaps. A controller job without a selected candidate
    delivers and selects the current one (with ``reason``, and ``by`` "deliver" in the state head's
    selection); one whose selected candidate is another delivers with the gap candidate_not_selected."""
    if adopt and require != "any":
        raise Refused("require is the controller's delivery's: a fixed job delivers what its adopted decision says")
    if adopt:
        if not pipeline(ctx.config):
            raise Refused("Only a fixed job delivers on an adopted decision; a controller job's delivery acceptance "
                          "report decides")
        problem = _adopted_deliverable(ctx.state)
        if problem:
            raise Refused(problem)
        return _adopted(ctx)
    config, job_dir = ctx.config, ctx.job_dir
    fork = bool(config.get("fork_of"))
    if fork:  # a private debugging copy (see job_debug.fork): it never publishes or exports
        config = {**config, "publish_remote": None, "report_repository": None}
    plan, evidence, found = acceptance.bound_artifacts(ctx)
    # No candidate selected yet: this delivery selects the current one (sealed with the delivery below), and
    # the selection says so (by), with the delivery's reason as its own.
    chosen = ({"id": evidence["binding"]["candidate"], "reason": reason, "by": "deliver"}
              if ledger.enabled(config) and evidence["selected"] is None else None)
    if chosen:
        evidence = {**evidence, "selected": chosen["id"]}
    report = acceptance.evaluate_acceptance(config, plan, "delivery", **evidence)
    decision = acceptance.delivery(config, report)
    if decision["outcome"] == "blocked":
        return decision  # nothing rendered, copied, published or sealed
    short = _short_of(require, decision["outcome"], report)
    if short:  # nothing rendered, copied, published or sealed either
        details = report["details"]
        return {"outcome": "blocked", "require": require, "status": decision["outcome"],
                "reason": "Not delivered: require " + require + " asks for " + REQUIRE[require] + ", and this delivery "
                          "would be " + decision["outcome"] + " with " + ", ".join(
                              name + (" (failed)" if details[name]["failed"] else " (closable)"
                                      if details[name]["closable"] else "") for name in short),
                "gaps": held_gaps(report)}
    status, candidate = decision["outcome"], report["binding"]["candidate"]
    attempt = int(candidate.rsplit("-", 1)[1])
    # The delivered candidate, before its result page, report hosting, export or push.
    checkpoint = ex._validate_checkpoint(config)
    head = _committed(ctx, checkpoint, candidate)
    # Evidence of this code that was observed on another candidate (the same files, contract, revisions and
    # check environment, ledger.current): the record says which candidate and artifact each kind came from.
    reused = {kind: {"artifact": entry["id"], "candidate": entry["candidate"]}
              for kind, entry in found.items() if entry is not None and entry["candidate"] != candidate}
    progress = ex._progress(config)
    accepted = acceptance.evaluate_acceptance(config, plan, "behavior", **evidence)["outcome"] == "passed"
    verification = dict(evidence["verification"])
    installed = evidence["installation"]
    # The report site binds its evidence to the delivered commit. A comparison or installation of
    # the same files made on another candidate's commit describes this commit's bytes (same_code): it is bound to the
    # commit delivered, and only in what the pages are made from; the artifacts stay as they were observed.
    if "verification" in reused:
        verification["candidate_git_head"] = head
    if installed is not None and "installation" in reused:
        installed = {**installed, "git_head": head}
    # The counts are the job's; what the repair policy remembers (a stop, failed optimizations, an
    # accepted candidate) only its advice rebuilds, and a stop is this delivery's reason or a restore's.
    from ..strategies import advice
    policy = advice.policy_progress(ctx.state)
    shown = {**progress, "accepted": policy.get("accepted"),
             "failed_optimizations": policy.get("failed_optimizations", []),
             "stop_reason": reason if reason in STOP_REASONS else policy.get("stop_reason")}
    # What the comparison bound to this candidate established of its performance, in public numbers:
    # part of the report the result page and the report site are made from, and of the result.
    judged = _performance(ctx, plan, evidence.get("performance"), shown)
    if judged is not None:
        verification["performance"] = judged
    verification["rewrite_progress"] = stages.public_progress(
        shown, accepted=accepted, budget_status=verification.get("budget_status"),
        max_optimization_attempts=config.get("max_optimization_attempts", 0),
        performance=performance_evidence.progress_fields(config, evidence.get("performance"), shown))
    installation = installed or {
        "status": "not_run" if config.get("installation_checks") else "not_configured", "results": []}
    ex._result_view(config, plan, verification, installation)
    # What the candidate still fails in its comparison, as plugin lists it: the details for the
    # owner alone (saved before the terminal record), the counts in the public result. Another
    # status leaves no record: one an interrupted delivery wrote describes no delivery.
    unresolved = ex._unresolved_failures(plan, verification) if status == "delivered_with_failures" else []
    if status == "delivered_with_failures":
        ex._save(job_dir / "unresolved-failures.json", ex._unresolved_record(config, unresolved, attempt, None))
    else:
        (job_dir / "unresolved-failures.json").unlink(missing_ok=True)
    _code_quality(ctx, plan)
    publication_status, result_url = decision["publication"], None
    summary = _summary(status, report, unresolved)
    result = {"summary": summary, "branch": config["branch"], "candidate": candidate,
              "budget_status": verification.get("budget_status", "unverified"),
              "verification_status": verification.get("status", "unverified"), "size": _size(verification),
              "attempts": checkpoint["attempt"], "size_target_policy": "advisory",
              "obligations_complete": verification.get("obligation_ledger", {}).get("summary", {}).get("complete") is True,
              "installation": ex._installation_summary(installation),
              # Without the binding: the public record names no commit or environment.
              "acceptance": {key: value for key, value in report.items() if key != "binding"},
              "rewrite_progress": verification["rewrite_progress"], "mode": "rewrite",
              "capability_scope": "selected" if plan["selection"]["removed"] else "all_declared",
              "scope_policy": "explicit",
              "publication_status": publication_status,
              "strategy": _strategy_summary(config, ctx)}
    if reused:
        result["reused_evidence"] = reused
    from .manage import flagged
    flags = flagged(job_dir)
    if flags:  # checks the agent suspects of over-constraining the rewrite: the owner's to judge; no verdict changed
        result["flagged_checks"] = flags
    # What the job's own agents said and no check established, for the owner to judge: the questions
    # nobody settled and the reviewers' reports. Only a question left blocked changed the status (a gap above).
    from .manage import unsettled
    questions, reviews = unsettled(ctx.state), _reviews(ctx, candidate)
    if questions:
        result["unknowns"] = questions
    if reviews:
        result["reviews"] = reviews
    if status == "delivered_with_failures":
        result.update(unresolved_total=ex._failure_count(unresolved),
                      unresolved_checks=sum(failure["check"] is not None for failure in unresolved))
    if judged is not None:
        result["performance"] = judged
    _result_details(ctx, config, job_dir, plan, head, result, verification, evidence.get("performance"), judged,
                    evidence.get("baseline"))
    _scope_baseline(job_dir, plan, result)
    _original_checks(job_dir, plan, result)
    _replayed(ctx, plan, result)
    # Pushed once the replay, which takes long, has ended: a delivery stopped during it has published nothing.
    if publication_status == "push":
        result_url = _push(config, head)
        publication_status = result["publication_status"] = "published"
    # An installation that is not of this candidate's code is no evidence for its report.
    result["report_site"] = ex._deliver_report_site(
        config, reported_verification(verification, result), installed or {"status": "not_configured"},
        mapping_attempt=attempt, structure_index=reported_structure_index(job_dir, result.get("structure_index")))
    bundle = _bundle(job_dir, verification)
    if bundle is not None:
        result["verification_bundle"] = bundle
    if result_url:
        result["url"] = result_url
    if not fork:
        ex._export_delivery(config, head, status)
    ctx.save("delivery", {"reason": reason, "acceptance": report, "result": result})
    advice.announce_stop(ctx.state, reason)  # a delivery whose reason is a stop no restore announced
    # The terminal record first, then the state head: a job killed in between is delivered, never
    # resumed into a state that says so without a result.
    ex._event(job_dir, "completed", summary, status=status, result=result, resume_available=False)
    ledger.set_head(progress, delivered=True, **({"selected": chosen} if chosen else {}))
    # Sealed at the checkpoint's own phase, with the files it sealed (validated above, unchanged since).
    ex._checkpoint(config, checkpoint["phase"], checkpoint["frozen_hashes"], checkpoint["attempt"],
                   [Path(name) for name in checkpoint["artifact_hashes"]], progress=progress)
    return {"outcome": status, "candidate": candidate, "gaps": report["gaps"], "failed": report["failed"],
            "publication_status": publication_status, "unresolved": ex._failure_count(unresolved),
            **({"reused_evidence": reused} if reused else {}),
            **({"flagged_checks": [item["check"] for item in flags]} if flags else {}),
            **({"unknowns": [item["id"] for item in questions]} if questions else {}),
            **({"reviews": [item["artifact"] for item in reviews]} if reviews else {})}
