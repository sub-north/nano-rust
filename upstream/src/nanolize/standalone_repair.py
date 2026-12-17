# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repair completed regressions from standalone verification and saved reports.

Low-level verifiers remain read-only orchestration primitives. This owner-facing
adapter starts a separate branch and a fresh semantic-only authoring repository;
there is no dependency on a previous live execution job or repository config.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from . import prompts
from . import capability_verification as scoped
from . import rewrite, rewrite_stages, verification, workflow
from .records import write_json as _save
from .repair_policy import classify_verification_failures, repair_check_names
from .repository import blocking, collect_snapshot, is_skipped_dir


def _record(path):
    return workflow._read_record(path)


def _resolve(root, path):
    value = Path(path).expanduser()
    return (value if value.is_absolute() else root / value).resolve(strict=True)


def _metadata_instruction():
    """What a standalone repair's feedback says of verifier-owned metadata."""
    return prompts.text("author.feedback.metadata")


def _baseline(root, report):
    """Validate every frozen binding without executing or rebaselining anything."""
    path = _resolve(root, report["baseline_path"])
    wrapper, original_path, original = scoped.load_frozen_baseline(path)
    plan, reference = wrapper["plan"], wrapper["original_baseline"]
    if (report.get("plan_sha256") != wrapper["plan_sha256"] or report.get("plan") != plan
            or report.get("baseline_id") != wrapper["baseline_id"]
            or report.get("original_baseline_sha256") != reference["sha256"]):
        raise ValueError("Saved verification does not match its frozen baseline and plan")
    return path, original_path, plan


def _clone_candidate(root, destination, branch, *, extra_files=(), plan=None):
    """Copy the current candidate, including dirty files, into a separate worktree.

    ``extra_files`` are verifier-owned paths copied even from skipped directories;
    absent ones (launcher configuration a candidate may not add) are skipped.

    ``plan``: the plan of the candidate's original. The candidate is then complete as its
    comparison judges it (capabilities.candidate_uses): what the original itself could not read
    or parse of the files its selection does not use is no reason against a repair where the
    candidate holds it unchanged. A link that leads nowhere is such a thing and no file of a
    snapshot, so the copy makes it again with the text the candidate's tree has.
    """
    from .capabilities import candidate_uses
    from .execution import _git
    snapshot = collect_snapshot(root)
    if blocking(snapshot, candidate_uses(plan) if plan is not None else None) or not snapshot.get("git_head"):
        raise ValueError("Repair requires a complete Git candidate")
    _git(root, "worktree", "add", "--quiet", "-b", branch, str(destination), snapshot["git_head"])
    # This is verifier-only storage. The implementer never receives these files.
    for item in sorted(destination.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        relative = item.relative_to(destination)
        if relative.parts[0] == ".git":
            continue
        if rewrite._directory_kind(destination, relative.parts[:-1]) in {"output", "unmeasured"}:
            continue  # Tracked originals nanolize never measures stay as verifier-owned input.
        if item.is_symlink() or item.is_file():
            item.unlink()
        elif item.is_dir() and not any(item.iterdir()):
            item.rmdir()
    extra_files = {name for name in extra_files if (root / name).exists() or (root / name).is_symlink()}
    for name in sorted(set(snapshot["files"]) | extra_files):
        relative = Path(name)
        if name not in extra_files and any(is_skipped_dir(part) for part in relative.parts):
            continue
        source = root / relative
        rewrite._ordinary(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(source.stat().st_mode & 0o777)
    # The links that lead nowhere which the check above let pass: the original's own, with the same text.
    for finding in snapshot.get("findings") or ():
        if finding.get("code") == "broken_link":
            target = destination / finding["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.readlink(root / finding["path"]), target)
    if workflow._identity(destination, plan) != workflow._identity(root, plan):
        raise ValueError("Isolated candidate does not match the caller's working tree")


def _action_worker(request_path):
    request = _record(request_path)
    if request["action"] == "verify":
        options = {"_check_names": request["check_names"]} if request.get("check_names") else {}
        report = scoped.verify_capability_scope(request["path"], request["baseline"], allow_execution=True, **options)
    elif request["action"] == "installation":
        # With the directories the plan's manifest declares for its checks, where a step names none itself:
        # the steps of a job's installation and of a trial's run with them (workflow.check_installation).
        # The plan is read from the frozen baseline the repair holds unchanged, for whether the candidate's
        # inventory is complete (workflow.check_installation); it is not copied into the request.
        plan = scoped._read_record(Path(request["baseline"]))["plan"] if request.get("baseline") else None
        report = workflow.check_installation(request["path"], request["checks"],
                    python_executable=request.get("python"), allow_execution=True,
                    manifest=request.get("manifest"), plan=plan)
    else:
        raise ValueError("Unknown private repair action")
    _save(request["output"], report)


def _bounded_action(directory, action, deadline, *, label=None, **values):
    """Give the complete verification/install phase a remaining wall-clock budget."""
    from .execution_backends import process_identity, terminate_owned_processes
    name = label or action
    request = directory / (name + "-request.json")
    output = directory / (name + ".json")
    _save(request, {"action": action, "output": str(output), **values})
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("Repair job deadline reached")
    # Bootstrap the trusted harness in this interpreter only. Environment
    # variables are inherited unchanged so frozen checks receive precisely the
    # owner's allowlisted PYTHONPATH, user-site policy and dependency settings.
    environment = os.environ.copy()
    bootstrap = ("import sys; sys.path.insert(0, sys.argv[1]); "
                 "from nanolize.standalone_repair import _action_worker; "
                 "_action_worker(sys.argv[2])")
    argv = [sys.executable, "-I", "-B", "-c", bootstrap,
            str(Path(__file__).resolve().parent.parent), str(request)]
    with (directory / (name + ".log")).open("wb") as log:
        process = subprocess.Popen(argv,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env=environment, start_new_session=True)
        identity = process_identity(process.pid)
        try:
            code = process.wait(timeout=remaining)
        except BaseException:
            if identity:
                terminate_owned_processes(identity, grace=0)
            verification._kill_tree(process)
            process.wait()
            raise
    if code or not output.is_file():
        raise RuntimeError("Repair " + action + " did not produce complete evidence; see " + str(directory / (name + ".log")))
    return _record(output), output


def _finish(report, repair, installation=None, mapping=None):
    result = copy.deepcopy(report)
    result["repair"] = repair
    # Return installation separately from the behavior evidence so callers cannot
    # accidentally reuse stale installation records after a source change.
    result["repair_installation"] = installation
    result["repair_mapping"] = mapping
    return result


def _repair_report(root, report, *, auto_repair=True, allow_execution=False,
                   runner_argv=None, repair_state_root=None, max_attempts=None,
                   job_timeout=7200, runner_timeout=3600, installation_path=None,
                   installation_checks=None, installation_python=None):
    from . import execution
    if type(auto_repair) is not bool:
        raise ValueError("auto_repair must be a boolean")
    repair = {"enabled": auto_repair, "status": "disabled" if not auto_repair else "not_needed",
              "reason": "explicit_opt_out" if not auto_repair else "no_executed_failures",
              "attempts": 0, "completed_repairs": 0, "candidate_path": str(root),
              "verification_path": None, "installation_path": str(installation_path) if installation_path else None,
              "attempt_results": []}
    if not auto_repair:
        return _finish(report, repair)
    plan = report.get("plan")
    if report.get("operation") != "capability_verification" or not isinstance(plan, dict):
        # This projection only classifies recorded outcomes; it is never an
        # authoring graph and cannot authorize reconstruction without a plan.
        diagnostic = {"selection": {"kept": []}, "manifest": {"checks": [
            {"name": check.get("name"), "compare": check.get("compare", "exit"), "capabilities": []}
            for check in report.get("checks", [])]}}
        decision = classify_verification_failures(diagnostic, report)
        repair.update(decision)
        if decision["unsafe"]:
            repair.update(status="blocked", reason="frozen_verification_inputs_changed")
        elif decision["repairable"]:
            repair.update(status="blocked", reason="missing_semantic_contract")
        return _finish(report, repair)
    decision = classify_verification_failures(plan, report)
    repair.update(decision)
    if decision["unsafe"]:
        repair.update(status="blocked", reason="frozen_verification_inputs_changed")
        return _finish(report, repair)
    if not decision["repairable"]:
        return _finish(report, repair)
    if not allow_execution:
        repair.update(status="blocked", reason="execution_not_authorized")
        return _finish(report, repair)
    if not report.get("baseline_path"):
        repair.update(status="blocked", reason="missing_frozen_capability_baseline")
        return _finish(report, repair)
    if plan.get("mode") != "rewrite":
        repair.update(status="blocked", reason="missing_semantic_rewrite_contract")
        return _finish(report, repair)
    # Reject stale evidence before invoking an author or creating a branch.
    if report.get("verification_inputs") is None:
        repair.update(status="blocked", reason="missing_frozen_verification_inputs")
        return _finish(report, repair)
    identity = workflow.bound_identity(root, report, require_inputs=True)
    try:
        baseline, original_path, plan = _baseline(root, report)
    except FileNotFoundError:
        repair.update(status="blocked", reason="missing_frozen_capability_baseline")
        return _finish(report, repair)
    # A corrupt baseline is rejected above. Missing semantic prerequisites are
    # reported as blocked, leaving the still-valid failed observation available.
    try:
        rewrite.contract(plan)
    except ValueError as exc:
        repair.update(status="blocked", reason="unavailable_semantic_rewrite_contract", detail=str(exc))
        return _finish(report, repair)
    if not identity["git_head"]:
        repair.update(status="blocked", reason="missing_git_candidate")
        return _finish(report, repair)
    job_timeout = execution._budget(job_timeout, "job_timeout")
    runner_timeout = execution._budget(runner_timeout, "runner_timeout")
    execution._max_attempts(max_attempts)
    runner = execution._runner_argv(runner_argv)
    installation = None
    if installation_path:
        installation = _record(installation_path)
        if installation.get("operation") != "installation_check":
            raise ValueError("Expected an installation_check record")
        identity = workflow._identity(root)
        if any(installation.get(key) != identity[key] for key in (
                "repository_id", "candidate_source_sha256", "candidate_contract_sha256", "git_head")):
            raise ValueError("Installation evidence belongs to changed candidate code")
        if installation_checks is None:
            installation_checks = installation.get("checks")
    installation_checks = execution._installation_checks(installation_checks)
    state = (Path(repair_state_root).expanduser().resolve() if repair_state_root is not None
             else Path(tempfile.mkdtemp(prefix="nanolize-repairs-")))
    if state.is_relative_to(root):
        raise ValueError("Repair state must be outside the caller's candidate repository")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    job = state / uuid.uuid4().hex
    job.mkdir(mode=0o700)
    candidate, author = job / "worktree", job / "authoring"
    branch = "nanolize-repair/" + job.name
    frozen = execution._file_hashes((baseline, original_path))
    caller_identity = workflow._identity(root)
    # What execution._run_runner and execution._guard read.
    config = {"root": str(root), "job_dir": str(job), "runner_argv": runner,
              "created_epoch": time.time(), "job_timeout": job_timeout, "runner_timeout": runner_timeout}
    deadline = config["created_epoch"] + job_timeout
    _save(job / "initial-verification.json", report)
    _save(job / "config.json", config)
    frozen_original = {"original_baseline_path": str(original_path)}
    # Includes the original ignore rules: input visibility is part of the frozen
    # test inventory, so ignored oracle fixtures never become discovered tests.
    from .capabilities import carried_paths
    protected = rewrite.protected_files(root, frozen_original, plan["inventory"], carried=carried_paths(plan))
    _clone_candidate(root, candidate, branch, extra_files=protected, plan=plan)
    boundary = rewrite.make_workspace(author, plan)
    boundary["candidate_source_copied_to_authoring"] = False
    boundary["initial_authoring"] = "fresh_semantic_only_reimplementation"
    _save(job / "boundary.json", boundary)
    repair.update(status="running", reason="completed_behavior_failures", state_path=str(job),
                  branch=branch, boundary=boundary, job_timeout=job_timeout,
                  runner_timeout=runner_timeout, max_attempts=max_attempts)
    current, mapping, rejection, rejected_in_row = report, None, None, 0
    # Repair stops after STALL_ROUNDS rounds without fewer failing tests and returns the
    # candidate with the fewest (each attempt keeps its own candidate), as live jobs do.
    tally, chosen = {}, ("candidate_path", "branch", "verification_path", "installation_path", "mapping_path",
                         "mapping_status", "mapping_error")
    execution._round_progress(tally, execution._unresolved_failures(plan, report), None)
    best = (0, current, installation, mapping, {key: repair.get(key) for key in chosen})
    try:
        while decision["repairable"]:
            if max_attempts is not None and repair["attempts"] >= max_attempts:
                repair.update(status="exhausted", reason="attempt_limit")
                break
            execution._guard(config)
            execution._frozen_unchanged(frozen)
            if workflow._identity(root) != caller_identity:
                raise ValueError("Caller checkout changed during automatic repair")
            feedback = rewrite.safe_feedback(plan, current, 0, True, installation or {},
                                             ruled=rewrite.own_releases_ruled(plan, author))
            feedback["verifier_owned_metadata"] = ([".gitignore"] if any(
                Path(name).name == ".gitignore" for name in protected) else [])
            feedback["metadata_instruction"] = _metadata_instruction()
            if rejection is not None:
                feedback["rejected_output"] = rejection
            # Paths the verifier's own settings in the last candidate name and it does not hold (see below).
            unresolved = rewrite.unresolved_feedback(repair, author)
            if unresolved:
                feedback["unresolved_configuration_references"] = unresolved
            _save(author / rewrite.CONTROL / "feedback.json", feedback)
            repair["attempts"] += 1
            attempt = job / "attempts" / str(repair["attempts"])
            attempt.mkdir(parents=True)
            drafts = execution._draft_files(author)
            rewrite_stages.save_drafts(author, attempt / "drafts-before")
            exit_code = execution._run_runner(config, deadline)
            execution._guard(config)
            execution._frozen_unchanged(frozen)
            # Changed output is integrated and verified whatever the exit status: the checks decide.
            if exit_code and drafts is not None and execution._draft_files(author) == drafts:
                repair.update(status="blocked", reason="runner_timed_out" if exit_code == 124 else "runner_failed")
                repair["attempt_results"].append({"attempt": repair["attempts"], "runner_exit_code": exit_code})
                break
            # Retain each failed candidate and its exact revision as evidence.
            # A timeout in a later attempt must not rebind an older report to new code.
            next_candidate = attempt / "worktree"
            next_branch = branch + "-" + str(repair["attempts"])
            _clone_candidate(candidate, next_candidate, next_branch, extra_files=protected, plan=plan)
            try:
                # The candidate is its owner's own tree: nothing of it is put back to the original's commit.
                from .leaf_assignment import designed_places
                integrated = rewrite.integrate(author, next_candidate, protected, baseline=frozen_original,
                                               restore=False, designed=designed_places(plan))
            except rewrite.GeneratedOutputRejected as error:
                # Rejected output is a failed attempt with feedback naming its own
                # paths; drafts return to their state before this call.
                rejection = {"attempt": repair["attempts"],
                             "reason": ("no_implementation_files"
                                        if isinstance(error, rewrite.NoImplementationFiles)
                                        else "integration_rejected"),
                             "message": str(error), "categories": error.reasons}
                rewrite_stages.discard_drafts(author, attempt / "drafts-before", attempt / "rejected-output")
                _save(attempt / "rejection.json", rejection)
                repair["attempt_results"].append({"attempt": repair["attempts"],
                                                  "rejected_output": rejection["reason"],
                                                  "categories": sorted(error.reasons)})
                rejected_in_row += 1
                if max_attempts is None and rejected_in_row >= execution.MAX_CONSECUTIVE_REJECTIONS:
                    repair.update(status="blocked", reason="runner_output_rejected", detail=str(error))
                    break
                continue
            rejection, rejected_in_row = None, 0
            # Files that other tools run or obey are no part of a candidate (rewrite.acted_on): the report names
            # what this attempt's integration left out for that.
            repair.pop("ignored_tool_files", None)
            if integrated.get("ignored_tool_files"):
                repair["ignored_tool_files"] = integrated["ignored_tool_files"]
            # What the restored test-runner and tox settings of this attempt's candidate name and it does not hold
            # (rewrite.integrate): the report names it, and so does the feedback of the next attempt.
            repair.pop("unresolved_configuration_references", None)
            if integrated.get("unresolved_configuration_references"):
                repair["unresolved_configuration_references"] = integrated["unresolved_configuration_references"]
            execution._commit(next_candidate)
            before = workflow._identity(next_candidate)
            names = repair_check_names(plan, decision)
            observed, observed_path = _bounded_action(attempt, "verify", deadline,
                label="targeted-verification", path=str(next_candidate), baseline=str(baseline), check_names=names)
            execution._frozen_unchanged(frozen)
            if workflow._identity(next_candidate) != before:
                raise ValueError("Verification changed candidate code, tests or revision")
            screened = classify_verification_failures(plan, observed)
            if (observed.get("verification_scope") == "targeted"
                    and not screened["repairable"] and not screened["unsafe"]):
                observed, observed_path = _bounded_action(attempt, "verify", deadline,
                    path=str(next_candidate), baseline=str(baseline))
                execution._frozen_unchanged(frozen)
                if workflow._identity(next_candidate) != before:
                    raise ValueError("Full verification changed candidate code, tests or revision")
            current, candidate = observed, next_candidate
            repair.update(candidate_path=str(candidate), branch=next_branch,
                          verification_path=str(observed_path), installation_path=None)
            installation, mapping = None, None
            mapping_path = author / rewrite.REPORT_MAPPING
            repair.update(mapping_path=None, mapping_status="not_provided")
            if mapping_path.is_file():
                try:
                    from .capabilities import source_inventory
                    from .report_site import _mapping
                    rewrite._ordinary(mapping_path)
                    supplied = _record(mapping_path)
                    _mapping(supplied, candidate, {node["id"] for node in plan["manifest"]["capabilities"]},
                             source_inventory(candidate), plan["manifest"]["checks"])
                    mapping = supplied
                    _save(attempt / "report-mapping.json", mapping)
                    repair.update(mapping_path=str(attempt / "report-mapping.json"), mapping_status="provided")
                except (ValueError, OSError) as exc:
                    repair.update(mapping_status="invalid", mapping_error=str(exc))
            if installation_checks:
                installation, install_path = _bounded_action(attempt, "installation", deadline,
                    path=str(candidate), checks=installation_checks, python=installation_python,
                    manifest=plan.get("manifest"), baseline=str(baseline))
                repair["installation_path"] = str(install_path)
                if workflow._identity(candidate) != before:
                    raise ValueError("Installation changed candidate code or its verification contract")
            execution._frozen_unchanged(frozen)
            decision = classify_verification_failures(plan, current)
            repair.update(decision)
            repair["completed_repairs"] += 1
            result = {"attempt": repair["attempts"], "verification_path": str(observed_path),
                      "candidate_git_head": current["candidate_git_head"],
                      "failed_checks": decision["failed_checks"], "unverified_checks": decision["unverified_checks"],
                      "installation_path": repair["installation_path"],
                      **({"warnings": {"runner_exit_code": exit_code}} if exit_code else {})}
            repair["attempt_results"].append(result)
            _save(attempt / "repair.json", result)
            if decision["unsafe"]:
                repair.update(status="blocked", reason="frozen_verification_inputs_changed")
                break
            if not decision["repairable"]:
                repair.update(status="completed", reason="no_executed_failures")
            elif execution._round_progress(tally, execution._unresolved_failures(plan, current),
                                           execution._screened_checks(current)):
                best = (repair["attempts"], current, installation, mapping, {key: repair.get(key) for key in chosen})
            elif tally["stalled_rounds"] >= execution.STALL_ROUNDS:
                _, current, installation, mapping, fields = best
                repair.update({**fields, **classify_verification_failures(plan, current)}, status="exhausted",
                              reason="repair_stalled", best_attempt=best[0])
                break
    except (TimeoutError, subprocess.TimeoutExpired, execution.JobBudgetExceeded):
        repair.update(status="exhausted", reason="job_time_budget")
    except (ValueError, OSError, RuntimeError) as exc:
        repair.update(status="blocked", reason="repair_execution_failed", detail=str(exc))
    if workflow._identity(root) != caller_identity:
        repair.update(status="blocked", reason="caller_checkout_changed")
    _save(job / "repair.json", repair)
    return _finish(current, repair, installation, mapping)


def verify_and_repair(kind, path, baseline_path=None, *, auto_repair=True, allow_execution=False,
                      runner_argv=None, repair_state_root=None, max_attempts=None,
                      job_timeout=7200, runner_timeout=3600, installation_path=None,
                      installation_checks=None, installation_python=None, **verification_options):
    """Run the requested comparison, then repair actual failures by default.

    ``kind`` is scope, repository, or bundle. Repository-only/bundle comparisons
    without a durable semantic baseline explicitly report repair prerequisites.
    """
    root = Path(path).expanduser().resolve(strict=True)
    output = workflow._output_path(verification_options.pop("output", None))
    if kind in {"scope", "scope-verify", "capability"}:
        report = scoped.verify_capability_scope(root, baseline_path, allow_execution=allow_execution)
    elif kind in {"repository", "verify"}:
        report = verification.verify_repository(root, baseline_path, allow_execution=allow_execution)
    elif kind in {"bundle", "verify-bundle"}:
        from .verification_bundle import verify_verification_bundle
        report = verify_verification_bundle(root, baseline_path, allow_execution=allow_execution, **verification_options)
    else:
        raise ValueError("Unknown verification kind: " + str(kind))
    result = _repair_report(root, report, auto_repair=auto_repair, allow_execution=allow_execution,
        runner_argv=runner_argv, repair_state_root=repair_state_root, max_attempts=max_attempts,
        job_timeout=job_timeout, runner_timeout=runner_timeout, installation_path=installation_path,
        installation_checks=installation_checks, installation_python=installation_python)
    if output:
        verification._write_json(output, result)
        result["report_path"] = str(output)
    return result


def repair_saved_verification(path, verification_path, *, installation_path=None,
                              auto_repair=True, allow_execution=True, **repair_options):
    """Validate saved candidate evidence and repair it before rendering a report."""
    root = Path(path).expanduser().resolve(strict=True)
    saved = _resolve(root, verification_path)
    report = _record(saved)
    workflow.bound_identity(root, report)
    result = _repair_report(root, report, auto_repair=auto_repair, allow_execution=allow_execution,
                           installation_path=installation_path, **repair_options)
    if result["repair"]["verification_path"] is None:
        result["repair"]["verification_path"] = str(saved)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module only accepts private verifier worker requests")
    _action_worker(sys.argv[2])
