# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rewrite: author calls, and the candidates their drafts (or restored and merged files) become.

run_agent calls the author, which only writes drafts; the call is counted and sealed before it
starts. save_candidate integrates the drafts, commits and archives them as the next candidate
(recorded in the run ledger with how it was made, see ledger.archive, and the current candidate of
the job's state head) and seals the edited checkpoint. restore_candidate and merge_candidate_parts
put archived files back into the drafts and save them the same way, so the result is a new
candidate, whose evidence is what was observed on the same code (ledger.current: in a controller
job also on another candidate with the same files); select_candidate records which candidate the
agent chose. In a controller job a restore, a merge or the selection of another candidate is
refused while an author call's drafts wait for a save (also the drafts a call that ended without a
result changed, see unsaved), unless it says discard_drafts.
list_candidate_files and compare_candidates read saved candidates' archives and show no code.
Output that integration refuses is an observation (outcome "rejected"): the worktree returns to
the candidate it held, the drafts stay for a repair (or, as the fixed pipeline wants it, the
drafts from before the latest author call come back) and the refused attempt is counted and
sealed. An attempt number is used by every save, integrated or refused, and by a refused author
call; a workspace's saved drafts take a candidate number without being an attempt.

The fixed strategy's author call is counted after it ends (run_agent(charge="after"), see
_pipeline_call): it is sealed with the save of its drafts, or with the decision on its refusal,
so a call interrupted before that runs again under its number. Its author works from the
feedback the adopted decision installed, and a restore that decision scheduled is worded and
recorded as plugin's pipeline did.

In a job that holds its candidates to the original's performance, a repair call on a
behavior-accepted candidate whose performance comparison failed is a performance repair (the mode
performance_repair, see role_mode): no role of its own, so a caller's request has the form it
always had. It is counted in a counter of its own (progress ``performance_repair_attempts``,
against the owner's limit on those repairs) and not as a behavior repair, and its author is told
what was measured (performance_evidence.author_feedback).
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time

from .. import execution as ex
from .. import original_overlap, performance, performance_evidence, prompts, records, reviewer_report, rewrite
from .. import rewrite_stages as stages
from .. import workflow
from ..capabilities import carried_paths
from ..repository import GitUnanswered, submodule_entries
from ..repair_policy import behavior_repair_limit, behavior_repairs_left, classify_verification_failures
from . import RESTORING, Refused, builds, context, ledger, pipeline, tool
from .freeze import build_failure  # a candidate's preparation that failed for good, as one author call is told it
from .freeze import carried  # the ledger's artifacts a checkpoint sealed, sealed again by the one in its place

GUIDANCE = {"capabilities": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200},
            # Stable issue ids from the handoff or the feedback history, never check aliases.
            "issue_ids": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200}}


def guidance(ctx, instruction, capabilities, issue_ids=None):
    """A caller's guidance for the next author call, or None; capabilities must be selected ones
    and issue ids recorded ones (Refused otherwise, before anything changes or is spent)."""
    text = " ".join((instruction or "").split())
    selected, issues = sorted(set(capabilities or [])), sorted(set(issue_ids or []))
    if not text and not selected and not issues:
        return None
    kept = set(ctx.read("plan.json")["selection"]["kept"])
    unknown = [value for value in selected if value not in kept]
    if unknown:
        raise Refused("Guidance names capabilities outside the selection: " + ", ".join(unknown[:5]))
    if issues:
        from .. import controller_memory
        views = controller_memory.feedback(ctx.config, ctx.state, replayed=_replayed(ctx))
        known = {item["id"] for item in views["issues"]} if views else set()
        unknown = [value for value in issues if value not in known]
        if unknown:
            raise Refused("Guidance names issue ids that are not on record: " + ", ".join(unknown[:5])
                          + " (use the ids in handoff.issues or " + ctx.hint("get_feedback_history", "issues.jsonl")
                          + ")")
    return {"source": ctx.caller, "instruction": text, "capabilities": selected,
            **({"issue_ids": issues} if issues else {})}


def _replayed(ctx):
    """The ledger replayed once per tool call, however many authors the call prepares feedback for."""
    from .. import controller_memory
    if not hasattr(ctx, "replayed"):
        ctx.replayed = controller_memory.replay(ctx.config, ctx.state)
    return ctx.replayed


def candidate_mapping(mapping, drafts, worktree):
    """An author's report mapping as it holds for the candidate, and what was taken out of it:
    (mapping, the paths left out, sorted). A path is taken out when the drafts (``drafts``) hold a
    file there and the candidate (``worktree``) does not: the author wrote it, and integration
    left it out of the candidate, as it leaves out every file that other tools run or obey
    (rewrite.acted_on) and what lies in a directory no candidate keeps.

    The report refuses a mapping that names a file the candidate does not have
    (report_site._mapping). That is meant for a path its author made up; for a file the author
    did write and map, it voided the report of the whole delivery. So such a path leaves the
    mapping where the mapping is saved, by what the two trees hold and not by a list of the kinds
    integration leaves out, which may change. A path that no draft holds stays, to be refused as
    before, and so does every other entry; a file that is no mapping is returned as it is. A name
    the file system cannot even be asked about (one too long for it) is no file of the drafts
    either: it stays like any path its author made up, and takes nothing else out of the mapping."""
    capabilities = mapping.get("capabilities") if isinstance(mapping, dict) else None
    if not isinstance(capabilities, dict):
        return mapping, []

    def left(name):
        try:
            return isinstance(name, str) and _draft(Path(drafts), name) and not (Path(worktree) / name).is_file()
        except OSError:  # "File name too long": asked of a name that cannot be a file's
            return False
    left_out = sorted({name for paths in capabilities.values() if isinstance(paths, list) for name in paths if left(name)})
    if not left_out:
        return mapping, []
    return {**mapping, "capabilities": {
        identity: [name for name in paths if name not in left_out] if isinstance(paths, list) else paths
        for identity, paths in capabilities.items()}}, left_out


def _integrated(ctx, attempt_dir, integrated, runner_result):
    """The records of the candidate just integrated and committed (the author's report mapping, the
    integration record, the runner result, the candidate's patch and head); returns its commit.
    The mapping is saved as it holds for the candidate, and the record names the files of the
    drafts it no longer maps because integration left them out (``left_out``: candidate_mapping)."""
    config, job_dir, worktree = ctx.config, ctx.job_dir, ctx.worktree
    mapping_path = job_dir / "authoring" / rewrite.REPORT_MAPPING
    try:
        mapping = workflow._read_record(mapping_path) if mapping_path.is_file() else None
        mapping, left_out = candidate_mapping(mapping, job_dir / "authoring", worktree)
        mapping_record = {"mapping": mapping, **({"left_out": left_out} if left_out else {})}
    except (ValueError, OSError) as error:
        mapping_record = {"mapping": None, "error": str(error)}
    ex._save(job_dir / "report-mapping.json", mapping_record)
    ex._save(attempt_dir / "report-mapping.json", mapping_record)
    ex._save(attempt_dir / "rewrite-integration.json", integrated)
    # Only integrated attempts replace the job-level runner result, which
    # belongs to the candidate being verified or delivered.
    ex._save(job_dir / "runner-result.json", runner_result)
    patch = ex._git(worktree, "diff", "--binary", config["base_commit"], "HEAD").stdout
    (attempt_dir / "candidate.patch").write_bytes(patch)
    head = ex._text_git(worktree, "rev-parse", "HEAD")
    ex._save(attempt_dir / "candidate.json", {"git_head": head, "patch_sha256": hashlib.sha256(patch).hexdigest()})
    return head


# Each role's mode: plugin's phase name for what the call does (a repair can be a delivery repair or a
# performance repair, see role_mode).
ROLES = {"implement": "initial", "repair": "behavior_repair", "optimize": "task_optimization", "reviewer": "review"}
# The modes plugin's repair strategy describes.
STRATEGY = {"behavior_repair", "delivery_repair", "performance_repair", "task_optimization"}
SPEEDING = "performance_repair"  # the mode of a repair for performance: counted apart (spend)
CALLS = "author-calls"  # the job's sealed author requests
EVENTS = {"implement": "The configured agent is writing its own implementation of the selected graph.",
          "repair": "The configured agent is repairing its implementation of the selected graph.",
          "optimize": "The configured agent is improving the structure and usability of its implementation.",
          "reviewer": "The configured agent is reviewing its implementation without changing it."}
# A performance repair's event, whatever role called it.
SPEEDING_EVENT = "The configured agent is making its implementation as fast as the original on the measured workloads."
# The event of a call that is told where a preparation that failed on the candidate places its errors (request_feedback).
BUILD_EVENT = ("The configured agent is told at which lines of its own files the preparation recipes that failed on "
               "this candidate place their errors, for the scope that owns the files they read.")
# And of a repair of a candidate that was not built (freeze.not_built), whichever scope it names: told the same way.
UNBUILT_EVENT = ("The configured agent repairs a candidate that was not built: it is told which preparation recipes "
                 "failed on it and at which lines of its own files their output places the errors.")
REQUEST = {"role": {"type": "string", "enum": list(ROLES), "default": "implement"},
           "instructions": {"type": ["string", "null"], "maxLength": 4000},
           "capabilities": GUIDANCE["capabilities"],
           "issue_ids": {**GUIDANCE["issue_ids"], "description": "Stable issue ids from the handoff or the issue "
                         "history (issues.jsonl), never check aliases."}}
# run_agent's and each run_workspace_agents request's: the scope (an id of the context's scopes) a
# call is for (scope_capabilities). Its capabilities are the call's, and for a scope that is one
# part of a larger group the author's brief is that part's.
SCOPE = {"type": ["string", "null"], "maxLength": 40,
         "description": "A scope id from the context's scopes (scope-N): the call is for that scope."}
SESSION = "scope.json"  # in the control directory while a fixed job's author writes one scope of its first implementation
REASON = {"type": "string", "minLength": 1, "maxLength": 500}
CHARGE = {"type": "string", "enum": ["before", "after"], "default": "before",
          "description": "before: the call is counted before it starts and never given back. after: the fixed "
                         "pipeline's call (fixed jobs only), counted when it ends."}
# The restore the fixed pipeline's adopted decision scheduled, by the job's phase, as plugin words it.
RESTORED = {"restore_best": "Restoring the repair candidate with the fewest failing tests, without invoking an author.",
            "restore": "Restoring only this job's saved generated code, without invoking an author."}
CANDIDATE_ID = {"type": "string", "maxLength": 40, "description": "A saved candidate's id (candidate-N), as "
                "the tool that saved it returned it and the artifact index lists it."}
DISCARD = {"type": "boolean", "default": False,
           "description": "Replace the drafts of an author call that no save has taken yet; without it such drafts "
                          "make the call blocked (save_candidate keeps them as a candidate first)."}
LISTED_FILES = 2000  # the files one candidate listing or comparison names; the totals count them all
# A part of a merge names its files by path, or as those its candidate added or changed since another one.
PARTS = {"type": "array", "minItems": 1, "maxItems": 20, "items": {
    "type": "object", "additionalProperties": False, "required": ["candidate_id"],
    "properties": {"candidate_id": CANDIDATE_ID,
                   "paths": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 1000},
                             "minItems": 1, "maxItems": 5000,
                             "description": "The generated files to copy from this candidate."},
                   "changed_since": {**CANDIDATE_ID, "type": ["string", "null"],
                                     "description": "Instead of paths: a saved candidate's id. The part copies every "
                                                    "generated file this part's candidate added or changed (bytes or "
                                                    "mode) since that one."}}}}
CONFLICTS = ("refuse", "first")
ON_CONFLICT = {"type": "string", "enum": list(CONFLICTS), "default": "refuse",
               "description": "refuse: parts that name one path refuse the merge. first: the earlier part keeps the "
                              "path, and each path a later part would have copied with other bytes or another mode is "
                              "listed in conflicts."}


def _sealed(state):
    return None if state.checkpoint else "Candidates need the frozen contract (seal_contract first)"


def authorable(state):
    """Why no author call can start now, in the job's own workspace or an implementation workspace.
    In a controller job also the job's time and the owner's tokens, which spend() refuses a call for
    (its words), so the tools table says it before the call."""
    if state.checkpoint is None:
        return "Author calls need the frozen contract (seal_contract first)"
    if left(state.config, state.progress) == 0:
        return "No author attempt remains"
    if ledger.enabled(state.config) and not ex._author_time_left(state.config):
        return "Too little job time remains for another author call"
    if ledger.enabled(state.config) and not ex._tokens_left(state.config):
        return "The owner's token limit is spent: no further author call"
    return None


def left(config, progress):
    """How many author calls the owner's attempt limit still allows (None: unbounded)."""
    limit = config.get("max_attempts", 1)
    return None if limit is None else max(0, limit - progress["author_attempts"])


def _call_possible(config, progress):
    """Whether one more author call can follow: the owner's attempts, tokens and the job's time."""
    allowed = left(config, progress)
    return (allowed is None or allowed > 0) and ex._tokens_left(config) and ex._author_time_left(config)


def _rewrite_possible(config, progress, mode):
    """Whether an author call can follow that rewrites drafts of a call of ``mode`` which a save sent
    back: one more call (_call_possible) and, for the drafts of a performance repair, one more
    performance repair within the owner's limit. The rewrite is one: the candidate it starts from
    is still the slower one, so the call is charged as a performance repair or refused. Without
    this the last allowed repair's drafts were sent back for a rewrite that no call could make.
    The same holds for the drafts of a behavior or delivery repair and the owner's limit on those
    (repair_policy.behavior_repair_limit): the candidate the rewrite starts from still fails."""
    if not _call_possible(config, progress):
        return False
    if mode in {"behavior_repair", "delivery_repair"}:  # the rewrite is one more repair of the owner's limit on those
        return behavior_repairs_left(config, progress) != 0
    return mode != SPEEDING or (progress.get("performance_repair_attempts", 0)
                                < performance.settings(config)["max_repairs"])


def _drafts(root, owner):
    """The generated drafts of an authoring directory (name -> digest); links and other
    non-ordinary files are refused, as integration refuses them."""
    try:
        return stages.generated_files(root)
    except (OSError, ValueError):
        raise Refused(owner + " holds links or unreadable generated files") from None


def _reason(text):
    text = " ".join(text.split())
    if not text:
        raise Refused("Give the reason in words")
    return text


def saved(ctx, candidate_id):
    """A saved candidate's record and the directory of its verified archive; an id the job has no
    candidate for is refused, a changed record or archive is an integrity error."""
    try:
        return ledger.archived(ctx.job_dir, ctx.state.history, candidate_id, ctx.state.progress)
    except KeyError:
        raise Refused("Unknown candidate: " + candidate_id[:60] + " (" + ctx.hint("get_run_state", "the context's "
                      "artifact_index") + " lists the saved candidates)") from None


def number(ctx):
    """The number of the job's next attempt or candidate: after the last attempt a checkpoint
    sealed and after every saved candidate (a workspace's saved drafts take a candidate number
    without being an attempt)."""
    taken = [int(item["id"].rsplit("-", 1)[1]) for item in ledger.recorded(ctx.state.history, ctx.state.progress)]
    return 1 + max([ctx.checkpoint["attempt"], *taken])


def reseal(ctx, progress):
    """Seal ``progress`` in a checkpoint that changes nothing else: the phase, the attempt and the
    sealed files of the job's current one, which must still hold (a draft or candidate that
    changed since would otherwise be sealed as if it had been checked)."""
    checkpoint = ex._validate_checkpoint(ctx.config)
    ex._checkpoint(ctx.config, checkpoint["phase"], checkpoint["frozen_hashes"], checkpoint["attempt"],
                   list(checkpoint["artifact_hashes"]), progress=progress)


def unchanged_worktree(ctx, checkpoint):
    """Raise unless the job's worktree is exactly the tree ``checkpoint`` sealed: the current
    candidate's commit (the original before the first candidate). An author can write outside its
    workspace, which is no OS sandbox, and a killed check can leave a write behind; sealed, observed
    or integrated, such bytes would pass for the candidate while deliver ships its commit. A resume
    returns the worktree to the sealed tree."""
    if ex._candidate_tree(ctx.worktree) != checkpoint["candidate_tree"]:
        raise RuntimeError("The job's worktree is not its sealed candidate; resume the job to return to it")


def seal_frozen(ctx):
    """Seal the job's state as it is in a frozen checkpoint before a save, and before a restore or
    merge replaces the drafts, as the fixed pipeline seals one before each attempt. The committed
    checkpoint may be a save's edited one, which binds the drafts, the job's runner result and its
    report mapping: a save replaces those files before it seals its own checkpoint (_integrated),
    and a stop in between would leave files that recovery refuses for good. A frozen one binds
    none, so a resume returns to the candidate the job holds, with its progress unchanged. What
    the committed checkpoint sealed must still hold: a new one seals the bytes as they are. Of its
    artifacts it seals the ledger's again (freeze.carried: an observation, a baseline captured after
    the freeze), as every checkpoint an author call, a refusal or a save writes does, so a resumed
    job keeps refusing one that changed; never the records a save writes again."""
    checkpoint = ctx.checkpoint
    unchanged_worktree(ctx, checkpoint)
    ex._frozen_unchanged({**checkpoint["frozen_hashes"], **checkpoint["artifact_hashes"]})
    if checkpoint["phase"] != "frozen":
        ex._checkpoint(ctx.config, "frozen", checkpoint["frozen_hashes"], checkpoint["attempt"],
                       carried(checkpoint, ledger_of=ctx.job_dir), progress=ex._progress(ctx.config))


def request(ctx, role, instructions, capabilities, issue_ids):
    """The controller's request for one author call, as the author's feedback carries it
    (``controller_request``). Capabilities must be selected ones and issue ids recorded ones
    (Refused otherwise, before anything changes or is spent). The capabilities are also what the
    call is lent the original's files of (source_reference.asked); a request that names none is
    for the whole selection."""
    chosen = guidance(ctx, instructions, capabilities, issue_ids) or {}
    return {"role": role, "instructions": chosen.get("instruction", ""), "capabilities": chosen.get("capabilities", []),
            "issue_ids": chosen.get("issue_ids", [])}


def scope_capabilities(ctx, scope, capabilities):
    """The capabilities of an author call for ``scope`` (an id of the context's scopes, scopes.find):
    the scope's. Refused, before anything changes or is spent, for an id that names no scope of the
    job, and beside ``capabilities`` that are not the scope's."""
    from ..scopes import find
    found = find(ctx.read("plan.json"), scope)
    if found is None:
        raise Refused("scope names no scope of this job (the context's scopes lists them)")
    if capabilities and set(capabilities) != set(found["capabilities"]):
        raise Refused("capabilities differ from those of " + scope + ": name the scope alone, or its capabilities")
    return list(found["capabilities"])


def spend(config, progress, roles, modes=None):
    """Charge one author call per role to ``progress``, or refuse them all when the owner's limits
    or the job's time leave no room. The caller seals ``progress`` before any author starts, so
    neither a stop nor a resume hands a call back.

    ``modes`` are the calls' modes (role_mode), one for each role; without them each role's own.
    A repair whose mode is a performance repair is charged to its own counter, against the owner's
    limit on performance repairs, and is no behavior repair: the three kinds of author work after
    the first implementation (behavior repairs, performance repairs, optimizations) are counted
    apart. Every other repair (of behavior or of the owner's delivery checks) is charged to
    repair_attempts, against the owner's limit on behavior repairs
    (repair_policy.behavior_repair_limit; None: none). A request for more repairs of a kind than
    its limit leaves is refused whole, and the refusal says what it needs, what is left and what
    was used (_over)."""
    allowed, optimizing = left(config, progress), roles.count("optimize")
    speeding = 0 if modes is None else list(modes).count(SPEEDING)
    repairing = roles.count("repair") - speeding
    if allowed is not None and len(roles) > allowed:
        raise Refused("The owner's limit leaves " + str(allowed) + " more author call" + ("" if allowed == 1 else "s"))
    if optimizing > config.get("max_optimization_attempts", 0) - progress["optimization_attempts"]:
        raise Refused("The owner's limit on optimization calls leaves none for this request")
    if optimizing:  # one that could only be for size is refused, with why and what allows one
        from ..strategies.advice import size_only
        if refusal := size_only(config, progress):
            raise Refused(refusal)
    if speeding and speeding > (performance.settings(config)["max_repairs"]
                                - progress.get("performance_repair_attempts", 0)):
        raise Refused(_over("performance", speeding, progress.get("performance_repair_attempts", 0),
                            performance.settings(config)["max_repairs"]))
    remaining = behavior_repairs_left(config, progress)
    if repairing and remaining is not None and repairing > remaining:
        raise Refused(_over("behavior", repairing, progress["repair_attempts"], behavior_repair_limit(config)))
    if not ex._author_time_left(config):
        raise Refused("Too little job time remains for another author call")
    if not ex._tokens_left(config):
        raise Refused("The owner's token limit is spent: no further author call")
    progress["author_attempts"] += len(roles)
    progress["repair_attempts"] += repairing
    progress["optimization_attempts"] += optimizing
    if speeding:  # the key exists from a job's first performance repair on
        progress["performance_repair_attempts"] = progress.get("performance_repair_attempts", 0) + speeding


def _over(kind, needed, used, limit):
    """Why a request for ``needed`` repairs of ``kind`` (behavior, performance) is refused under the
    owner's limit on them, in numbers: what the request needs, what is left, what was used."""
    remaining = max(0, limit - used)
    return ("The owner's limit on " + kind + " repairs does not allow this request: it needs " + str(needed) + ", "
            + str(remaining) + (" is" if remaining == 1 else " are") + " left (" + str(used) + " of " + str(limit)
            + " used)")


def uncounted(exit_code, changed, rejected=False):
    """Whether an author call that ended with ``exit_code`` is not counted against the owner's
    limits: it was stopped at nanolize's time limit (an execution.TimeLimited, as the author's
    launcher reports it) and left drafts (``changed``) that were not refused. Those drafts stay
    for the next step, and the time that ran out is the job's, not one of the owner's calls; a
    call that was stopped with nothing to show is counted as before. The exit status 124 of a
    runner that stopped by itself before that time (a wrapper such as timeout with a limit of its
    own) is an ordinary failed call."""
    return isinstance(exit_code, ex.TimeLimited) and changed and not rejected


def refund(progress, roles, modes=None):
    """Take back what spend charged for ``roles`` with ``modes`` (the calls that are uncounted)."""
    speeding = 0 if modes is None else list(modes).count(SPEEDING)
    progress["author_attempts"] -= len(roles)
    progress["repair_attempts"] -= roles.count("repair") - speeding
    progress["optimization_attempts"] -= roles.count("optimize")
    if speeding:
        progress["performance_repair_attempts"] -= speeding


def _bound(ctx, base=None):
    """The newest comparison, delivery checks, installation and performance
    comparison of the current candidate's code (ledger.current; the comparison is ledger.compared,
    which falls back to a screen of exactly this candidate while its code has no full comparison;
    None for a kind not observed on it, as the performance comparison is in every job without
    performance acceptance), read once per tool call however many authors the call prepares
    feedback for. A fixed job's are ledger.latest's, unchanged.

    ``base``: the saved candidate the call's authors start from where that is not the job's current
    one (a parallel group's base). The evidence is then that candidate's code's (ledger.of_base,
    and for the comparison a screen of exactly that candidate while its code has no full one): a
    call is judged by the code it starts from, not by the candidate the job happens to hold."""
    if base is None or base == ledger.candidate(ctx.state):
        if not hasattr(ctx, "bound"):
            ctx.bound = {kind: (ledger.compared(ctx.state) if kind == "verification" else ledger.current(ctx.state, kind))[1]
                         for kind in ("verification", "checks", "installation", "performance")}
        return ctx.bound
    if getattr(ctx, "based", (None, None))[0] != base:
        found = {kind: ledger.of_base(ctx.state, kind, base)[1]
                 for kind in ("verification", "checks", "installation", "performance")}
        if found["verification"] is None:
            found["verification"] = ledger.latest(ctx.state, "verification", base)[1]
        ctx.based = (base, found)
    return ctx.based[1]


def _policy(ctx):
    """What plugin's repair policy remembers (the accepted candidate, a reverted optimization and its
    failures), rebuilt from the ledger once per tool call (strategies.advice.policy_progress): the
    job's own progress keeps none of it in this tool set."""
    if not hasattr(ctx, "policy"):
        from ..strategies import advice
        ctx.policy = advice.policy_progress(ctx.state)
    return ctx.policy


def role_mode(ctx, role, base=None):
    """Plugin's phase name for what an author call of ``role`` does. A repair is a delivery repair
    when the comparison bound to the current candidate leaves no behavior to repair but its owner
    delivery checks or its installation failed, as plugin's repair policy schedules one. An
    installation that did not run (its steps excluded where they cannot run) failed nothing: it is a
    gap, nothing an author repairs. It is a
    performance repair when the job holds its candidates to the original's performance, the
    evidence of the current candidate's code shows behavior acceptance and its performance
    comparison failed: then nothing of the behavior is left to repair, and the repair is for speed.

    ``base``: the saved candidate the call's authors start from where that is not the current one (a
    parallel group's base). The mode is then read from the evidence of that candidate's code
    (_bound): a repair that starts from a candidate that fails a check repairs its behavior, also
    while the job's current candidate keeps the behavior and ran slower, and it is a performance
    repair only where the failed measurement is of the code it starts from."""
    bound = _bound(ctx, base)
    report, checks, installation = bound["verification"], bound["checks"], bound["installation"] or {}
    delivery = (checks or {}).get("all_passed") is False or installation.get("status", "passed") not in {
        "passed", "not_configured", "not_run"}
    if role == "repair" and report is not None and delivery and not classify_verification_failures(
            ctx.read("plan.json"), report)["repairable"]:
        return "delivery_repair"
    if (role == "repair" and report is not None and performance.enabled(ctx.config)
            and performance_evidence.status(bound["performance"]) == "failed"):
        from .verify import bound_acceptance
        _, passed, installed = bound_acceptance(ctx, base)
        if stages.checks_accepted(ctx.read("plan.json"), report, passed, installed):
            return SPEEDING
    return ROLES[role]


def _count_findings(ctx, base=None, capabilities=None):
    """feedback.performance for a repair of behavior, in a job that judges performance: the count
    criteria that the comparison bound to the code the call starts from (_bound) shows failing
    (performance_evidence.counted_feedback), or None. The count files ran with that comparison's
    behavior checks, so nothing waits for a measurement. ``capabilities``: the request's own (a
    scope's, in a split of the repair): it is told the findings of those alone."""
    if not performance.enabled(ctx.config):
        return None
    try:
        contract = performance.contract(ctx.job_dir)
    except ValueError:  # a file that is no contract: nothing is told of it, and delivery names the gap
        return None
    return performance_evidence.counted_feedback(ctx.config, ctx.read("plan.json"), contract,
                                                  _bound(ctx, base)["verification"], capabilities or None)


def _observed(ctx, exit_code, base=None, authoring=None):
    """Plugin's safe author feedback for the current candidate, from the evidence bound to it (see
    _bound); {} before a comparison. ``base``: for the saved candidate a parallel group starts from
    where that is not the current one, from the evidence of that candidate's code. ``authoring``:
    the implementation workspace the feedback is for, or None for the job's own: whether the
    feedback says the rule on lent releases again is asked of the contract its reader has
    (rewrite.own_releases_ruled), which for an implementation workspace is the one written from
    the plan before its call, and for the job's own workspace the one that stands there."""
    bound = _bound(ctx, base)
    report, checks = bound["verification"], bound["checks"]
    if report is None:
        return {}
    plan = ctx.read("plan.json")
    installation = bound["installation"] or {
        "status": "unverified" if ctx.config.get("installation_checks") else "not_configured"}
    passed = None if checks is None else checks.get("all_passed") is True
    feedback = rewrite.safe_feedback(plan, report, exit_code, passed, installation, assertions=True,
                                     ruled=rewrite.own_releases_ruled(
                                         plan, ctx.job_dir / "authoring" if authoring is None else None))
    feedback["candidate_checks_passed"] = passed  # None: the owner's delivery checks were not observed on this code
    # What the performance comparison of this code established, once one measured it: the status for
    # every call; the findings are added for a performance repair and for an optimization of code
    # whose comparison failed (request_feedback).
    if performance.enabled(ctx.config) and performance_evidence.status(bound["performance"]) != "not_measured":
        feedback["performance"] = performance_evidence.author_feedback(plan, bound["performance"], findings=False)
    return feedback


@context("scopes")
def scopes_context(state):
    """The selected capabilities in scopes for short author sessions (scopes.partition); none before the freeze."""
    if state.checkpoint is None:
        return []
    from ..scopes import partition
    try:
        return partition(ex._read(state.job_dir / "plan.json"))
    except (OSError, ValueError, KeyError):
        return []


def missing_imports(ctx):
    """What the frozen checks import and the job's worktree cannot provide, as an author sees it
    (static_imports): read from the tree alone, so it holds before any check has run on it."""
    from ..static_imports import for_author, missing_imports as absent
    try:
        evidence = ctx.read("baseline-result.json").get("scope_evidence")
    except (OSError, ValueError):
        return []
    return for_author(ctx.read("plan.json"), absent(evidence, ctx.worktree)[0]) if evidence else []


def built_from_source(config, plan):
    """Whether the job builds a candidate from its source: ``plan`` (the job's) has a selected leaf of a
    compiled language whose designed files the verifier builds against every tree
    (leaf_test_validity.compiled_leaves), or the job measures a command claim with a build. A compiled
    file among an author's drafts is then a problem of the draft (save: rewrite.integrate's ``built``),
    and the job's authors are told so before they write (build_note)."""
    from ..leaf_test_validity import compiled_leaves
    return bool(compiled_leaves(plan)) or any(row.get("build") for row in performance.commands(config))


def build_lines(recipes=False, compiled=False):
    """The lines of an author's prompt about what its job builds (rewrite.author_prompt's ``build``), or
    None where it has none. ``recipes``: the job's own preparation builds its trees (builds), so a
    candidate on which the owner's recipes fail was not built and no check of it runs. ``compiled``: a
    save of the job refuses a compiled file among the drafts (built_from_source)."""
    lines = ([prompts.text("author.prompt.build")] if recipes else []) \
        + ([prompts.text("author.prompt.compiled_files")] if compiled else [])
    return "\n".join(lines) or None


def build_note(config):
    """build_lines for the job with the configuration ``config``, as the caller of an author gives them
    (execution._run_runner). Whether a save refuses a compiled draft is asked of the job's plan as the
    save asks it. A caller without a job's plan and without recipes of a job (a standalone repair, whose
    candidate is taken over by another step that refuses no such file) has none of these lines."""
    try:
        plan = ex._read(Path(config["job_dir"]) / "plan.json")
    except (KeyError, TypeError, OSError, ValueError):
        plan = None
    return build_lines(recipes=builds(config), compiled=isinstance(plan, dict) and built_from_source(config, plan))


# The two notes of a failed preparation, each by the call that names its entry (the catalog's check of which
# entries the code uses reads the ids from such calls): the note with ``places`` where its slot is.
_FAILURE_NOTES = {
    "author.feedback.preparation_failure":
        lambda places: prompts.render("author.feedback.preparation_failure", places=places),
    "author.feedback.candidate_not_built":
        lambda places: prompts.render("author.feedback.candidate_not_built", places=places),
}


def failure_note(key):
    """The note of a failed preparation whose entry is ``key`` (author.feedback.preparation_failure for the call
    of the scope that owns the build's files, author.feedback.candidate_not_built for a repair of a candidate
    that was not built), with the sentences on which lines of a recipe's output give a place and on what a
    recipe without one can mean. They are an entry of their own (author.feedback.preparation_failure.places)
    and stand in either note where its slot is: a call reads one of the two notes, and the limitation of a
    candidate that was not built (author.feedback.field.candidate_not_built) points to whichever it reads."""
    return _FAILURE_NOTES[key](prompts.text("author.feedback.preparation_failure.places"))


def request_feedback(ctx, asked, *, authoring=None, previous=None, concurrent=False, base=None, across=False,
                     beside=None):
    """The author's feedback for one call (``asked``, see request): plugin's safe feedback from the
    evidence bound to exactly the code the author starts from, the repair strategy of the call's
    role (from the policy's memory, see _policy), why the job's last attempt was refused, the
    controller's request, the cross-round memory for ``authoring``'s drafts (the issue handoff, what
    it omits and the complete history of the issues this call targets), the owner's answers and why
    the contract in force was saved. ``concurrent``: an implementation workspace's call, whose brief
    for a scope says that other scopes are written at the same time (scopes.brief), and ``across``:
    that those scopes lie in more than one dependency layer (scopes.across_layers), which only a
    call that writes a first draft is told; ``beside``: the other scopes its group writes at the
    same time, in a job in parallel mode (workspaces._beside), which a first draft's brief names. ``base``: the
    saved candidate the call starts from where that is not the job's current one (a parallel
    group's): the call's mode, what it is told failed and what a performance repair is told was
    measured are then read from that candidate's evidence (role_mode, _observed), and
    ``started_from`` names the candidate. An optimize call that starts from code whose performance
    comparison failed is told what was measured as a performance repair is (the failed benchmarks:
    they are what its stage instruction says the call is for), and is still an optimization, counted
    as one."""
    from .. import controller_memory
    from .manage import answered
    views = controller_memory.feedback(
        ctx.config, ctx.state, authoring=authoring, previous=previous, replayed=_replayed(ctx),
        capabilities=asked["capabilities"] or None, issue_ids=asked["issue_ids"] or None)
    handoff = views["handoff"]
    started = base if base is not None and base != ledger.candidate(ctx.state) else None
    if started is not None:
        # A group that starts from another saved candidate than the job's current one: its workspace was
        # made from that candidate's files, so what was observed on that candidate's code is what its
        # author starts from, and the feedback says which candidate that is. Before: such a request was
        # told nothing of what its candidate fails, since its drafts are not the current candidate's.
        feedback = {**_observed(ctx, None, started, authoring), "started_from": started}
    else:
        # Evidence describes the candidate: once the drafts differ from it, nothing is known to fail or pass.
        feedback = (_observed(ctx, (handoff["previous_attempt"] or {}).get("exit_code"), authoring=authoring)
                    if handoff["current"]["draft_matches_candidate"] else {})
    if started is None and handoff["current"]["draft_matches_candidate"] and "missing_imports" not in feedback:
        # No comparison describes this code yet: what the checks import and it lacks is still known.
        absent = missing_imports(ctx)
        if absent:
            feedback["missing_imports"] = absent
    if started is None and handoff["current"]["draft_matches_candidate"] and asked["role"] != "reviewer":
        # Names that the files the job keeps as the original's import from the code this call's capabilities
        # own, and that the candidate does not provide (joins.told: read from the source, whatever a check
        # says). A kept file is never edited, so only the author of the rewritten file can put a name back.
        from . import joins
        lacking = joins.told(ctx, asked["capabilities"] or None)
        if lacking:
            feedback["carried_joins"] = {"note": prompts.text("author.feedback.carried_joins"), "missing": lacking}
    mode = role_mode(ctx, asked["role"], base)
    if mode in STRATEGY:
        policy = _policy(ctx)
        feedback["repair_strategy"] = stages.feedback(policy, mode, policy.get("reverted_failures"),
                                                      performance=bool(performance.told(ctx.config)))
    elif asked["role"] == "reviewer":
        feedback.pop("repair_strategy", None)  # a reviewer repairs nothing
    if asked["role"] != "repair":
        feedback = rewrite.without_assertions(feedback)  # what a failed assertion compared is told to a repair alone
        if asked["role"] == "optimize" and (feedback.get("performance") or {}).get("status") == "failed":
            # An optimization of code whose comparison failed is for the failed benchmarks, as its stage
            # instruction says: it is told them as a performance repair is, and the original files of
            # their capabilities head the ones it is lent (source_reference.asked reads the findings).
            # Before: it read the status alone and could not tell which benchmarks the call was for. It
            # is no performance repair and spends none, so repairs_left is all the owner still allows. A
            # call that names capabilities is told the failed benchmarks of those (author_feedback).
            spent = performance_evidence.repairs(ctx.config, ctx.state.progress)
            feedback["performance"] = performance_evidence.author_feedback(
                ctx.read("plan.json"), _bound(ctx, base)["performance"], max(0, spent["max"] - spent["used"]),
                capabilities=asked["capabilities"] or None)
    elif mode == SPEEDING:
        # The repair for performance is told what was measured: each failed benchmark's id, its one
        # sentence and how much slower this code ran. The original files of the failed benchmarks'
        # capabilities head the ones it is lent (source_reference.asked reads the findings). Also when
        # the drafts are not the candidate (a save sent them back, or a call was stopped with
        # drafts): the candidate's measured slowness is why this call is made, and it is charged as
        # a performance repair.
        spent = performance_evidence.repairs(ctx.config, ctx.state.progress)
        feedback["performance"] = performance_evidence.author_feedback(
            ctx.read("plan.json"), _bound(ctx, base)["performance"], max(0, spent["max"] - spent["used"] - 1))
    elif "performance" not in feedback and (feedback.get("failed_obligations") or feedback.get("candidate_defects")):
        # A repair of behavior, of code nothing was measured for: it is also told the count criteria the
        # same comparison showed failing, and repairs them with the behavior. (Where the behavior holds
        # and only those fail, the repair is the performance repair above, after the measurement.)
        counted = _count_findings(ctx, base, asked["capabilities"])
        if counted:
            feedback["performance"] = counted
    refused = ctx.job_dir / "attempts" / str(ctx.checkpoint["attempt"]) / "rejection.json"
    if authoring is None and refused.is_file():  # the job's last attempt: its author is told why, as before
        feedback["rejected_output"] = {key: value for key, value in ex._read(refused).items() if key != "phase"}
    # Files of the author's that the job's last integration left out, as far as they are still among
    # its drafts: the verifier provides its own there. A reviewer changes no file and is not told.
    left_out = (rewrite.ignored_feedback(refused.parent, ctx.job_dir / "authoring")
                if authoring is None and asked["role"] != "reviewer" else None)
    if left_out:
        feedback["ignored_files"] = left_out
    # Paths the verifier's own settings in that candidate name and it does not hold, told the same way.
    unresolved = (rewrite.unresolved_feedback(refused.parent, ctx.job_dir / "authoring")
                  if authoring is None and asked["role"] != "reviewer" else None)
    if unresolved:
        feedback["unresolved_configuration_references"] = unresolved
    if (authoring is None and started is None and asked.get("scope") and asked["role"] != "reviewer"
            and handoff["current"]["draft_matches_candidate"]):
        # The candidate's preparation failed for good and the job can tell whose files the recipes read
        # (freeze.build_failure): a call for that scope, on drafts that are still that candidate, is told
        # at which lines of the author's own files the recipes' output places its errors. Places, and no
        # word of the output: a recipe runs the candidate's build files beside the verifier's tests, so
        # its text could carry a test to an author. A call for another scope is told nothing, since its
        # author is lent other files and would only write on top of the failure.
        failed = build_failure(ctx.state)
        if failed is not None and failed["scope"] == asked["scope"]:
            feedback["preparation_failure"] = {"note": failure_note("author.feedback.preparation_failure"),
                                               **{key: failed[key] for key in (
                                                   "recipes", "more", "kept_files", "kept_files_more", "kept_places")
                                                  if key in failed}}
    if (authoring is None and started is None and asked["role"] == "repair" and "preparation_failure" not in feedback
            and handoff["current"]["draft_matches_candidate"]):
        # A repair of a candidate that does not build (freeze.not_built: its comparison regressed for every
        # check, candidate_not_built): whichever scope the call names, it is told which recipes failed and the
        # places in the author's own files that their output names, under the bound above (places, never text).
        # Before, a job whose recipes declare no inputs told no author anything of a build that failed.
        from .freeze import unbuilt_told
        unbuilt = unbuilt_told(ctx.state)
        if unbuilt is not None:
            feedback["preparation_failure"] = {"note": failure_note("author.feedback.candidate_not_built"), **unbuilt}
    feedback["controller_request"] = asked
    from ..scopes import brief
    # The first draft of a scope is written to the scope's part of the size target (scope_size). A repair,
    # an optimization and a review are told none: a repair may grow, and nothing is asked for size alone.
    size = scope_size(ctx, asked["scope"], authoring) if asked["role"] == "implement" and asked.get("scope") else None
    # A part of a group cut into parts is a division of the first draft: only an implement call reads it,
    # with how many of the part's files an earlier call left in the workspace it starts in (part_present).
    drafting = asked["role"] == "implement"
    scope = brief(ctx.read("plan.json"), asked["capabilities"], asked.get("scope"), concurrent=concurrent, size=size,
                  drafting=drafting, present=part_present(ctx, asked["scope"], authoring) if drafting and asked.get("scope") else None,
                  across=across, beside=beside)
    if scope:  # a call for named capabilities: what belongs to it and what to leave alone
        feedback["scope_brief"] = scope
    for key in ("handoff", "repair_history", "repair_context"):
        feedback[key] = views[key]
    feedback["clarifications"] = answered(ctx.job_dir)
    feedback["contract_refinement"] = _refinement(ctx)
    overlap = _overlap(ctx, authoring)
    if overlap:  # the owner has the drafts compared with the original: what the author starts from repeats it this much
        feedback["original_overlap"] = overlap
    return feedback


def scope_size(ctx, scope, authoring=None):
    """What an implement call for the scope ``scope`` is told of its size, in the workspace ``authoring``
    (the job's own by default): the scope's part of the size target that is left for a workspace
    (scopes.size_share, with what the job's record says the verifier's own files count in every
    candidate) and ``workspace_tokens_at_start``, what the workspace counts now, as the count command
    of the author's prompt counts it (token_count): the command counts the whole workspace, so what
    the call's files add to that number is what its author holds against the share. None where the
    plan gives nothing to tell; no starting count where the workspace cannot be counted, nor where
    the scope is told no share to hold it against (size_share: the target does not bind the scope,
    or no size of the workspace meets it). It only tells: the target stays advisory, and no call is
    made, skipped or refused for it."""
    from ..scopes import size_share
    try:
        held = ctx.read("rewrite-state.json").get("verifier_tokens")
    except (OSError, ValueError, AttributeError):
        held = None
    share = size_share(ctx.read("plan.json"), scope, held)
    if share is None or "share_tokens" not in share:
        return share  # nothing, or no number to write to: the target does not bind the scope, or cannot be met
    try:
        from ..token_count import count
        share["workspace_tokens_at_start"] = count(ctx.job_dir / "authoring" if authoring is None else authoring)["total_tokens"]
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, ex.WORKER_STOPS):
            raise  # the count's notes are entries of the prompt catalog: one that cannot be used is no count that failed
    return share


def part_present(ctx, scope, authoring=None):
    """How many original files of the scope ``scope``, one part of a group cut into parts, already have
    a file at their path in the workspace ``authoring`` (the job's own by default), before its
    author starts; None for a scope that is no such part. The author of an earlier part may have
    written there, though each part is told that the other parts' files are other calls'. The
    part's author is told the number as a fact (scopes.brief: ``present``). Nothing here reads
    what the files hold: whether they are the part's finished code is its author's to judge, and
    the part gets its call whatever is there. (A reading of the files that left such a call out
    was tried and taken out again: what it could not tell from finished code was delivered.)"""
    from ..scopes import find
    found = find(ctx.read("plan.json"), scope)
    if not found or not found.get("parts"):
        return None
    return _files_there(ctx.job_dir / "authoring" if authoring is None else Path(authoring), found["files"])


def scope_present(ctx, scope, authoring=None):
    """How many original files of the scope ``scope``, a part of a group or a whole scope, have a
    file at their path in the workspace ``authoring`` (the job's own by default); None for an id
    the plan's partition has not. Counted as part_present counts, and read for one thing: whether
    a first implementation's session that changed nothing left its scope unwritten (WROTE_NOTHING)."""
    from ..scopes import find
    found = find(ctx.read("plan.json"), scope)
    if not found:
        return None
    return _files_there(ctx.job_dir / "authoring" if authoring is None else Path(authoring), found.get("files") or [])


def _files_there(root, files):
    """How many of the paths ``files`` are a file, and no link, below ``root``."""

    def there(path):
        # A path that cannot be looked at (a directory on the way that an earlier call left unsearchable) is
        # not counted, as the count of the workspace's size passes over it: the number is a fact for the
        # brief, and an error here would end the step before the part's call, which is made whatever is there.
        try:
            return (root / path).is_file() and not (root / path).is_symlink()
        except OSError:
            return False

    return sum(1 for path in files if there(path))


def _overlap(ctx, authoring=None):
    """feedback.original_overlap for the drafts in ``authoring`` (the job's own by default): the
    limits on every call once the job tells its authors (original_overlap.active), with the
    drafts' numbers once there are drafts; None until then."""
    if not original_overlap.active(ctx.config, ctx.state.progress):
        return None
    root = ctx.job_dir / "authoring" if authoring is None else Path(authoring)
    drafts = ex._draft_files(root)
    found = original_overlap.measure(ctx.config, root, drafts) if drafts else None
    return original_overlap.feedback(ctx.config, ctx.state.progress, found)


def _refinement(ctx):
    """Why the contract in force was saved, with its notes and environment notes (contract.refinement):
    the owner's reviewed contract's until the state head names another one."""
    from . import contract
    current = ledger.head(ctx.state.progress).get("contract", contract.INITIAL)
    return contract.refinement(None if current == contract.INITIAL else ledger.get(ctx.job_dir, ctx.state.history, current))


def _usage(config, since):
    """What one author call reported it used, as runner.json shows it, kept with the call when it ends
    (``usage``, see _call_usage): the usage lines its runner sessions in the job's own workspace wrote
    after the job's first ``since`` lines, added up (a fixed job's scoped first implementation is
    several sessions and one call). None when no session reported any."""
    lines = [line for line in ex.author_usage(config["job_dir"])[since:] if line.get("workspace") == "job"
             and line.get("status") == "reported" and type(line.get("tokens")) is int]
    if not lines:
        return None
    kinds = ("input_tokens", "cached_input_tokens", "output_tokens")
    return {"status": "reported", "tokens": sum(line["tokens"] for line in lines), "cost": None,
            **{key: sum(line.get(key, 0) for line in lines) for key in kinds if any(key in line for line in lines)}}


def _call_usage(call):
    """What the author call ``call`` used, as it was kept when the call ended (_usage); None when its
    runner reported none, no author ran or the call is on record without it."""
    return (call or {}).get("usage")


def _runner_result(attempt, mode, call, started, usage=None, **source):
    """An attempt's runner.json, which the run page reads: ``call`` is the summary of the author
    call whose drafts the attempt is about (None: no author was called for them)."""
    return {"exit_code": call.get("exit_code") if call else 0, "attempt": attempt, "phase": mode,
            "runner_invoked": bool(call),
            "duration_seconds": call.get("seconds") if call else round(time.time() - started, 4),
            "usage": usage or {"status": "unavailable", "tokens": None, "cost": None}, **source}


def refuse(ctx, checkpoint, progress, attempt, mode, exit_code, rejection, *, restore=None, seal=True,
           generated=None):
    """Record that the job's attempt ``attempt`` was refused, count it and seal it as a used
    attempt. ``restore`` (the drafts saved before an author call) puts those drafts back; the
    refused ones are kept as evidence.

    ``generated`` is the digest of the drafts a save of the job's own drafts refused and left in
    place. The first save that refuses the same drafts again for the same reason, with no author
    call of the job that ran in between (run_agent forgets them once one has), is the same
    rejected output: a used attempt, but not one more of the rejections in a row that pause a
    job. Only that one: a third save of them counts again, so saving without writing still
    pauses the job. A restore or a merge passes none, so what authors in workspaces were paid
    for and is refused counts every time, as does an author of the job that ran and is refused
    again, whatever it wrote.

    Without ``seal`` (an author call counted after it ends, the fixed pipeline's) nothing is
    sealed: the decision that follows (evaluate_acceptance(adopt=true)) seals the refusal, and a
    resume before it runs the attempt again under its number. The progress then also keeps what
    plugin's pipeline keeps of a refusal: a refused optimization, and the mode of the last
    verified candidate as the job's phase."""
    attempt_dir = ctx.job_dir / "attempts" / str(attempt)
    if restore is not None:
        stages.discard_drafts(ctx.job_dir / "authoring", restore, attempt_dir / "rejected-output")
    ex._save(attempt_dir / "rejection.json", {"attempt": attempt, "phase": mode, "runner_exit_code": exit_code,
                                              **rejection})
    progress["rejected_attempts"] = progress.get("rejected_attempts", 0) + 1
    refused = [rejection["reason"], generated] if generated is not None and restore is None else None
    known = progress.get("refused_drafts")
    repeated = refused is not None and known == refused  # their first repeat; later ones find the mark below
    # A runner that could not run produced nothing to refuse.
    if rejection["reason"] != "runner_unavailable" and not repeated:
        progress["consecutive_rejections"] = progress.get("consecutive_rejections", 0) + 1
    if repeated:
        progress["refused_drafts"] = [*refused, "repeated"]
    elif refused is not None and (known or [])[:2] != refused:
        progress["refused_drafts"] = refused
    elif restore is not None:
        progress.pop("refused_drafts", None)  # other drafts are back: the refused ones are evidence only
    if seal:
        ex._checkpoint(ctx.config, "frozen", checkpoint["frozen_hashes"], attempt,
                       [attempt_dir / "rejection.json", *carried(checkpoint, ledger_of=ctx.job_dir)], progress=progress)
        return
    if progress["phase"] == "task_optimization":
        progress.setdefault("failed_optimizations", []).append(
            {"attempt": attempt, "phase": progress["phase"], "reason": "rejected_output", "failed_checks": []})
    if progress.get("verified_attempt"):
        progress["phase"] = progress.get("verified_phase") or progress["phase"]
    ex._save(ctx.job_dir / stages.STATE, progress)


def reviewed(save, review, report, **call):
    """What a reviewer's call returns of its report, as the ``review`` entry of the call's result ({}
    for a call of another role, whose ``review`` is None): what reviewer_report.take made of the
    file, and for a report that was made the id of the artifact that holds every finding of it
    (``save`` keeps it, with what names the call: ``call``)."""
    if review is None:
        return {}
    if report is not None:
        review = {**review, "artifact": save("review", {**report, **call, "role": "reviewer"})["id"]}
    return {"review": review}


@tool("run_agent", "rewrite", "Call the owner's author once in the authoring workspace, where it may read the "
      "original's files of the capabilities the call is for (lent read-only for the length of the call). The call only "
      "writes drafts: nothing is integrated or verified until save_candidate. role is implement, repair, optimize "
      "or reviewer (a reviewer changes no generated file: its changes are discarded and the call is rejected; "
      "its report comes back as review in the result: status reported, missing or invalid, a summary and findings). "
      "instructions and the selected capabilities or issue ids the call targets reach the author as "
      "feedback.controller_request, with the complete history of the targeted issues. Each call is one author "
      "attempt, counted before it starts (charge after: the fixed pipeline's call, see _pipeline_call).",
      params={**REQUEST, "charge": CHARGE, "scope": SCOPE}, requires=authorable,
      effects="invoke_runner write_state")
def run_agent(ctx, role="implement", instructions=None, capabilities=None, issue_ids=None, charge="before", scope=None):
    from ..controller_memory import changes
    if charge == "after":
        if instructions or capabilities or issue_ids or scope:
            raise Refused("A call counted after it ends is the fixed pipeline's: it takes no request")
        return _pipeline_call(ctx, role)
    config, job_dir, checkpoint = ctx.config, ctx.job_dir, ctx.checkpoint
    authoring, frozen_hashes = job_dir / "authoring", checkpoint["frozen_hashes"]
    if scope:  # the call is for one scope of the context's list: its capabilities, and for a part of a group that part
        capabilities = scope_capabilities(ctx, scope, capabilities)
    asked = request(ctx, role, instructions, capabilities, issue_ids)
    if scope:
        asked["scope"] = scope
    unchanged_worktree(ctx, checkpoint)  # before anything is spent or sealed
    if stages.unreadable_drafts(authoring):
        # The drafts are copied before the author starts, so that a refusal can put them back (save_drafts).
        raise Refused("The drafts hold files that cannot be read, so no author call can start from them: "
                      "save_candidate with restore_drafts puts back the drafts from before the call that left them")
    progress, mode = ex._progress(config), role_mode(ctx, role)
    feedback = request_feedback(ctx, asked)
    spend(config, progress, [role], [mode])
    attempt, earlier = number(ctx), progress.get("author_call")
    # Counted and sealed with its request before the author starts: neither a stop nor a kill hands
    # the call back, and a call that never returns stays on record as unfinished. A reviewer's call
    # is no mode of the drafts: they stay what the call before it made them.
    progress.update(author_call={"attempt": attempt, "mode": mode, "status": "running"},
                    **({} if role == "reviewer" else {"phase": mode}))
    if "preparation_failure" in feedback and asked.get("scope"):
        # The call is told where the candidate's build failed: on record with the call, by the candidate it is
        # told of, so that the job knows a failure after this telling from one nobody was told (freeze.build_told).
        from .freeze import BUILD_TOLD
        progress[BUILD_TOLD] = {**(progress.get(BUILD_TOLD) or {}), asked["scope"]: checkpoint["attempt"]}
    if "carried_joins" in feedback:
        # The call is told names that kept files import and the candidate lacks: on record with the call,
        # so that the mainline makes no second call for the same names of its scope (joins.called).
        from . import joins
        joins.noted(ctx, progress, asked.get("scope"))
    path = job_dir / CALLS / ("author-request-" + records.digest(feedback)[:12] + ".json")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    ex._save(path, feedback)
    checkpoint = ex._checkpoint(config, "frozen", frozen_hashes, checkpoint["attempt"],
                                carried(checkpoint, ledger_of=job_dir), progress=progress, control_feedback=path)
    ex._install_control_feedback(job_dir, checkpoint)
    if "preparation_failure" in feedback:  # said as what it is, in an event of its own
        # The build's own call for its scope, or a repair of a candidate that was not built (request_feedback).
        unbuilt = feedback["preparation_failure"].get("note") == failure_note("author.feedback.candidate_not_built")
        ex._event(job_dir, "refactoring", UNBUILT_EVENT if unbuilt else BUILD_EVENT, attempt=attempt,
                  event_codes=["candidate_not_built_repair" if unbuilt else "candidate_preparation_author_call"])
    else:
        ex._event(job_dir, "refactoring", SPEEDING_EVENT if mode == SPEEDING else EVENTS[role], attempt=attempt)
    before, kept = ex._draft_files(authoring), drafts_before(job_dir, attempt)
    shutil.rmtree(kept, ignore_errors=True)  # an earlier call's for this attempt
    stages.save_drafts(authoring, kept)
    if role == "reviewer":
        reviewer_report.clear(authoring)  # a report is this call's: what stands in its place goes first
    log = job_dir / "runner.log"
    log_start, started, used = log.stat().st_size if log.is_file() else 0, time.time(), len(ex.author_usage(job_dir))
    exit_code = ex._run_runner(config, ex._work_deadline(config), mode=mode)
    # A reviewer's report is taken before anything of the call is judged, so that no outcome leaves the
    # file behind; it is about the drafts the call found, which are the ones it leaves.
    review, report = (reviewer_report.take(config, authoring, ctx.read("plan.json")["selection"]["kept"], before or {})
                      if role == "reviewer" else (None, None))
    after = ex._draft_files(authoring)  # before a rejection puts the earlier drafts back
    changed = after is None or after != before  # unreadable drafts (links) cannot show that nothing changed
    # Frozen inputs and sealed evidence cannot drift during an author call.
    ex._frozen_unchanged({**frozen_hashes, **checkpoint["artifact_hashes"]})
    ex._original(config)
    if ex._text_git(ctx.worktree, "symbolic-ref", "--short", "HEAD") != config["branch"]:
        raise RuntimeError("The runner changed the isolated branch")
    unchanged_worktree(ctx, checkpoint)  # the author wrote only drafts: the seals below hold the candidate
    problem, rejection = ex._authoring_repository_problem(authoring), None
    if problem is not None:
        # The authoring repository belongs to the job: drop the runner's Git history, references,
        # remotes and links, then reject the call.
        ex._reset_authoring_repository(authoring)
        rejection = ex._repository_rejection(problem)
    elif role == "reviewer" and changed:
        rejection = {"reason": "reviewer_changed_files",
                     "message": "A reviewer reads and reports and changes no generated file; this call's "
                                "changes were discarded."}
    elif exit_code != 0 and before is not None and after == before:
        limit = ex._runner_unavailable(config, log_start)
        rejection = ({"reason": "runner_unavailable", "message": "The rewrite runner could not run: " + limit}
                     if limit else {"reason": "runner_failed_without_output",
                                    "message": "The rewrite runner exited with status " + str(exit_code)
                                               + " without changing any generated file."})
    call = {"attempt": attempt, "mode": mode, "status": "completed" if exit_code == 0 else "failed",
            "exit_code": exit_code, "seconds": round(time.time() - started, 4), "usage": _usage(config, used)}
    receipt = {"attempt": attempt, "role": role, "mode": mode, "source": "author", "exit_code": exit_code,
               "changes": None if before is None or after is None else changes(before, after),
               "generated_sha256": _generated(after)}
    limited = uncounted(exit_code, changed, rejection is not None) and role != "reviewer"
    if limited:  # stopped at nanolize's time limit with drafts: they stay, and the call is given back (sealed below)
        refund(progress, [role], [mode])
        receipt["time_limited"] = True
    if rejection is not None and rejection["reason"] == "runner_unavailable":
        # A session the model service refused is no call of the owner's limit either: at a job's last
        # allowed call it would otherwise end the job for good, with nothing generated. Its receipt says
        # so, as a workspace call's does, and the advice counts no such call (strategies.advice).
        refund(progress, [role], [mode])
        receipt["unavailable"] = True
    # The call that made the drafts, which save_candidate files with the candidate they become: this
    # one, or after a reviewer or a rejection (the drafts are back as they were) the call before it.
    progress.pop("author_call")
    if rejection is None and role != "reviewer":
        progress["author_call"] = call
        progress.pop("refused_drafts", None)  # an author ran: what a save refuses next is its output (refuse)
    elif earlier and earlier["status"] != "running":
        progress["author_call"] = earlier
    if rejection is None:
        # How much of the drafts is the original line for line. Under "auto" drafts over a limit turn
        # the telling on, which the checkpoint below seals; a reviewer wrote nothing to measure.
        found = original_overlap.measure(config, authoring, after) if after and role != "reviewer" else None
        original_overlap.observe(config, progress, found)
        if role != "reviewer":  # what the next save judges, and the rewrite a refused save waited for
            original_overlap.wrote(config, progress, original_overlap.written(before, after))
        ex._checkpoint(config, "frozen", frozen_hashes, checkpoint["attempt"], carried(checkpoint, ledger_of=job_dir),
                       progress=progress, control_feedback=path)
        told = reviewed(ctx.save, review, report, attempt=attempt)
        ctx.save("agent", {**receipt, "status": call["status"]})
        wrote_nothing(ctx, asked, role, exit_code, changed, attempt)  # said on the record, once the call is sealed
        overlap = None if role == "reviewer" else original_overlap.of_call(config, progress, found, before, after)
        return {"outcome": call["status"], "attempt": attempt, "role": role, "mode": mode, "exit_code": exit_code,
                "changes": receipt["changes"] and receipt["changes"]["counts"], **({"counted": False} if limited else {}),
                **({"original_overlap": overlap} if overlap else {}), **told}
    codes, attempt_dir = ex._rejection_codes(rejection), job_dir / "attempts" / str(attempt)
    attempt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ex._save(attempt_dir / "runner.json", _runner_result(attempt, mode, call, started, _call_usage(call)))
    refuse(ctx, checkpoint, progress, attempt, mode, exit_code, rejection, restore=kept if changed else None)
    # A rejected reviewer's report is about the drafts that are back: it comes back with the rejection.
    told = reviewed(ctx.save, review, report, attempt=attempt)
    ctx.save("agent", {**receipt, "status": "rejected", "reason": rejection["reason"], "codes": codes})
    if rejection["reason"] == "runner_unavailable":
        # Asking again would only spend attempts: the job pauses until the owner resumes it.
        raise ex.RunnerOutputRejected(rejection["message"] + "; resume the job once the runner can run again.",
                                      rejection["reason"])
    return {"outcome": "rejected", "attempt": attempt, "role": role, "mode": mode, "exit_code": exit_code,
            "reason": rejection["reason"], "codes": codes, **told}


def _generated(files):
    """A receipt's digest of the generated drafts ``files``: None when they cannot be read, or when a
    name is no text (bytes no file system encoding decodes, which integration refuses anyway)."""
    try:
        return None if files is None else records.digest(files)
    except UnicodeEncodeError:
        return None


# The code of the event, and the event, of a first implementation's session for a scope that ended with exit
# status 0, changed no generated file and left none of the scope's files in the workspace: the scope is
# unwritten. Met where no command of a session could start (codex_boundary: the program's directory closed):
# four such sessions each said that they had changed nothing and ended well, each was counted as a call that
# was made, the candidates saved after them held an earlier candidate's files, and the job went on to the
# next scope. The event says so on the job's record; what the job does about it is not decided here (the
# call stays counted and completed, as it was).
WROTE_NOTHING = "author_wrote_nothing"


def wrote_nothing(ctx, asked, role, exit_code, changed, attempt, authoring=None):
    """Say in an event (WROTE_NOTHING) that the author session of the call ``asked`` wrote nothing
    for a scope that is unwritten; True when it was said. Only a first implementation's call for
    one scope (``role`` implement), that ended well (``exit_code`` 0) with no generated file
    changed (``changed``), and only where none of the scope's files is there: a session that
    found its scope written and left it has done what was asked."""
    scope = asked.get("scope")
    if role != "implement" or not scope or exit_code != 0 or changed or scope_present(ctx, scope, authoring) != 0:
        return False
    ex._event(ctx.job_dir, "refactoring",
              "The author session for the scope " + str(scope) + " (attempt " + str(attempt) + ") ended with exit "
              "status 0 and wrote nothing: no generated file changed, and none of the scope's files is in the "
              "workspace. The scope is unwritten. The call is counted as made and the job goes on; what the "
              "session said last is in the job's private runner.log.",
              attempt=attempt, event_codes=[WROTE_NOTHING])
    return True


def drafts_before(job_dir, attempt):
    """Where the drafts from before the latest author call for attempt ``attempt`` are kept (a
    refused save puts them back, see save)."""
    return Path(job_dir) / "attempts" / str(attempt) / "drafts-before"


def _sessions(ctx, mode, attempt):
    """The author session, or sessions, of one fixed pipeline call; returns the exit status of the last.

    The first implementation of a selection that is more than one scope (scopes.partition) is
    written scope by scope: one session for each, in order, in the same workspace, each told what
    its scope is (SESSION in the control directory, named by the prompt, with the scope's part of
    the size target: scope_size) so that no session's
    context grows with the whole repository, and each is lent the original's files of its scope
    (source_reference.asked reads SESSION). They are one author call and one attempt. A session
    that fails, or that the time limit stops, ends the call with what was written so far; so does
    too little time, or no token of the owner's limit, for the next one. Every other call is one
    session, as it always was."""
    from ..scopes import brief, partition
    config = ctx.config
    plan = ctx.read("plan.json")
    scoped = partition(plan) if mode == "initial" else []
    if len(scoped) < 2:
        return ex._run_runner(config, ex._work_deadline(config), mode=mode)
    told, code = ctx.job_dir / "authoring" / rewrite.CONTROL / SESSION, 0
    try:
        for number, scope in enumerate(scoped, 1):
            # Each session is told its scope's part of the size target, as a controller job's call for a scope is,
            # and a part of a larger group how many of its files an earlier session left there (part_present).
            ex._save(told, {"session": number, "sessions": len(scoped),
                            **brief(plan, scope["capabilities"], scope["id"], size=scope_size(ctx, scope["id"]),
                                    present=part_present(ctx, scope["id"]))})
            ex._event(ctx.job_dir, "refactoring", "Author session " + str(number) + " of " + str(len(scoped))
                      + " of the first implementation: one scope of the selected graph.", attempt=attempt)
            code = ex._run_runner(config, ex._work_deadline(config), mode=mode, session=True)
            if code != 0 or (number < len(scoped) and not (ex._author_time_left(config) and ex._tokens_left(config))):
                break
    finally:
        told.unlink(missing_ok=True)
    return code


def _pipeline_call(ctx, role):
    """run_agent with charge "after": the fixed pipeline's author call, in the mode the adopted
    decision scheduled (the job's phase; ``role`` must name it). The author works from the
    feedback that decision installed (none before the first candidate), and the call is counted
    when it ends but sealed only with what follows: its drafts saved as a candidate or refused
    (save_candidate), or, for a call that left nothing to save, the decision on its refusal. A
    call interrupted before that runs again under its number and is counted once."""
    config, job_dir, checkpoint = ctx.config, ctx.job_dir, ctx.checkpoint
    if not pipeline(config):
        raise Refused("Only the fixed pipeline's author call is counted after it ends; a controller job's is "
                      "counted before it starts")
    progress = ex._progress(config)
    mode = progress["phase"]
    if ROLES.get(role) != mode and not (role == "repair" and mode in {"delivery_repair", SPEEDING}):
        raise Refused("The adopted decision scheduled " + str(mode) + ", not a call of role " + role)
    if not ex._attempt_available(config, checkpoint["attempt"]):
        raise Refused("No author attempt remains")
    if not ex._tokens_left(config):
        raise Refused("The owner's token limit is spent: no further author call")
    if not (checkpoint["phase"] == "frozen" and checkpoint["progress"] == progress):
        # The pre-attempt progress; a frozen checkpoint sealing exactly this is reused.
        checkpoint = ex._checkpoint(config, "frozen", checkpoint["frozen_hashes"], checkpoint["attempt"],
                                    carried(checkpoint, ledger_of=job_dir), progress=progress)
    attempt, authoring = checkpoint["attempt"] + 1, job_dir / "authoring"
    attempt_dir = job_dir / "attempts" / str(attempt)
    attempt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (attempt_dir / "rejection.json").unlink(missing_ok=True)
    ex._event(job_dir, "refactoring", SPEEDING_EVENT if mode == SPEEDING else EVENTS["implement"], attempt=attempt)
    started, before = time.time(), ex._draft_files(authoring)
    stages.save_drafts(authoring, drafts_before(job_dir, attempt))  # an interrupted run's copy is kept
    log = job_dir / "runner.log"
    log_start, used = log.stat().st_size if log.is_file() else 0, len(ex.author_usage(job_dir))
    exit_code = _sessions(ctx, mode, attempt)
    progress["author_attempts"] += 1
    if mode in {"behavior_repair", "delivery_repair"}:
        progress["repair_attempts"] += 1
    elif mode == SPEEDING:  # counted apart from behavior repairs, against the owner's own limit on them
        progress["performance_repair_attempts"] = progress.get("performance_repair_attempts", 0) + 1
    elif mode == "task_optimization":
        progress["optimization_attempts"] += 1
    after = ex._draft_files(authoring)
    # Frozen inputs and sealed evidence cannot drift during an author call.
    ex._frozen_unchanged({**checkpoint["frozen_hashes"], **checkpoint["artifact_hashes"]})
    call = {"attempt": attempt, "mode": mode, "status": "completed" if exit_code == 0 else "failed",
            "exit_code": exit_code, "seconds": round(time.time() - started, 4), "charge": "after",
            "usage": _usage(config, used)}
    ex._save(attempt_dir / "runner.json", _runner_result(attempt, mode, call, started, _call_usage(call)))
    ex._original(config)
    if ex._text_git(ctx.worktree, "symbolic-ref", "--short", "HEAD") != config["branch"]:
        raise RuntimeError("The runner changed the isolated branch")
    problem, rejection = ex._authoring_repository_problem(authoring), None
    if problem is not None:
        ex._reset_authoring_repository(authoring)
        rejection = ex._repository_rejection(problem)
    elif exit_code != 0 and before is not None and after == before:
        limit = ex._runner_unavailable(config, log_start)
        rejection = ({"reason": "runner_unavailable", "message": "The rewrite runner could not run: " + limit}
                     if limit else {"reason": "runner_failed_without_output",
                                    "message": "The rewrite runner exited with status " + str(exit_code)
                                               + " without changing any generated file."})
    receipt = {"attempt": attempt, "role": role, "mode": mode, "source": "author", "exit_code": exit_code,
               "changes": None, "generated_sha256": _generated(after)}
    limited = uncounted(exit_code, before is None or after != before, rejection is not None)
    refused = rejection is not None and rejection["reason"] == "runner_unavailable"
    if limited or refused:
        # Not counted: stopped at its time limit with drafts (they are saved as the next candidate), or
        # a session the model service refused, which at the last allowed call would end the job for good.
        progress["author_attempts"] -= 1
        progress["repair_attempts"] -= mode in {"behavior_repair", "delivery_repair"}
        progress["optimization_attempts"] -= mode == "task_optimization"
        if mode == SPEEDING:
            progress["performance_repair_attempts"] -= 1
    if refused:
        receipt["unavailable"] = True  # given back: the advice counts no such call (strategies.advice)
    if limited:
        receipt["time_limited"] = True
    if rejection is not None:
        ex._rewind_worktree(config, checkpoint)
        refuse(ctx, checkpoint, progress, attempt, mode, exit_code, rejection,
               restore=drafts_before(job_dir, attempt), seal=False)
        codes = ex._rejection_codes(rejection)
        ctx.save("agent", {**receipt, "status": "rejected", "reason": rejection["reason"], "codes": codes})
        return {"outcome": "rejected", "attempt": attempt, "role": role, "mode": mode, "exit_code": exit_code,
                "reason": rejection["reason"], "codes": codes}
    progress["author_call"] = call
    progress.pop("refused_drafts", None)  # an author ran: what a save refuses next is its output (refuse)
    # What the next save judges against the original, and the rewrite a refused save waited for.
    original_overlap.wrote(config, progress, original_overlap.written(before, after))
    ex._save(job_dir / stages.STATE, progress)  # sealed by the save that takes the drafts
    ctx.save("agent", {**receipt, "status": call["status"]})
    return {"outcome": call["status"], "attempt": attempt, "role": role, "mode": mode, "exit_code": exit_code,
            **({"counted": False} if limited else {})}


def save(ctx, by, reason, progress=None, *, select=None, restore_drafts=False, copied=(), mode=None, **origin):
    """Integrate the drafts as the job's next candidate, commit and archive it and seal the edited
    checkpoint. ``by`` says what made the drafts (an author, a restore, a merge), ``origin`` from
    which candidates, ``mode`` in which mode when the caller knows it (a parallel group's merge is
    of its authors' mode; else it follows from ``by``); ``select`` (a reason) also selects the new
    candidate. Output that
    integration refuses is returned as outcome "rejected", sealed as a used attempt: the
    worktree returns to the candidate it held and the drafts stay, or with ``restore_drafts``
    (the fixed pipeline's way) the drafts from before the job's latest author call come back
    and the refused ones are kept in the attempt's rejected-output. ``copied``: the drafts a
    merge copied from saved candidates (see the original_overlap gate below)."""
    config, job_dir, worktree, checkpoint = ctx.config, ctx.job_dir, ctx.worktree, ctx.checkpoint
    # What integration has to know of the candidate's tree before it removes or writes anything: which
    # Git submodules it holds. Asked here, where a Git that gives no answer is this step's refusal and
    # nothing has changed yet.
    try:
        submodules = submodule_entries(worktree, strict=True)
    except GitUnanswered as unanswered:
        raise Refused("The drafts were not saved as a candidate: " + str(unanswered) + ". Nothing was changed; "
                      "save again once Git answers.") from None
    authoring, frozen_hashes, started = job_dir / "authoring", checkpoint["frozen_hashes"], time.time()
    attempt = number(ctx)
    progress = ex._progress(config) if progress is None else progress
    call = progress.get("author_call") if by == "author" else None  # the author call that left these drafts
    # The drafts from before that call, which it kept under its own attempt: a workspace's candidate saved
    # since takes a number too, so this save's attempt need not be the call's.
    earlier = drafts_before(job_dir, call["attempt"]) if call else None
    if restore_drafts and not (earlier and earlier.is_dir()):
        raise Refused("No author call's earlier drafts to put back: restore_drafts follows run_agent")
    if by == "author":
        seal_frozen(ctx)  # as a restore and a merge do before they replace the drafts
    attempt_dir = job_dir / "attempts" / str(attempt)
    attempt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (attempt_dir / "rejection.json").unlink(missing_ok=True)  # of an interrupted save under this number
    ex._frozen_unchanged({**frozen_hashes, **checkpoint["artifact_hashes"]})
    ex._original(config)
    if ex._text_git(worktree, "symbolic-ref", "--short", "HEAD") != config["branch"]:
        raise RuntimeError("The job's worktree left its isolated branch")
    unchanged_worktree(ctx, checkpoint)  # integration adds the drafts to the candidate, and nothing else
    # A pair's draft was written before this job knew what its freeze cannot verify: the draft's files for what
    # the job kept as the original's or left out since the review are no part of the candidate.
    settled_out = leave_out_settled(job_dir, authoring) if origin.get("draft") else []
    if settled_out:
        ex._event(job_dir, "restoring", "The draft job wrote " + str(len(settled_out)) + (
            " file" if len(settled_out) == 1 else " files") + " for capabilities this job keeps as the original's or "
            "left out of the edition at the end of its freeze: " + ("it is" if len(settled_out) == 1 else "they are")
            + " left out of the import (" + ", ".join(settled_out[:5])
            + (" and " + str(len(settled_out) - 5) + " more" if len(settled_out) > 5 else "") + ").",
            attempt=attempt, event_codes=["draft_files_left_out"])
    # A restore the adopted decision scheduled (the fixed pipeline's) is of the scheduled mode.
    mode = mode or (call["mode"] if call else progress["phase"] if by == "author" or progress["phase"] in RESTORING
                    else by)
    made = {"by": by, "mode": mode, **origin, "reason": reason}
    runner_result = _runner_result(attempt, mode, call, started, _call_usage(call),
                                   **({} if by == "author" or pipeline(config) else {"source": by}))
    ex._save(attempt_dir / "runner.json", runner_result)
    problem, rejection = ex._authoring_repository_problem(authoring), None
    if problem is not None:
        ex._reset_authoring_repository(authoring)
        rejection = ex._repository_rejection(problem)
    elif by == "author":
        # An author's drafts that repeat the original beyond the limits become no candidate: nothing
        # is integrated, the drafts stay and the author is told which functions to write again. Each
        # file is sent back so often and no more (max_rewrites), and only while an author call can
        # still follow; a restore puts back files that were saved before, and a merge's (below).
        drafts = ex._draft_files(authoring) if original_overlap.setting(config) is not None else None
        found = original_overlap.measure(config, authoring, drafts) if drafts else None
        if original_overlap.observe(config, progress, found):
            rejection = original_overlap.gate(config, progress, found, drafts,
                                              possible=_rewrite_possible(config, progress, mode))
    elif by == "merge" and original_overlap.setting(config) is not None:
        # The files a merge copied from saved candidates were judged when they were saved, as a restore
        # or a selection puts a saved candidate back whole. The drafts it leaves in place may be an
        # author's that no save judged: they are judged as a save of the author's drafts judges them,
        # and while a refused save waits for its author call, the refused files, as far as they are
        # still among them as they were, are refused again.
        drafts = {name: digest for name, digest in (ex._draft_files(authoring) or {}).items() if name not in copied}
        found = original_overlap.measure(config, authoring, drafts) if drafts else None
        if original_overlap.observe(config, progress, found):
            # A group's merge is of its authors' mode: the rewrite of a performance repair's drafts is one too.
            rejection = original_overlap.gate(config, progress, found, drafts,
                                              possible=_rewrite_possible(config, progress, mode))
    if problem is None and rejection is None:
        try:
            # The frozen original baseline gives integration the verifiers' own import-shadowing context.
            # And the plan the directories in which its designed tests stand: nothing of an author's lies there.
            from ..leaf_assignment import designed_places
            # Where the job builds a candidate from its source (a compiled leaf's designed files, a command claim
            # with a build), a compiled file among the drafts is a problem of the draft (rewrite.integrate).
            built = built_from_source(config, ctx.read("plan.json"))
            integrated = rewrite.integrate(authoring, worktree, ctx.read("rewrite-state.json")["protected_files"],
                                           baseline=ctx.read("baseline-result.json"),
                                           carried=carried_paths(ctx.read("plan.json")), submodules=submodules,
                                           designed=designed_places(ctx.read("plan.json")), **({"built": True} if built else {}))
            if integrated.get("ignored_tool_files"):
                # The owner reads it where the job's steps are told: nothing was refused, and nothing of it is delivered.
                ex._event(ctx.job_dir, "refactoring", "The drafts held files that other tools run or obey (agent "
                          "instructions or settings, CI workflows, editor tasks, hook configuration): "
                          + ", ".join(integrated["ignored_tool_files"]) + ". They are no part of the candidate.",
                          event_codes=["tool_files_left_out"])
            if integrated.get("unresolved_configuration_references"):
                # Said where the tool files are: the settings are the verifier's, so only a file of the author's resolves one.
                ex._event(ctx.job_dir, "refactoring",
                          rewrite.unresolved_event(integrated["unresolved_configuration_references"]),
                          event_codes=["configuration_references_unresolved"])
            ex._commit(worktree)
        except ValueError as error:
            if isinstance(error, ex.WORKER_STOPS):
                # The words of a refusal are entries of the prompt catalog (rewrite.rejection_words), and a catalog
                # that cannot be used raises a ValueError where one is read: a fault of the installation, never a
                # reason an author's output is refused for. Before, the loader's sentence went back to the author
                # as the reason, the candidate was rewound and the attempt counted among the refused outputs.
                raise
            rejection = ex._rejection(config, error)
    if rejection is not None:
        ex._rewind_worktree(config, checkpoint)
        codes, drafts = ex._rejection_codes(rejection), ex._draft_files(authoring)  # the refused drafts
        if restore_drafts:
            progress.pop("author_call", None)  # the drafts that come back are no author call's to save again
        # Drafts that repeat the original stay where they are: their author writes the listed functions again.
        restore = earlier if restore_drafts and rejection["reason"] != original_overlap.REASON else None
        if restore is not None:
            original_overlap.undone(progress)  # a rewrite that is put back was no rewrite: its files are judged again
        refuse(ctx, checkpoint, progress, attempt, made["mode"], runner_result["exit_code"], rejection,
               restore=restore, seal=(call or {}).get("charge") != "after",
               generated=_generated(drafts) if by == "author" else None)
        ctx.save("agent", {"attempt": attempt, "mode": made["mode"], "source": by, "status": "rejected",
                           "exit_code": runner_result["exit_code"], "changes": None,
                           "generated_sha256": _generated(drafts),
                           "reason": rejection["reason"], "codes": codes})
        return {"outcome": "rejected", "attempt": attempt, "reason": rejection["reason"], "codes": codes,
                # Drafts over the owner's limits: how far, which files and which functions (original_overlap.rejection).
                **({"original_overlap": {key: value for key, value in rejection.items()
                                         if key not in ("reason", "message")}}
                   if rejection["reason"] == original_overlap.REASON else {})}
    progress["consecutive_rejections"] = 0
    progress.pop("refused_drafts", None)
    progress.pop("author_call", None)
    original_overlap.saved(config, progress)
    head = _integrated(ctx, attempt_dir, integrated, runner_result)
    candidate = ledger.archive(job_dir, progress, attempt, made, head)
    if select is not None:
        ledger.set_head(progress, selected={"id": candidate["id"], "reason": select})
    reference = ledger.record(job_dir, ctx.state.history, progress, candidate)
    sealed = ex._checkpoint(config, "edited", frozen_hashes, attempt,
                            [job_dir / "runner-result.json", attempt_dir / "candidate.json",
                             *carried(checkpoint, ledger_of=job_dir)], progress=progress)
    ctx.saved.append(reference)
    absent = missing_imports(ctx)
    # A controller job's save of an author's drafts says whether it saved the code the job held already
    # (the same files as the current candidate, or the original before the first): a round whose only
    # change is such a save moved nothing (strategies.controller._unusable).
    held = (checkpoint.get("candidate_tree") or {}).get("files")
    unchanged = ({"unchanged": held is not None and sealed["candidate_tree"]["files"] == held}
                 if by == "author" and ledger.enabled(config) else {})
    return {"outcome": "done", "candidate_id": candidate["id"], "attempt": attempt, "commit": head[:12], **unchanged,
            # Known without running a check: these obligations import what the candidate does not provide.
            **({"missing_imports": {"modules": len(absent), "obligations": sorted(
                {alias for item in absent for alias in item["obligations"]}, key=lambda value: int(value[6:]))[:50]}}
               if absent else {}),
            # A draft's files for what this job kept or left out since the review: not imported, and named.
            **({"left_out_settled": settled_out} if settled_out else {})}


@tool("save_candidate", "rewrite", "Integrate the current drafts as the job's next candidate (protected files and "
      "import shadowing are checked), commit and archive it. A new candidate needs its own evidence, but in a "
      "controller job what was observed on the same files under the same contract, revisions and check environment "
      "is its evidence too (unless its owner turned evidence_reuse off): a save of unchanged drafts keeps it. Refused "
      "output returns outcome rejected with the reasons: the worktree returns to the candidate it "
      "held and the drafts stay for a repair, or with restore_drafts the drafts from before the latest author call "
      "come back (the refused ones are kept as evidence). In a controller job, unchanged says whether the new "
      "candidate holds exactly the files of the code the job held before.",
      params={"reason": REASON, "restore_drafts": {"type": "boolean", "default": False}}, required=("reason",),
      requires=_sealed, effects="write_state")
def save_candidate(ctx, reason, restore_drafts=False):
    return save(ctx, "author", _reason(reason), restore_drafts=restore_drafts)


def unsaved(state):
    """The job's own author call whose drafts no save took yet (a save, refused or not, takes the
    call's attempt number: its attempt comes after the one the job's checkpoint sealed), with whether
    it has ended: ``(call, ended)``; None without one. The advice saves the drafts of an ended one
    next (strategies.advice._unsaved reads this), and a controller job keeps them (keep_drafts).

    A call that ended without a result (cancelled, stopped, or its worker died) keeps the status
    run_agent sealed before its author started, running. Once no operation runs it, the drafts it
    changed are what it left, as final as a returned call's, and they are saved like those. One that
    changed none, or whose author never started (no copy of the drafts from before it), left
    nothing: the advice decides as after any call that made no candidate."""
    call = state.progress.get("author_call")
    if not call or state.checkpoint is None or call["attempt"] <= state.checkpoint["attempt"]:
        return None
    if call.get("status") != "running":
        return call, True
    if any(op["tool"] == "run_agent" and op["status"] == "running" for op in state.history):
        return call, False
    before = ex._draft_files(drafts_before(state.job_dir, call["attempt"]))
    return (call, True) if before is not None and ex._draft_files(state.job_dir / "authoring") != before else None


def unsaved_call(state):
    """The job's own author call whose drafts wait for a save, or None: one that has ended (unsaved),
    by its result or without one (cancelled, or its worker died) after it changed the drafts."""
    found = unsaved(state)
    return found[0] if found is not None and found[1] else None


def keep_drafts(ctx, discard_drafts):
    """Refuse, before anything changes, a call that replaces the job's drafts while an author call's
    drafts wait for a save (unsaved_call), unless ``discard_drafts``: a restore, a merge or the
    selection of another candidate used to overwrite them without a word. A controller job's rule:
    the fixed pipeline saves its author's drafts before anything else."""
    call = None if discard_drafts or not ledger.enabled(ctx.config) else unsaved_call(ctx.state)
    if call:
        unchanged_worktree(ctx, ctx.checkpoint)  # a worktree that is not the sealed candidate stops the job first
        raise Refused("The drafts of author call " + str(call["attempt"]) + " (" + str(call["mode"]) + ")"
                      + (", which ended without a result," if call.get("status") == "running" else "")
                      + " are not saved, and this call would replace them: save_candidate keeps them as a candidate "
                      "first, or pass discard_drafts=true to replace them")


def restore(ctx, candidate_id, reason, *, select=None, discard_drafts=False):
    """Replace the drafts with a saved candidate's generated files and save them as a new candidate."""
    _drafts(ctx.job_dir / "authoring", "The job's authoring workspace")  # links could not be replaced
    saved(ctx, candidate_id)  # an unknown id is refused before anything changes
    keep_drafts(ctx, discard_drafts)
    seal_frozen(ctx)
    progress = ex._progress(ctx.config)
    ex._event(ctx.job_dir, "restoring", RESTORED.get(progress["phase"], "Restoring a saved candidate's generated code, "
                                                     "without invoking an author."), attempt=number(ctx))
    try:
        ledger.restore(ctx.job_dir, ctx.state.history, progress, candidate_id)
    except KeyError:
        raise Refused("Unknown candidate: " + candidate_id[:60] + " (" + ctx.hint("get_run_state", "the context's "
                      "artifact_index") + " lists the saved candidates)") from None
    progress.pop("author_call", None)  # the drafts are no author call's any more
    return {**save(ctx, "restore", reason, progress, select=select, restored_from=candidate_id),
            "restored_from": candidate_id}


@tool("restore_candidate", "rewrite", "Restore a saved candidate's generated files as the drafts and save them as a "
      "new candidate, without an author call. The new candidate has a new id. In a controller job what was observed on "
      "the same files under the same contract, revisions and check environment is its evidence too (unless its owner "
      "turned evidence_reuse off); anything else is verified again. Blocked while an author call's drafts wait for a "
      "save, unless discard_drafts.",
      params={"candidate_id": CANDIDATE_ID, "reason": REASON, "discard_drafts": DISCARD},
      required=("candidate_id", "reason"), requires=_sealed, effects="write_state")
def restore_candidate(ctx, candidate_id, reason, discard_drafts=False):
    from ..strategies import advice
    reason = _reason(reason)
    result = restore(ctx, candidate_id, reason, discard_drafts=discard_drafts)
    if result["outcome"] == "done":
        advice.announce_stop(ctx.state, reason, result["candidate_id"])  # a stop's reason records the stop
    return result


def changed_since(record, base):
    """The generated files the candidate ``record`` added or changed (their bytes or their mode)
    since the candidate ``base`` (records as ledger.archive makes them; None: since no file at all),
    and those of ``base`` it no longer has: (changed, deleted), each sorted."""
    ours, theirs = record["archive"], base["archive"] if base else {"files": {}, "modes": {}}
    changed = sorted(name for name, digest in ours["files"].items()
                     if theirs["files"].get(name) != digest or theirs["modes"].get(name) != ours["modes"].get(name))
    return changed, sorted(set(theirs["files"]) - set(ours["files"]))


MAPPING_TABLES = ("capabilities", "check_targets")  # the report mapping's tables: names, each with a list of names


def merged_files(names):
    """Of a part's files ``names``, those a merge copies as files: all but the report mapping at the
    top of the drafts (rewrite.REPORT_MAPPING). Every author writes that file for the files it
    wrote, so it is no file one part can lose to another: a merge combines the parts' mappings
    (merge_mappings)."""
    return [name for name in names if name != rewrite.REPORT_MAPPING]


def leave_out_settled(job_dir, authoring):
    """Remove from ``authoring`` (the drafts a pair's main job took from its draft job) the files
    the draft wrote for capabilities the main job has kept as the original's or left out since the
    review (untested.RECORD), and return their names, sorted; [] in a job that settled nothing.

    Which files: one at a path the job keeps (the verifier puts the original there) or at a path
    of a capability that is not in the edition any more; and, where the draft's author declared
    which file implements which capability (the report mapping), a file it lists for such a
    capability and for no capability that stays. Authors merge and move code, so the path alone
    would leave a second, unverified implementation of a kept capability beside the original, and
    one of a dropped capability in an edition that says it has none. A file the author shares
    with a capability that stays is that capability's and stays. The mapping is then rewritten
    without what was removed: a kept capability is mapped to its kept files, a dropped one is no
    entry (the report refuses a mapping that names a file the candidate has not). Nothing here
    refuses a draft."""
    from .. import untested
    settled = untested.read(job_dir)
    if not settled:
        return []
    kept = {entry["capability"]: list(entry["files"]) for entry in settled["carried"]}
    gone = {entry["capability"]: list(entry.get("paths") or ()) for entry in settled["dropped"]}
    mapping = report_mapping(authoring)
    declared = (mapping or {}).get("capabilities") or {}
    stays = {name for identity, names in declared.items() if identity not in kept and identity not in gone for name in names}
    paths = {path for names in (*kept.values(), *gone.values()) for path in names} | {
        name for identity in (*kept, *gone) for name in declared.get(identity, ()) if name not in stays}
    root, removed = Path(authoring).resolve(), []
    for name in sorted(paths):
        target = Path(authoring) / name
        # A name of the author's own writing: only a file inside the drafts, never the mapping itself.
        if (target.parent.resolve().is_relative_to(root) and (target.is_file() or target.is_symlink())
                and name != rewrite.REPORT_MAPPING and ".." not in Path(name).parts):
            target.unlink()
            removed.append(name)
    if mapping is not None and (removed or set(declared) & (set(kept) | set(gone))):
        place = Path(authoring) / rewrite.REPORT_MAPPING
        value = json.loads(place.read_text(encoding="utf-8"))
        value["capabilities"] = {identity: (sorted(kept[identity]) if identity in kept
                                            else [name for name in names if name not in removed])
                                 for identity, names in declared.items() if identity not in gone}
        place.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return removed


def report_mapping(directory):
    """The report mapping in ``directory`` (the drafts, or a candidate's archive) as {table: {name:
    [items]}} for its tables (MAPPING_TABLES; one the file does not hold is empty), or None: no such
    file, or a file that is no mapping (no JSON object of schema_version 1 whose tables are objects
    of lists of text). The report reads the file under stricter rules of its own (report_site); a
    merge only has to tell what it can combine."""
    value = records.read_object(Path(directory) / rewrite.REPORT_MAPPING, {})  # {} has no schema_version: None
    if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        return None
    tables = {table: value.get(table, {}) for table in MAPPING_TABLES}
    for table in tables.values():
        if not isinstance(table, dict) or any(
                not isinstance(items, list) or any(not isinstance(item, str) for item in items) for items in table.values()):
            return None
    return tables


def _draft(authoring, name):
    """Whether ``name`` (as a mapping names a file) is a file of the drafts, named by a path inside them."""
    parts = PurePosixPath(name).parts
    return bool(parts) and not name.startswith("/") and ".." not in parts and (authoring / name).is_file()


def merge_mappings(ctx, authoring, parts, plan):
    """Combine the report mappings of a merge's ``parts`` into the drafts' own, once their files are
    copied (``plan``: parts_plan's; copy_parts). Returns whether the drafts' mapping was written.

    An author writes the mapping for the files it wrote, beside what it found there. Parts that
    wrote different files therefore each hold a mapping with other bytes, and as a file all but the
    first part's would be lost, with the entries of every file the other parts wrote. So the
    mapping is no file of a part (merged_files): the drafts keep theirs, and each part adds, in
    the parts' order, the entries its candidate's mapping holds beyond the one it started from (a
    changed_since part: beyond that candidate's; a part named by paths: its candidate's entries for
    those paths, and its check targets). An entry is added once, and a file only when the merged
    drafts hold it (the report refuses a mapping that names a missing file). As a merge deletes no
    file, it removes no entry: what a part's author dropped stays, as the file does.

    A part whose candidate has no mapping, or one that is none, adds nothing. Nothing is combined
    where a part names the mapping among its paths: it was copied as that candidate holds it, by
    the rules of every other path."""
    if any(rewrite.REPORT_MAPPING in names for _, _, names in plan):
        return False
    held, started, added = report_mapping(authoring), {}, False
    merged = {table: {name: list(items) for name, items in (held or {}).get(table, {}).items()} for table in MAPPING_TABLES}
    for part, (_, archive, _) in zip(parts, plan):
        ours, since = report_mapping(archive), part.get("changed_since")
        if ours is None:
            continue
        if since is not None and since not in started:
            started[since] = report_mapping(saved(ctx, since)[1]) or {}
        theirs, named = started.get(since, {}), None if since is not None else set(part["paths"])
        for table in MAPPING_TABLES:
            for name, items in ours[table].items():
                for item in items:
                    if item in theirs.get(table, {}).get(name, ()) or item in merged[table].get(name, ()):
                        continue
                    if table == "capabilities" and (named is not None and item not in named or not _draft(authoring, item)):
                        continue
                    merged[table].setdefault(name, []).append(item)
                    added = True
    if not added:
        return False
    value = {"schema_version": 1, "capabilities": merged["capabilities"],
             **({"check_targets": merged["check_targets"]} if merged["check_targets"] else {})}
    try:
        (authoring / rewrite.REPORT_MAPPING).unlink(missing_ok=True)  # one its author left read-only is replaced
    except PermissionError:
        pass  # its directory is read-only: the file is written into (copy_parts)
    (authoring / rewrite.REPORT_MAPPING).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return True


def parts_plan(ctx, parts, on_conflict="refuse"):
    """What a merge of ``parts`` (merge_candidate_parts') copies, part by part in their order:
    ``[(candidate record, archive directory, names)]``, the conflicts and the deleted files.

    A part names its files by ``paths`` or by ``changed_since`` (the files its candidate added or
    changed since that candidate, changed_since). Parts that name one path are refused with
    ``on_conflict`` "refuse"; with "first" the earlier part keeps it, and a later part whose file
    there has other bytes or another mode is one that lost it: ``conflicts`` lists each such path
    with the part that kept it and those that lost it (part numbers from 1). ``deleted`` lists each
    file a changed_since part's candidate no longer has, with those parts: a merge copies files and
    deletes none. Refused, before anything changes, for an unknown candidate, a path that is no
    generated file of its candidate and a part that names its files both ways or neither.

    The report mapping is no file of a changed_since part (merged_files): every author writes it,
    so parts that wrote different files would each have changed it and all but the first would
    lose it. The merge combines the parts' mappings instead (merge_mappings)."""
    plan, owner, conflicts, deleted = [], {}, {}, {}
    for number, part in enumerate(parts, 1):
        since = part.get("changed_since")
        if (part.get("paths") is None) == (since is None):
            raise Refused("A part names its files by paths or by changed_since (a saved candidate's id), one of them")
        candidate, archive = saved(ctx, part["candidate_id"])
        if since is not None:
            names, gone = (merged_files(found) for found in changed_since(candidate, saved(ctx, since)[0]))
            for name in gone:
                deleted.setdefault(name, []).append(number)
        else:
            names = sorted(set(part["paths"]))
            missing = [name for name in names if name not in candidate["archive"]["files"]]
            if missing:
                raise Refused("Not a generated file of " + candidate["id"] + ": " + ", ".join(missing[:5]))
        taken = [name for name in names if name in owner]
        if taken and on_conflict == "refuse":
            raise Refused("Parts overlap: " + ", ".join(taken[:5]))
        for name in taken:
            first, kept = owner[name]
            if (kept["archive"]["files"][name], kept["archive"]["modes"].get(name)) != (
                    candidate["archive"]["files"][name], candidate["archive"]["modes"].get(name)):
                conflicts.setdefault(name, {"path": name, "kept": first, "dropped": []})["dropped"].append(number)
        mine = [name for name in names if name not in owner]
        owner.update(dict.fromkeys(mine, (number, candidate)))
        plan.append((candidate, archive, mine))
    return (plan, [conflicts[name] for name in sorted(conflicts)],
            [{"path": name, "parts": deleted[name]} for name in sorted(deleted)])


def clashes(present, claimed):
    """The paths of ``claimed`` (the files a merge copies) at which a file and a directory of the same
    name would meet: among themselves, or with the files the drafts hold. ``present`` is the drafts'
    directory, or the set of their generated files when they are yet to be put there."""
    if isinstance(present, Path):
        return sorted(name for name in claimed if (present / name).is_dir()
                      or any(path.is_file() for path in (present / name).parents)
                      or any(str(parent) in claimed for parent in PurePosixPath(name).parents))
    files = set(present) | set(claimed)
    directories = {str(parent) for name in files for parent in PurePosixPath(name).parents}
    return sorted(name for name in claimed if name in directories
                  or any(str(parent) in files for parent in PurePosixPath(name).parents))


def copy_parts(authoring, plan, replace=False):
    """Copy each part's files of ``plan`` (parts_plan) from its candidate's archive over the drafts.
    ``replace`` (merge_candidate_parts, and a parallel group's split): a draft file at one of those paths
    is removed first, so one its author left read-only is replaced as any other (the archive's mode comes
    with the copy, as a restore puts a candidate's files back). One in a directory its author left
    read-only cannot be removed: it is written into, as every copy was before (the owner's decision 71
    only turns a merge that failed into one that works)."""
    for _, archive, names in plan:
        for name in names:
            (authoring / name).parent.mkdir(parents=True, exist_ok=True)
            if replace:
                try:
                    (authoring / name).unlink(missing_ok=True)
                except PermissionError:
                    pass  # its directory is read-only: the draft, an ordinary file (_drafts), is written into
            shutil.copy2(archive / name, authoring / name, follow_symlinks=False)


def listed(name, items):
    """A result's list ``name`` of ``items``, at most LISTED_FILES of them, with how many there are once
    it holds fewer (``<name>_total``)."""
    return {name: items[:LISTED_FILES], **({name + "_total": len(items)} if len(items) > LISTED_FILES else {})}


@tool("merge_candidate_parts", "rewrite", "Copy chosen generated files of saved candidates over the current drafts "
      "and save the result as a new candidate, which needs its own evidence unless (in a controller job whose owner "
      "left evidence_reuse on) the same files were observed before. Each part names its candidate's files by paths, or "
      "by changed_since a candidate id: every file the part's candidate added or changed since that one. Parts that "
      "name one path are refused, or with on_conflict first the earlier part keeps it (conflicts lists each path a "
      "later part would have copied with other bytes or another mode: path, kept, dropped, by part numbers from 1). "
      "A merge deletes no file: deleted lists the files a changed_since part's candidate no longer has. The parts' "
      "report mappings are combined (each adds its new entries to the drafts'), so a changed_since part never names "
      "that file. Blocked while "
      "an author call's drafts wait for a save, unless discard_drafts.",
      params={"parts": PARTS, "reason": REASON, "discard_drafts": DISCARD, "on_conflict": ON_CONFLICT},
      required=("parts", "reason"), requires=_sealed, effects="write_state")
def merge_candidate_parts(ctx, parts, reason, discard_drafts=False, on_conflict="refuse"):
    reason, authoring = _reason(reason), ctx.job_dir / "authoring"
    _drafts(authoring, "The job's authoring workspace")
    plan, conflicts, deleted = parts_plan(ctx, parts, on_conflict)
    claimed = {name for _, _, names in plan for name in names}
    if not claimed:
        raise Refused("The parts name no file to copy: their candidates changed none since the ones changed_since names")
    blocked = clashes(authoring, claimed)
    if blocked:
        raise Refused("A file and a directory of the same name would meet at: " + ", ".join(blocked[:5]))
    keep_drafts(ctx, discard_drafts)
    seal_frozen(ctx)
    # Removed first, so a draft its author left read-only is replaced; one in a directory its author left read-only
    # is written into instead (copy_parts; decisions 71 and 84).
    copy_parts(authoring, plan, replace=True)
    merge_mappings(ctx, authoring, parts, plan)  # the parts' report mappings, combined: no part's file
    progress = ex._progress(ctx.config)
    progress.pop("author_call", None)  # the drafts are no author call's any more
    merged = [{"candidate_id": part["candidate_id"], "files": len(names),
               **({"changed_since": part["changed_since"]} if part.get("changed_since") is not None else {})}
              for part, (_, _, names) in zip(parts, plan)]
    ex._event(ctx.job_dir, "restoring", "Combining files of saved candidates, without invoking an author.",
              attempt=number(ctx))
    # What only the new ways of naming parts can find: a call that names its parts by paths and refuses
    # overlap returns what it always did.
    found = {**(listed("conflicts", conflicts) if on_conflict == "first" else {}),
             **(listed("deleted", deleted) if any(part.get("changed_since") is not None for part in parts) else {})}
    return {**save(ctx, "merge", reason, progress, copied=claimed, parts=merged), "parts": merged, **found}


@tool("select_candidate", "rewrite", "Select a saved candidate as the one to deliver, with the reason. A candidate "
      "that is not the current one is restored first (as restore_candidate: a new id, which needs its own evidence "
      "unless the same files were observed before and evidence_reuse is on) and the new candidate is the selected "
      "one; that restore is blocked while an author call's drafts wait for a save, unless discard_drafts.",
      params={"candidate_id": CANDIDATE_ID, "reason": REASON, "discard_drafts": DISCARD},
      required=("candidate_id", "reason"), requires=_sealed, effects="write_state")
def select_candidate(ctx, candidate_id, reason, discard_drafts=False):
    reason = _reason(reason)
    if candidate_id != ledger.candidate(ctx.state):
        # Selected in the new candidate's checkpoint.
        result = restore(ctx, candidate_id, reason, select=reason, discard_drafts=discard_drafts)
        return {**result, "selected": result.get("candidate_id")}
    saved(ctx, candidate_id)  # its record and archive are intact
    progress = ex._progress(ctx.config)
    ledger.set_head(progress, selected={"id": candidate_id, "reason": reason})
    reseal(ctx, progress)
    return {"outcome": "selected", "candidate_id": candidate_id, "selected": candidate_id}


def _lines(data):
    """The lines of a generated file's bytes as both candidate queries count them: what each newline ends,
    and what follows the last one when anything does. Only a newline ends a line, whatever else a decoder
    would split at (a form feed, a lone carriage return, a Unicode line separator)."""
    lines = data.split(b"\n")
    return lines[:-1] if lines[-1] == b"" else lines


def _counted(data):
    """The size of one generated file: bytes, and lines (_lines; None for a file that holds a NUL byte)."""
    return {"bytes": len(data), "lines": None if b"\0" in data else len(_lines(data))}


@tool("list_candidate_files", "rewrite", "List a saved candidate's generated files from its archive: each path with "
      "its size in bytes and lines (null for a binary file), at most " + str(LISTED_FILES) + " of them, and the "
      "totals. Never a file's content.",
      params={"candidate_id": CANDIDATE_ID}, required=("candidate_id",), requires=_sealed, effects="read_state",
      neutral=True)
def list_candidate_files(ctx, candidate_id):
    record, archive = saved(ctx, candidate_id)
    rows = [{"path": name, **_counted((archive / name).read_bytes())} for name in sorted(record["archive"]["files"])]
    return {"outcome": "ok", "candidate_id": candidate_id, "files": rows[:LISTED_FILES], "total_files": len(rows),
            "total_bytes": sum(row["bytes"] for row in rows),
            "total_lines": sum(row["lines"] for row in rows if row["lines"] is not None),
            **({"truncated": True} if len(rows) > LISTED_FILES else {})}


def _changed(old, new):
    """How the generated file ``old`` became ``new``: the lines it removed and added (difflib's
    matching of their lines, counted as list_candidate_files counts them: _lines), or ``binary`` for a
    file with a NUL byte. Counts only."""
    before, after = old.read_bytes(), new.read_bytes()
    if b"\0" in before or b"\0" in after:
        return {"binary": True}
    before, after = _lines(before), _lines(after)
    added = removed = 0
    for tag, first, last, start, end in difflib.SequenceMatcher(None, before, after).get_opcodes():
        if tag in ("replace", "delete"):
            removed += last - first
        if tag in ("replace", "insert"):
            added += end - start
    return {"added": added, "removed": removed}


@tool("compare_candidates", "rewrite", "Compare the generated files of two saved candidates, a and b: the paths only "
      "one of them has, the paths both have with other bytes or another mode (each with the lines b adds and removes "
      "against a, or binary), and how many are identical. At most " + str(LISTED_FILES) + " paths of each list. "
      "Never a file's content.",
      params={"a": CANDIDATE_ID, "b": CANDIDATE_ID}, required=("a", "b"), requires=_sealed, effects="read_state",
      neutral=True)
def compare_candidates(ctx, a, b):
    (first, first_dir), (second, second_dir) = saved(ctx, a), saved(ctx, b)
    ours, theirs = first["archive"], second["archive"]
    both = sorted(set(ours["files"]) & set(theirs["files"]))
    changed = [name for name in both if ours["files"][name] != theirs["files"][name]
               or ours["modes"].get(name) != theirs["modes"].get(name)]
    # Every changed file is counted (the totals count them all, as list_candidate_files' do); LISTED_FILES are listed.
    rows = [{"path": name, **({"mode_changed": True} if ours["modes"].get(name) != theirs["modes"].get(name) else {}),
             **(_changed(first_dir / name, second_dir / name) if ours["files"][name] != theirs["files"][name]
                else {"added": 0, "removed": 0})} for name in changed]
    only = {key: sorted(set(one["files"]) - set(other["files"])) for key, one, other in
            (("only_in_a", ours, theirs), ("only_in_b", theirs, ours))}
    return {"outcome": "ok", "a": a, "b": b, **{key: names[:LISTED_FILES] for key, names in only.items()},
            "changed": rows[:LISTED_FILES], "identical": len(both) - len(changed),
            "totals": {"only_in_a": len(only["only_in_a"]), "only_in_b": len(only["only_in_b"]), "changed": len(changed),
                       "added": sum(row.get("added", 0) for row in rows), "removed": sum(row.get("removed", 0) for row in rows)},
            **({"truncated": True} if max(len(changed), *map(len, only.values())) > LISTED_FILES else {})}
