# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advice: plugin's repair policy as a function of the job's ledger.

What follows the newest evidence (repair, optimize, restore a saved candidate, or stop and
deliver) is execution._repair_decision. Its memory (the accepted candidate, the candidate with
the fewest failures, the rounds without improvement, a stop) is never stored for it: ``replay``
rebuilds it by taking every attempt of the job, in order, through the policy's own steps, so
the advice follows what the job did, whoever chose it. A controller may ignore the advice; a
strategy that cannot ask anyone takes ``next`` as its step (``step``). While its owner's parallel
mode is on, a controller job takes some of those steps with several authors at once: a first
implementation of several scopes layer by layer, a repair of failures in several scopes in one
group (``_parallel_step``); a group of authors is one author call of the ledger.

Whether a new author call still has time is not in the ledger: it is the caller's (the clock,
by default) and applies to the newest attempt, while an earlier attempt is decided as if time
remained. A stop binds every later decision, as in plugin (a restored candidate is delivered,
never repaired again). It is kept from the attempt after which the job recorded one, which
is how a stop the policy cannot recompute (no time left, a controller's) is known; without a
recorded decision, from the attempt whose stop was acted on (the next candidate was
restored), so a stop the next step ignored does not bind the advice that follows.

The steps are read from the job's ledger (``recorded``): its candidate records, its refused
author calls and saves and the author calls of its journal; its evidence is what the evidence
tools observed on each candidate; and a stop is recorded by the restore that applies it, whose
reason is the stop (see ``step`` and ``announce_stop``), or by the decision a fixed job adopted
(evaluate_acceptance(adopt=true)), which is plugin's decision on the same steps.

In a job that holds its candidates to the original's performance the performance comparison is one
more kind of evidence a candidate needs (compare_performance, read after the installation),
a performance repair one more mode with a counter of its own, and the
remembered candidate is ranked by its performance before its size; a job without it is advised as
it always was.
"""
from __future__ import annotations

from .. import baseline_guard as guard
from .. import execution as ex
from .. import pair, performance, performance_evidence, records
from .. import rewrite_stages as stages
from .. import scopes
from ..job_tools import (RESTORING, Context, authoring, contract, freeze, layering, layout, ledger, parallel_mode,
                         strategy_of)
from ..repair_policy import (BUDGET_STOPS, DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, STOP_REASONS, behavior_repairs_left,
                             classify_verification_failures, repair_check_names)
from ..rewrite_policy import size_target_allows_delivery
from . import DONE, Step, Stop
from .fixed import CALLER  # who takes the default step: the caller of the controller's fallback

# The controller's tools: the role of the author call each mode asks for (the tool tells a delivery
# repair from a behavior repair by the evidence, as the policy does), and the tool that observes
# each kind of evidence, in the order the policy reads them.
ROLES = {"initial": "implement", "behavior_repair": "repair", "delivery_repair": "repair",
         "performance_repair": "repair", "task_optimization": "optimize"}
OBSERVE = {"checks": "run_checks", "verification": "compare_behavior", "installation": "check_installation",
           "performance": "compare_performance"}
# The tools that observe the candidate, which refuse while its preparation is due (job_tools.verify._unprepared).
OBSERVING = (*OBSERVE.values(), "run_benchmark")
# The steps a preparation that waited is made in front of (ready): those tools, and the delivery, which no
# guard refuses and which runs the original's left-out tests in a copy of the worktree as it stands
# (job_tools.deliver._replayed): without what the recipes build, every such test that needs it reads as regressed.
AWAITED = (*OBSERVING, "deliver")
UNCOUNTED = {"blocked", "invalid", "skipped", "not_triggered"}  # operations that never started: they spent no author call
PAUSE = "consecutive_rejections"  # why the advice pauses a job instead of calling the author again
# The outcomes of each step of the mainline (step) that the mainline goes on from: a controller's
# delegation (strategies.controller._stopped) stops after any other and asks the controller again
# (controller-tools-design 4.5; save_contract, the step under a diagnostic contract, is added, and
# normal also goes on from the repair's screen that cleared, decision 41).
NORMAL = {"create_workspace": ("created",), "prepare_environment": ("passed",),
          "capture_baseline": ("ready",), "design_leaf_tests": ("done",), "seal_contract": ("done",),
          "save_contract": ("saved",), "run_agent": ("completed",),
          "save_candidate": ("done",), "restore_candidate": ("done",), "select_candidate": ("selected", "done"),
          "run_checks": ("passed",), "compare_behavior": ("checks_passed",),
          "check_installation": ("passed", "not_configured"),
          # The performance comparison of a job that judges performance: one that passed, or a contract without
          # a criterion, which leaves nothing to decide. A failed or inconclusive one, and one that measured
          # nothing, ask the controller: the performance repair that may follow is its decision, as any repair.
          # not_declared: the project declares no performance, so there was nothing to measure and nothing to decide.
          "compare_performance": ("passed", "no_criteria", "not_declared"),
          # A split of the parallel mainline (_parallel_step) that made its candidate: done, or partial (a request
          # failed, saved nothing or lost a path): the mainline goes on with the requests to write again or with
          # the comparison. rejected and no_candidate made none (controller._made_none ends a batch there too).
          "run_parallel_agents": ("done", "partial")}
SWITCHED = freeze.SWITCHED  # steps the leaf test policy turns off
# The reasons of a not_run the mainline goes on from (the owner's decision 31): the leaf test policy turns the
# step off (design_off), or there was nothing to do (no_target: every leaf has a valid test). Any
# other (no_knowledge, no_test_template, a test runner that is not installed or has no designed form, no_runner,
# a step that stopped, an unsafe baseline) asks the controller.
NOT_RUN = frozenset({"design_off", "no_target"})
GROUP = 20  # the requests of one run_parallel_agents call at most (the 20 of run_workspace_agents)
# The author calls of a job, and the calls that put other drafts in the place of the job's own (_authored).
AUTHORS = ("run_agent", "run_parallel_agents", "run_workspace_agents")
# The modes of the author calls the owner's limit on behavior repairs counts (the job's repair_attempts).
REPAIRING = ("behavior_repair", "delivery_repair")
REPLACING = ("restore_candidate", "merge_candidate_parts", "select_candidate")
LAYER = "The first implementation by scope, layer {number} of {count}: its scopes written at the same time"
GROUPED = "The first implementation by scope, group {number} of {count}: its scopes written at the same time, whatever they build on"
REPAIRS = "The repair of each scope's failures at the same time"
# Why an optimization call is refused that could only be for size (size_only), and what allows one.
SIZE_ONLY = ("An optimization call in this job could only be for size: the job has made no "
             "performance repair, the size target is advisory, and nothing estimates what the call would gain. One "
             "runs after a performance repair, or when the job's owner names a number "
             "of optimization attempts other than the default of " + str(DEFAULT_MAX_OPTIMIZATION_ATTEMPTS)
             + " (max_optimization_attempts)")


def candidate_id(attempt):
    return "candidate-" + str(attempt)


def size_only(config, progress):
    """Why an author call of role optimize cannot start in a job with ``config`` and ``progress``
    (SIZE_ONLY, as authoring.spend refuses it), or None when one may.

    The policy advises no optimization; a controller's agent asks for one. After a performance
    repair the optimizations the owner allows may follow. In a job that made none, an
    optimization of a candidate that passed is for size alone: the size target is advisory, the
    author's standard texts ask for no smaller code after acceptance, and nothing estimates the
    gain (four such requests took 57 minutes of author time for 3.3 points of size). So such a call
    is refused, unless the owner chose the number of optimization attempts: a number other than the
    default (repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS) says so. The job's configuration keeps
    the number alone, so an owner who names exactly the default is read as one who named none."""
    if (progress or {}).get("performance_repair_attempts", 0) > 0:
        return None
    if config.get("max_optimization_attempts", 0) != DEFAULT_MAX_OPTIMIZATION_ATTEMPTS:
        return None
    return SIZE_ONLY


def recorded(state):
    """The job's attempts in ledger order, from its ledger alone.

    Every step has ``authors``, the mode of each author call it spent (None when unknown); a
    workspace batch is only that. An attempt also has its number, the ``mode`` and ``source``
    (author, restore, workspace) it was made with, ``rejected`` (why its output was refused, else
    None), and for a candidate its id, the ``evidence`` observed on it ({report, passed,
    installation}; None while a kind is ``missing``), ``comparisons`` (how often the job compared
    it; the evidence holds the newest one alone) and ``decided``: the stop the job recorded
    after it ({"stop_reason": ...}), or None when it recorded no decision; a version of a speculate
    group (run_parallel_agents) restored as the job's candidate also has the ``group`` (its
    operation), which makes one repair round of all its versions (see replay).

    An author call is every run_agent operation with a receipt, with the mode the receipt names,
    and every call of a workspace batch that returned, or that stopped its job once its calls had
    ended (its line keeps their results); one that ended without (it raised, stopped, was
    interrupted, or still runs) only when its charge was sealed (see _charged). A parallel group
    (run_parallel_agents) is one author call, however many sessions it ran. A call the job gave
    back to the owner's limits is no author call (see _given_back); its refusal is still an
    attempt. An attempt is a candidate the job integrated (its record:
    ``made.by`` is the source, ``made.mode`` the mode; a restore of a workspace's saved drafts
    counts as that workspace's candidate) or refused output (an ``agent`` receipt with status
    rejected: a refused author call, or a refused save, restore or merge). A workspace's drafts
    saved as a candidate are no attempt until a restore or merge integrates them. A restore whose
    reason is one of STOP_REASONS records that stop after the attempt before it. A candidate no
    journal line names (its worker died between the checkpoint that sealed it and the call's line,
    see ledger.record) is the attempt its number makes it: before the journal's later attempts and
    numbered author calls, which a resumed job made after it, never after them."""
    plan, current = ex._read(state.job_dir / "plan.json"), ledger.candidate(state)
    references = ledger.recorded(state.history, state.progress)
    made = {item["id"]: ledger._content(state.job_dir, item)["made"] for item in references}
    named = {item["id"] for item in ledger.index(state.history) if item["kind"] == "candidate"}
    counted, sealed = _counted_after(state), state.checkpoint["attempt"] if state.checkpoint else 0
    steps, latest, unreceipted = [], None, []
    # Saved and sealed, but no journal line names it (see ledger.record): its worker died between the
    # checkpoint that holds it and the call's line. Each is an attempt where its number puts it, before
    # any later attempt or numbered author call of the journal (a resumed job went on after it, see
    # before); those after every one of them come last.
    unnamed = [item["id"] for item in references if item["id"] not in named]

    def before(number):
        """Integrate the candidates no journal line names whose numbers come before ``number``."""
        while unnamed and int(unnamed[0].rsplit("-", 1)[1]) < number:
            integrated(unnamed.pop(0))

    def attempt(number, mode, source, authors=(), rejected=None, candidate=None):
        nonlocal steps
        step = {"attempt": number, "mode": mode, "source": source, "authors": list(authors), "decided": None,
                "rejected": rejected, "candidate": candidate, "evidence": None, "missing": []}
        if candidate:
            step.update(_observed(state, plan, candidate, candidate == current))
        # An attempt recovery undid (the fixed pipeline's, sealed only with its decision) is run again
        # under its number: only its last run counts.
        steps = [item for item in steps if item.get("attempt", 0) < number] + [step]
        return step

    def integrated(identity):
        """The attempt of the candidate ``identity``; nothing for a workspace's saved drafts."""
        nonlocal latest
        before(int(identity.rsplit("-", 1)[1]))
        how = made[identity]
        source, mode = how["by"], how.get("mode")
        if source == "workspace":
            return  # not the job's candidate until a restore or merge integrates it
        origin = made.get(how.get("restored_from")) or {}
        if source == "restore" and origin.get("by") == "workspace":
            source, mode = "workspace", origin.get("mode")  # adopting a workspace's drafts
        elif source == "restore" and how.get("reason") in STOP_REASONS and latest:
            latest["decided"] = {"stop_reason": how["reason"]}
        latest = attempt(int(identity.rsplit("-", 1)[1]), mode, source, candidate=identity)
        group = (origin.get("group") or {}) if source == "workspace" else {}
        if group.get("kind") == "speculate":  # a version of a speculate group: the group is one repair round (replay)
            latest["group"] = group.get("operation")

    for op in state.history:
        if op["status"] in UNCOUNTED:
            continue
        found = [(item["kind"], ledger._content(state.job_dir, item) if item["kind"] == "agent" else item["id"])
                 for item in op.get("artifacts") or []]
        if op["tool"] == "run_agent":
            receipt = next((value for kind, value in found if kind == "agent"), None)
            mode = receipt["mode"] if receipt else authoring.ROLES[op["params"].get("role", "implement")]
            if receipt:
                before(receipt["attempt"])
            if receipt and receipt["status"] == "rejected":
                if receipt["attempt"] <= sealed:  # else recovery undid it (a fixed job's, sealed with its decision)
                    latest = attempt(receipt["attempt"], mode, "author", [] if _given_back(receipt) else [mode],
                                     rejected=receipt["reason"])
            elif receipt and _given_back(receipt):
                pass  # stopped at its time limit with drafts: not counted (authoring.uncounted)
            elif op["params"].get("charge") != "after" or op["seq"] in counted:
                steps.append({"authors": [mode]})
                if receipt is None:
                    unreceipted.append(steps[-1])
            continue
        if op["tool"] == "evaluate_acceptance" and op["params"].get("adopt") and op["status"] == "ok":
            adopted = (op.get("result") or {}).get("attempt")  # the decision a fixed job adopted, of that attempt
            if type(adopted) is int:
                before(adopted + 1)
            if latest and latest["attempt"] == adopted:
                latest["decided"] = {"stop_reason": op["result"].get("stop_reason")}
                continue
        if op["tool"] == "run_workspace_agents":
            calls = (op.get("result") or {}).get("calls")
            steps.append({"authors": [call["mode"] for call in calls if not _given_back(call)] if calls
                          else [None] * len(op["params"]["requests"])})
            if not calls:
                unreceipted.append(steps[-1])
            continue
        if op["tool"] == "import_draft" and _imported(state, op).get("outcome") in ("imported", "rejected"):
            # A pair's main job takes its draft job's first implementation in place of an author call of its
            # own: the import charges one, of mode initial (job_tools.pair). Its candidate, or the refusal of
            # its files, is the attempt (below). An import that found no draft charged nothing.
            steps.append({"authors": ["initial"]})
        if op["tool"] == "run_parallel_agents":
            # A parallel group is one author call, in its authors' mode (none when the group gave it back);
            # its line keeps that once its sessions have ended. Its split's candidate is an attempt (below).
            group = op.get("result") or {}
            if "requests" not in group:
                steps.append({"authors": [None]})
                unreceipted.append(steps[-1])
            elif group.get("counted") is not False:
                steps.append({"authors": [group.get("mode")]})
        for kind, value in found:
            if kind == "candidate":
                integrated(value)
            elif (kind == "agent" and value["status"] == "rejected" and value["source"] != "workspace_author"
                  and value["attempt"] <= sealed):
                before(value["attempt"])
                latest = attempt(value["attempt"], value["mode"], value["source"], rejected=value["reason"])
    before(float("inf"))  # the newest: saved and sealed after every attempt the journal names
    return _charged(state, steps, unreceipted)


def _imported(state, op):
    """What the import_draft of the journal line ``op`` did: the result it returned, or, for a call
    that did not return (its worker died, or a stop ended it, after its save had sealed the import),
    the record the job sealed (pair.import_state completes it from the job, as _sealed_saves does
    for a save). The sealed record is that call's alone: it names the operation that sealed its
    outcome, and before that the import's own record, which the call's saved line names too. So a
    wait that a hold, a cancel or a dead worker ended before anything was sealed is no import,
    whatever a later call of the job imported; and a call that was killed has no result but the
    placeholder of an operation without a line, which says nothing of what it did. Empty for an
    import that was not made."""
    if op.get("status") in UNCOUNTED:
        return {}
    result = op.get("result") or {}
    if result.get("outcome"):
        return result
    sealed = pair.import_state(state) or {}
    if sealed.get("operation"):
        return sealed if sealed["operation"] == op.get("id") else {}
    named = {item.get("id") for item in op.get("artifacts") or []}
    return sealed if sealed.get("artifact") and sealed["artifact"] in named else {}


def _given_back(call):
    """Whether the job gave an author call (its receipt, or a call of a workspace batch's result) back
    to the owner's limits once it ended: one stopped at its time limit with drafts
    (authoring.uncounted), and one the model service refused (``unavailable``: the runner could not
    run). Their tools refund what spend charged, so the advice counts neither."""
    return bool(call.get("time_limited") or call.get("unavailable"))


def _charged(state, steps, unreceipted):
    """``steps`` without the author calls of ``unreceipted`` (steps of calls that ended without a
    receipt) that were never charged. A controller job's call is charged once spend() is sealed,
    after checks that may raise or stop it (a stray file in the worktree, a stop while its
    feedback is prepared), so its journal line cannot tell; the progress the job sealed counts
    every charged call. The calls it does not count are left out, the newest first: a call still
    running in the background is the newest and may not have been charged yet. (A fixed job's
    calls are counted after they end, see _counted_after.)

    The same progress says how many of the charged calls were performance repairs, in a job that
    judges performance (authoring.spend counts them apart). A call without a receipt does not say
    its mode: a group's line holds none, and a run_agent line names the role, whose repair is a
    behavior repair unless the evidence then made it one for performance. So where the job
    charged more performance repairs than the steps name, that many of the charged calls without
    a receipt whose mode is unknown or a behavior repair's are read as performance repairs, the
    newest first. Else the advice counted one fewer than the job, and advised a performance
    repair that the tool refuses for the owner's limit.

    The progress also says how many were behavior or delivery repairs (repair_attempts, which the
    owner's limit on behavior repairs is held against). Where the job charged more of them than the
    steps name, that many of the charged calls without a receipt whose mode is unknown are read as
    behavior repairs, for the same reason."""
    if not _final(state):
        return steps
    excess, dropped = sum(len(step["authors"]) for step in steps) - state.progress["author_attempts"], []
    for step in reversed(unreceipted):
        if len(step["authors"]) <= excess:  # a workspace batch is charged whole or not at all
            excess -= len(step["authors"])
            dropped.append(step)
    kept = [step for step in steps if not any(step is item for item in dropped)]
    owed = state.progress.get("performance_repair_attempts", 0) - sum(
        mode == authoring.SPEEDING for step in kept for mode in step["authors"])
    for step in reversed(unreceipted):
        for position, mode in enumerate(step["authors"]):
            if owed > 0 and mode in (None, "behavior_repair") and any(step is item for item in kept):
                step["authors"][position] = authoring.SPEEDING
                owed -= 1
    owed = state.progress.get("repair_attempts", 0) - sum(
        mode in REPAIRING for step in kept for mode in step["authors"])
    for step in reversed(unreceipted):
        for position, mode in enumerate(step["authors"]):
            if owed > 0 and mode is None and any(step is item for item in kept):
                step["authors"][position] = "behavior_repair"
                owed -= 1
    return kept


def _counted_after(state):
    """The journal lines (seq) of the author calls counted after they end (the fixed pipeline's, see
    authoring._pipeline_call) that count. Such a call is sealed with what follows it (its drafts
    saved or refused, and a refusal's decision), and recovery undoes one that was not, which then
    runs again under its number: only the last call that returned for an attempt a checkpoint
    sealed counts. (A refusal on record counts the same way, see recorded.)"""
    sealed, last = state.checkpoint["attempt"] if state.checkpoint else 0, {}
    for op in state.history:
        if op["tool"] == "run_agent" and op["params"].get("charge") == "after" and op["status"] == "ok":
            last[(op.get("result") or {}).get("attempt")] = op["seq"]
    return {seq for number, seq in last.items() if number is not None and number <= sealed}


def _observed(state, plan, candidate, current):
    """What was observed on ``candidate``: for the current one the newest artifacts of its code
    (ledger.current, what acceptance reads; for the comparison ledger.compared, which falls back to
    a screen of exactly this candidate while its code has no full comparison), for an earlier one
    what it was judged on while it was current (ledger.of_candidate: the evidence of its code then,
    else the newest of its own), so a round decided on evidence of the same files stays decided.

    A kind is missing while it has nothing: the delivery checks the owner configured (also after
    a run that left one out, whose ``all_passed`` is None), a comparison, the installation checks
    the owner configured, and the performance comparison when the job judges performance. A screen
    (a targeted comparison) that cleared leaves the
    full comparison missing (``screened``), as plugin's comparison follows a clear screen with every
    retained check. The performance comparison is
    folded into the report the policy reads, as a fixed job's records hold it.

    The performance comparison is missing only for a candidate whose other evidence shows behavior
    acceptance: nothing is measured before that, and no decision about a candidate that still fails
    its behavior reads a comparison, so asking for one would cost a call that can only record why
    nothing ran. It is missing also when the only record is such a call's (performance_evidence.waiting).
    It is evidence of the candidate's code like every other kind (ledger.current): the comparison of
    another candidate with the same files, under the same contract, revisions and check environment,
    stands for this one, so a candidate saved again unchanged is not measured a second time.
    One candidate that is not accepted misses it too: in a job whose manifest declares command claims
    (performance_commands), a candidate whose full comparison left gaps alone and that has no record
    yet (performance_evidence.commands_owed); those claims are measured for it, and the record says
    that its behavior was not fully verified.
    It is never missing in the draft job of a pair, which measures nothing (performance.measures),
    nor in a job whose project declares no performance (performance.undeclared):
    nothing can be measured there, so no step asks for it, and the job goes on to its delivery."""
    config = state.config
    found = ({kind: (ledger.compared(state) if kind == "verification" else ledger.current(state, kind))[1]
              for kind in OBSERVE} if current
             else {kind: ledger.of_candidate(state, kind, candidate)[1] for kind in OBSERVE})
    checks, report, measured = found["checks"], found["verification"], found["performance"]
    screened = (report is not None and report.get("verification_scope") == "targeted"
                and not any(classify_verification_failures(plan, report)[key] for key in ("repairable", "unsafe")))
    passed, installed = checks["all_passed"] if checks else True, found["installation"] or {"status": "not_configured"}
    # Under the tool's own condition (job_tools.verify.observe_performance), so that what is asked for
    # is measured. A record that only says the evidence was not there yet is no comparison: a tool
    # call made too early must not stand for the measurement of a candidate that is accepted now.
    unmeasured = (performance.measures(config) and performance_evidence.waiting(measured) and report is not None
                  and not screened and stages.checks_accepted(plan, report, passed, installed)
                  and size_target_allows_delivery(report))
    # One more case, in a job whose manifest declares the project's own benchmark commands: a candidate whose
    # full comparison showed no failure and left gaps is measured on those commands all the same (the tool's
    # condition again), since no repair replaces it and it may be the one delivered.
    unmeasured = unmeasured or (report is not None and not screened and performance_evidence.commands_owed(
        config, measured, plan, report, passed, installed))
    missing = [kind for kind, absent in (
        ("checks", config.get("candidate_checks") and (checks or {}).get("all_passed") is None),
        ("verification", report is None or screened),
        ("installation", config.get("installation_checks") and found["installation"] is None),
        ("performance", unmeasured)) if absent]
    folded = {"performance": measured} if measured is not None else {}
    # How often the candidate was compared, whatever the binding: the report above is the newest
    # comparison alone, and what an earlier one showed is in none of what the policy reads.
    compared = sum(1 for op in state.history if op["status"] == "ok" and op.get("candidate") == candidate
                   and any(item["kind"] == "verification" for item in op.get("artifacts") or []))
    return {"missing": missing, "screened": screened, "comparisons": compared, "evidence": None if missing else {
        "report": {**report, **folded} if folded else report, "passed": passed, "installation": installed}}


def replay(config, plan, steps, time_left=True, tokens_left=True):
    """Take ``steps`` (see recorded) through the policy; returns (progress, decisions).

    ``progress`` holds the fields of the rewrite progress the policy reads, as the job's tools
    leave them before the newest decision is recorded, and what plugin keeps for the author's
    feedback: the optimizations that failed (``failed_optimizations``) and the failures of a
    reverted one (``reverted_failures``). ``decisions`` has the policy's decision at each
    attempt: None for a candidate without evidence, and after rejected output the decision from
    the newest evidence (before any, whether the author is called again).

    A parallel group is one repair round (controller-tools-design 16.4.6; the owner's decision 4),
    for the rounds without improvement too: of the versions of one speculate group that the job
    restored and verified (an attempt's ``group``), each in turn, only the first counts as a round
    that made no progress; a later one may still be the best, never another stalled round.
    """
    progress = {"phase": "initial", "author_attempts": 0, "optimization_attempts": 0, "repair_attempts": 0}
    attempts = [step for step in steps if "attempt" in step]
    decisions, evidence, decide, rounds = [], None, None, set()
    for step in steps:
        for mode in step["authors"]:
            progress["author_attempts"] += 1
            progress["optimization_attempts"] += mode == "task_optimization"
            # What authoring.spend charges to the owner's limit on behavior repairs (a group is one call here).
            progress["repair_attempts"] += mode in REPAIRING
            if mode == "performance_repair":  # counted apart, against the owner's own limit on them
                progress["performance_repair_attempts"] = progress.get("performance_repair_attempts", 0) + 1
        if "attempt" not in step:
            continue
        following = attempts[len(decisions) + 1] if len(decisions) + 1 < len(attempts) else None
        # What the rounds before observed of each check (execution._round_progress) is held against
        # this candidate's screen only where it is certainly about this candidate and all that was
        # seen of it: the one before it was a counted round, this one was repaired from it by an
        # author, and the job compared it once. A restored candidate and a workspace's drafts start
        # from another candidate; what a candidate without a counted round changed is not known;
        # and of a candidate compared more than once (or an unknown number of times) the policy
        # reads the newest comparison alone, so a repair an earlier one showed would be missed.
        # There the record is dropped, and the candidate's round is counted as it was before the
        # record was kept; a full comparison starts the record again. Refused output leaves the
        # line where it was.
        observed = progress.pop("check_failures", None) if step["candidate"] else None
        if step["source"] != "author" or step.get("comparisons") != 1:
            observed = None
        if step["rejected"] and step["mode"] == "task_optimization":
            _failed_optimization(progress, step, "rejected_output", [])
        if not (step["evidence"] or step["rejected"]):
            if (step["decided"] or {}).get("stop_reason"):  # a stop the job recorded binds without evidence too
                progress["stop_reason"] = step["decided"]["stop_reason"]
            decide = None
            decisions.append(None)
            continue
        evidence = step["evidence"] or evidence
        decide = _decider(config, plan, progress, evidence, step["attempt"], time_left or following is not None,
                          tokens_left or following is not None)
        decisions.append(_evaluate(config, plan, progress, evidence, step, decide, observed, rounds)
                         if step["evidence"] else decide())
        recorded = step["decided"]
        stop = (recorded["stop_reason"] if recorded else decisions[-1].get("stop_reason")
                if following and following["source"] == "restore" else None)
        if stop:
            progress["stop_reason"] = stop
            decisions[-1] = decide()  # the same decision, unless the policy did not compute this stop
        if (following and following["source"] == "restore" and decisions[-1]["next_action"] == "restore"
                and progress["phase"] == "task_optimization"):
            # The optimization broke behavior (or, in a job that judges performance, left a benchmark
            # failing that the accepted candidate passed), so its candidate gave way to the accepted one.
            ex._undone_optimization(progress, decisions[-1], step["attempt"])
    if decide and "attempt" not in steps[-1]:  # author calls spent since the newest decision count in it
        decisions[-1] = decide()
    return progress, decisions


def _failed_optimization(progress, step, reason, failed_checks):
    """What execution._schedule_next and a refused optimization keep in plugin's progress."""
    progress.setdefault("failed_optimizations", []).append(
        {"attempt": step["attempt"], "phase": "task_optimization", "reason": reason, "failed_checks": failed_checks})


def _decider(config, plan, progress, evidence, attempt, time_left, tokens_left=True):
    """The policy's decision for ``attempt`` from ``evidence`` and the progress as it then is."""
    def decide():
        if evidence is None:
            # Rejected output before any candidate was verified: only the limits decide.
            limit = config.get("max_attempts", 1)
            reason = ("attempt_limit_reached" if limit is not None and progress["author_attempts"] >= limit
                      else "token_limit_reached" if not tokens_left
                      else "retrying_rejected_output" if time_left else "time_exhausted")
            retry = reason == "retrying_rejected_output"
            return {"retry": retry, "next_action": progress["phase"] if retry else None, "reason": reason}
        return ex._repair_decision(config, plan, evidence["report"], evidence["passed"], evidence["installation"],
                                   attempt, progress=progress, time_left=time_left, tokens_left=tokens_left)
    return decide


def _evaluate(config, plan, progress, evidence, step, decide, observed=None, rounds=None):
    """What acceptance records for a verified candidate (see job_tools.verify.evaluate_acceptance):
    the accepted candidate, the verified attempt and the repair round; returns its decision.
    ``observed`` is what the rounds before it observed of each check where that is about this
    candidate (see replay), for the repair round's stall measure. ``rounds``: the speculate groups a
    version of which made a repair round already (see replay)."""
    report, attempt = evidence["report"], step["attempt"]
    progress["phase"] = step["mode"]
    size, previous = report.get("actual_size", {}), progress.get("accepted")
    ranked = performance_evidence.remembered(config, report)  # None in a job that does not judge performance
    # rewrite_stages.remember without its snapshot: the smallest accepted candidate, or a newer
    # accepted optimization; where the job judges performance, by that before the size.
    if (stages.checks_accepted(plan, report, evidence["passed"], evidence["installation"])
            and size.get("complete") is True and type(size.get("total_tokens")) is int
            and stages.replaces(previous, size, step["mode"], attempt, ranked,
                                bool(performance_evidence.worse(config, report, previous)))):
        progress["accepted"] = {"attempt": attempt, "tokens": size["total_tokens"],
                                **({"comparison_tokens": size["comparison_tokens"]}
                                   if type(size.get("comparison_tokens")) is int else {}),
                                **({"performance": ranked, "slower": performance_evidence.slower_by(report.get("performance"))}
                                   if ranked is not None else {})}
    progress["verified_attempt"] = attempt
    decision = decide()
    # A candidate that still fails once the owner's limit on behavior repairs is reached has no repair
    # as its next action, whatever made it (a request of role implement, a merge): its round is counted
    # all the same, so that one that fails less than the best is the best and is not given up for it.
    capped = decision.get("stop_reason") == "repair_limit_reached" and bool(decision.get("repairable"))
    if progress.get("stop_reason") is None and ("behavior_repair" in {step["mode"], decision["next_action"]} or capped):
        if observed is not None:
            progress["check_failures"] = observed
        group, stalled = step.get("group"), progress.get("stalled_rounds", 0)
        if ex._round_progress(progress, ex._unresolved_failures(plan, report), ex._screened_checks(report)):
            progress["best"] = {"attempt": attempt}
        elif group is not None and group in (rounds or ()) and progress.get("stalled_rounds", 0) > stalled:
            progress["stalled_rounds"] = stalled  # another version of a group whose round is counted: no round of its own
        if group is not None and rounds is not None:
            rounds.add(group)
        decision = decide()
    return decision


def signature(failures):
    """What still fails, as a short digest: equal digests mean the same checks fail the same tests."""
    return records.digest(sorted([failure["check"] or "", sorted(test["id"] for test in failure["tests"])]
                                 for failure in failures))[:12] if failures else None


def _candidates(config, plan, attempts):
    """Every candidate with how it was made and, once observed, what it still fails; in a job that
    judges performance also what its performance comparison established (``performance``: passed,
    failed or not_measured; None until the candidate's evidence is complete). Not in a job whose
    project declares no performance (performance.held): nothing is measured there, and its agent
    reads what the agent of a job without the option reads."""
    rows = []
    for step in attempts:
        if not step["candidate"]:
            continue
        row = {"candidate": step["candidate"], "mode": step["mode"], "source": step["source"],
               "failures": None, "scope": None, "accepted": None, "signature": None,
               **({"performance": None} if performance.measures(config) else {})}
        if step["evidence"]:
            report = step["evidence"]["report"]
            failures = ex._unresolved_failures(plan, report)
            row.update(failures=ex._failure_count(failures), signature=signature(failures),
                       scope=report.get("verification_scope", "full"),
                       accepted=stages.checks_accepted(plan, report, step["evidence"]["passed"],
                                                       step["evidence"]["installation"]))
            if performance.measures(config):
                row["performance"] = performance_evidence.remembered(config, report)
        rows.append(row)
    return rows


def _final(state):
    return strategy_of(state.config) == "controller"




def policy_progress(state):
    """The progress plugin's repair policy keeps, rebuilt from the job's ledger (see replay). In a
    controller job it is what the author's repair strategy and the delivered progress
    say, since that job's own progress keeps no accepted candidate, failed optimization or stop."""
    plan = state.job_dir / "plan.json"
    if state.checkpoint is None or not plan.is_file():
        return replay(state.config, None, [])[0]
    return replay(state.config, ex._read(plan), recorded(state), ex._author_time_left(state.config),
                  ex._tokens_left(state.config))[0]


def advise(state, *, time_left=None):
    """The policy's advice for the job's newest evidence.

    ``next`` is the suggested step: its ``action``, the ``reason``, the ``stop_reason`` when repair
    stopped and the ``candidate`` it is about. The action is the author mode to call (initial,
    behavior_repair, delivery_repair, and performance_repair in a job that judges
    performance); restore or restore_best, with the
    candidate to ``restore``; deliver; fail, when no author call is left and nothing can be
    delivered (in a controller job, a current candidate without evidence is verified and a
    candidate a workspace saved is restored first); or verify, when the current candidate's
    evidence is incomplete, with the kinds still ``missing`` and, after a behavior repair, the
    checks to ``screen`` first (the contract's check-N ids). In a controller job it is pause (reason
    consecutive_rejections) instead of an author call when output was just refused for the
    MAX_CONSECUTIVE_REJECTIONS-th time in a row and no attempt limit applies, where the fixed pipeline
    pauses a job; there fail and pause also name the newest refusal (``rejected``).

    ``candidates`` lists every candidate with its failing items; ``best`` (the fewest failures
    among the repair rounds) and ``accepted`` (passed behavior acceptance) are the candidates a
    stop restores; ``stalled_rounds`` counts the repair rounds since the best; ``alternating``
    says the last three authored, fully compared candidates failed the sets A, B, A.
    ``time_left`` (default: the clock) is whether a new author call still has time.
    """
    config, final = state.config, _final(state)
    initial = {"next": {"action": "initial", "reason": "no_candidate", "stop_reason": None, "candidate": None},
               "candidates": [], "best": None, "accepted": None, "stalled_rounds": 0, "alternating": False}
    steps = recorded(state)
    attempts = [step for step in steps if "attempt" in step]
    if not attempts and not (final and state.checkpoint is not None):
        return initial
    plan = ex._read(state.job_dir / "plan.json")
    time_left = ex._author_time_left(config) if time_left is None else time_left
    tokens_left = ex._tokens_left(config)
    progress, decisions = replay(config, plan, steps, time_left, tokens_left)
    saved = {key: progress.get(key) and candidate_id(progress[key]["attempt"]) for key in ("best", "accepted")}
    verified = [step["candidate"] for step in attempts if step["evidence"]]
    if attempts:
        decision = decisions[-1]
    else:
        # The controller's author calls refuse to start without an attempt or time left, and a call
        # can be spent before the first attempt (one that stopped): the limits decide.
        decision = _decider(config, plan, progress, None, 0, time_left, tokens_left)()
        if decision["retry"]:
            return initial
    if decision is None:
        step = _verify(plan, attempts[-1], decisions)
    else:
        # "wait": out of time or tokens with nothing accepted (the decision's wait_for_budget).
        action = ("wait" if decision.get("wait_for_budget") else decision["next_action"] if decision["retry"]
                  else "deliver" if verified else "fail")
        step = {"action": action, "reason": decision["reason"], "stop_reason": decision.get("stop_reason"),
                "candidate": verified[-1] if verified else None,
                "behavior_accepted": decision.get("behavior_accepted"),
                "restore": saved.get({"restore": "accepted", "restore_best": "best"}.get(action))}
        if final and action == "fail":
            step = _deliverable(state, plan, attempts, decisions, step)
        if final and step["action"] in ROLES and _paused(state):
            step.update(action="pause", reason=PAUSE)
        if final and step["action"] in {"fail", "pause"}:
            step["rejected"] = attempts[-1]["rejected"] if attempts else None
    candidates = _candidates(config, plan, attempts)
    # Restored candidates repeat an earlier one's failures; only authored ones show a trade.
    sets = [row["signature"] for row in candidates if row["source"] != "restore" and row["scope"] == "full"]
    return {"next": step, "candidates": candidates, **saved, "stalled_rounds": progress.get("stalled_rounds", 0),
            "alternating": len(sets) >= 3 and sets[-1] == sets[-3] != sets[-2] and None not in sets[-2:]}


def _verify(plan, attempt, decisions):
    """Verify ``attempt``'s candidate: the kinds of evidence it still misses and, after a behavior
    repair, the screen plugin schedules with it (what the repaired candidate failed, by check-N id),
    from ``decisions``, the policy's decisions up to that attempt."""
    names = (repair_check_names(plan, next((item for item in reversed(decisions) if item), {}))
             if attempt["mode"] == "behavior_repair" and not attempt.get("screened") else None)
    return {"action": "verify", "reason": "evidence_missing", "stop_reason": None,
            "candidate": attempt["candidate"], "missing": attempt["missing"],
            "screen": names and ["check-" + str(index + 1) for index, check
                                 in enumerate(plan["manifest"]["checks"]) if check["name"] in names]}


def _deliverable(state, plan, attempts, decisions, failing):
    """What a controller job does before the advice ``failing`` (no author call left, nothing
    verified) fails it while it may still deliver: verify its current candidate, which no evidence
    verified yet (a refused author call spent the last attempt after it), else restore the newest
    candidate a workspace saved (neither calls an author)."""
    current = ledger.candidate(state)
    made = next((item for item in reversed(attempts) if current and item["candidate"] == current), None)
    if made is not None:
        return _verify(plan, made, decisions[:attempts.index(made)])
    drafts = [record["id"] for record in ledger.candidates(state) if record["made"]["by"] == "workspace"]
    return {**failing, "action": "restore", "restore": drafts[-1]} if drafts else failing


def _paused(state):
    """Whether the output this session just refused is the MAX_CONSECUTIVE_REJECTIONS-th in a row of a
    job without an attempt limit: the fixed pipeline pauses such a job (the owner fixes the runner, then
    resumes it) rather than call the author again, and a resumed job calls it once more. A runner
    that cannot run at all stops the job in run_agent itself."""
    last = state.last()
    return (state.config.get("max_attempts", 1) is None and last is not None and last.get("outcome") == "rejected"
            and state.progress.get("consecutive_rejections", 0) >= ex.MAX_CONSECUTIVE_REJECTIONS)


def normal(state, op):
    """Whether the mainline goes on from its step ``op`` (a journal line that ran): its outcome is one
    of NORMAL's for its tool. Not a seal that reports problems of the baseline; and the test design
    not_run only when its reason (the result's) is one of NOT_RUN: the job's leaf
    test policy turns the step off, or there was nothing to do, such as no leaf left to design for
    (the owner's decision 31). A not_run for any other reason asks the controller. A line written
    before not_run carried a reason counts as the policy says: not_run only while it turns the step
    off. A controller job's mainline takes neither step while its policy turns it off (freeze.order):
    only a call of the controller's own ends so.

    A comparison that is a screen which cleared (its result's cleared, verify._cleared of its report:
    targeted, nothing to repair and nothing unsafe) ends unverified, and the mainline goes on from it
    to the full comparison, as the fixed pipeline does (the owner's decision 41). A screen that found
    something, or that something else left unverified, asks the controller. A delegation's steps are
    this session's lines, which name cleared (decision 40)."""
    outcome, result = op.get("outcome"), op.get("result") or {}
    if op["tool"] in SWITCHED and outcome == "not_run":
        reason = result.get("reason")
        return reason in NOT_RUN if reason is not None else freeze.switched_off(state.config, op["tool"])
    if op["tool"] == "seal_contract" and result.get("problems"):
        return False
    if op["tool"] == "compare_behavior" and outcome == "unverified":
        return result.get("cleared") is True
    return outcome in NORMAL.get(op["tool"], ())


def step(state):
    """The next tool call of a controller job when nobody chooses: what the
    fixed pipeline would do now, in the controller's tools; a Stop where the policy ends the job without
    a delivery, as the fixed pipeline does; DONE once the job is delivered. Every Step's caller is
    CALLER.

    The freeze runs in order (see _freeze). Drafts an author call left are saved (save_candidate), also those of a call that
    ended without a result (see _unsaved). A candidate whose save took out what the owner's preparation
    recipes had left beside its source is prepared again (prepare_environment, see _prepares). Under a new contract
    its re-freeze comes next (contract.pending: the original baseline of the new requirements). Otherwise the advice decides: an author mode is run_agent with its role;
    verify is the tool of the first kind of evidence missing (the owner's delivery checks by
    their candidate-check ids, the comparison with the repair's screen, installation, the
    performance comparison); restore and restore_best are restore_candidate with the advice's reason, which
    records a stop; deliver is select_candidate unless the candidate is selected, then deliver,
    on a full comparison (a candidate decided on a screen is compared in full first). A
    comparison that saw frozen inputs change is no evidence to deliver on and plugin fails such
    a job: a Stop too. So is an original baseline that is no usable oracle (see unusable: the one
    the job would compare with now, the sealed one until a capture replaces it): plugin's seal
    refuses it. A controller's agent may override both (it may still deliver with
    gaps, or repair), and the stop of a fail while the job holds a candidate, drafts no save took or
    a workspace (see _holds): each applies only when the agent does not answer, and the first two
    then pause the job where a resume asks the agent again (controller._unanswered).

    Under a diagnostic contract (a selection of the requirements' checks) nothing is acceptance
    and delivery is blocked: the complete contract is saved first (save_contract without
    check_names), and its re-freeze follows.

    A controller job's mainline writes a first implementation of several scopes layer by layer
    (job_tools.layering: without the owner's parallel mode no controller round comes before the
    first full comparison, so nobody else would cut the selection into scopes; with it the agent is
    asked before each of those author calls, and the layers write what it leaves: planned), and
    while the owner's parallel mode is on (strategy.parallel) it also repairs failures of several
    scopes in one group of authors (see _parallel_step); every other step is the one above. A
    pair's draft job takes its own steps where it is the advice's turn (_draft).

    A preparation that waited for the candidate to be observed (_at_once) comes before the step
    that observes it (ready). A preparation that failed for good on build files whose scope the
    job can name is followed by one author call for that scope (_build_call)."""
    return ready(state, mainline(state)[0])


def mainline(state):
    """step(state) before a preparation that waited is put in front of it (ready: a controller takes
    that for whichever step runs next, its batch's or this one), and the action of the advice it
    follows (advise(state)["next"]["action"]); None
    for a step that comes before the advice is read (the freeze, the stop on an unusable baseline,
    the save of an author call's drafts, the candidate's preparation a save left owed, the author
    call for a preparation that failed, the complete contract and the
    re-freeze) and for a delivered job. A controller's delegation stops at the advice's decisions
    (strategies.controller._stopped; the job's first behavior repair it takes when its answer chose
    so), never at a step that comes before them. The parallel
    mainline's steps (_parallel_step) come with the advice's action too (initial or verify while
    it writes scopes, the repair's for a repair split), but for the call that writes a repair or an
    optimization request of a split again: that is the decision its role names (behavior_repair,
    task_optimization), so a delegation stops before it as before any repair."""
    first = _preliminary(state)
    if first is not None:
        return first, None
    advised = advise(state)
    if pair.role(state.config) == "draft":
        return _draft(state, advised), advised["next"]["action"]
    parallel = _parallel_step(state, advised) if layering(state.config) is not None else None
    if parallel is not None:
        return parallel
    return _advised(state, advised), advised["next"]["action"]


def _preliminary(state):
    """The step of the mainline that comes before the advice is read (see mainline), or None."""
    if state.checkpoint is None:
        return _freeze(state)
    progress = state.progress
    head = ledger.head(progress)
    if head["delivered"] or pair.draft_ready(state):
        return DONE
    problems = unusable(state)
    if problems and compared(state) and pair.role(state.config) != "draft":
        # Before the first full comparison nobody could override the stop (no controller round is held
        # for a stop before it, strategies.controller.admission), and a baseline that is no usable oracle is an
        # observation in a controller job: the seal kept it as a gap. So the job goes on to write and
        # compare, and the stop waits for the first point where its agent can decide. A draft job never
        # stops for it: what it compares is no evidence, and the main job seals its own baseline.
        if _prepares(state):
            # The stop is this job's step from its first comparison on, whatever its agent goes on to do: the
            # preparation a save left owed comes before it too, or the comparison of the agent's next batch
            # would be refused for it (job_tools.verify._workspace) after every save.
            return Step("prepare_environment", {"target": "candidate"}, caller=CALLER)
        return Stop(ex.BaselineUnusable(problems[0]), overridable=True)
    if _importing(state):
        return Step("import_draft", caller=CALLER)
    unsaved = _unsaved(state)
    # An author call's drafts wait to become a candidate until a save takes the call's attempt number
    # (a refused save seals that number too and leaves the drafts for a repair call); also the drafts
    # of a call that ended without a result.
    if unsaved and unsaved[1]:
        return Step("save_candidate", {"reason": "The drafts of the " + unsaved[0]["mode"] + " author call"},
                    caller=CALLER)
    if _prepares(state) and _at_once(state):
        # A save put a candidate into the worktree and took out what the owner's recipes had left beside the
        # source: every check of the new candidate would fail for the missing file. Nothing is to be decided
        # (owed), so the recipes run again before anything else observes the candidate. Where the recipes
        # declare what they build from and this save gave them nothing new to build, the preparation waits
        # for the step that observes the candidate (ready).
        return Step("prepare_environment", {"target": "candidate"}, caller=CALLER)
    built = _build_call(state)
    if built is not None:
        # The candidate's preparation failed twice on build files the job can name the scope of: one author
        # call for that scope, which is given the recipes' output, before anything is written on top of it.
        return built
    joined = _joins_call(state)
    if joined is not None:
        # A file the job keeps as the original's imports a name that the candidate's rewritten code does not
        # provide: one author call for the scope that owns the rewritten file, before anything observes it.
        return joined
    if head["contract"] != contract.INITIAL and not contract.whole(ledger.get(state.job_dir, state.history,
                                                                           head["contract"])):
        return Step("save_contract", {"reason": "Evidence and delivery need every requirement's checks"},
                    caller=CALLER)
    refreeze = contract.pending(state)  # a new contract's baseline comes before any evidence of it
    if refreeze:
        return Step(refreeze[0]["step"], caller=CALLER)
    return None


def compared(state):
    """Whether a full comparison of a candidate with the original has returned its result (passed or
    not): from then on a controller job's agent is asked (strategies.controller.admission). Until
    then every step is the mainline's, so no choice of an agent can shape the tests, and none has
    anything to decide: the freeze runs in order, the first implementation is written by scope, and
    no save is refused for repeating the original. One exception, after the seal: while the owner's
    parallel mode is on, the agent is asked before each author call of the first implementation
    (planned)."""
    return any(op.get("tool") == "compare_behavior" and op.get("status") == "ok"
               and (op.get("result") or {}).get("scope") == "full" for op in state.history)


def planned(state):
    """Whether the job's controller decides how its first implementation is written, and what a
    draft job does once it is: a controller job whose owner switched the parallel mode on, from the
    seal of its contract on. Its agent is then asked before every author call of the first
    implementation (strategies.controller.admission): which scopes are written at once and which
    wait, in how many calls. The mainline's layers (_layer) are what happens when it does not
    answer, and they write whatever its calls left unwritten. Nothing of this comes before the
    seal, so no choice of an agent can shape the tests."""
    return _parallel(state) and state.checkpoint is not None


def forced(state, step):
    """Whether ``step`` of the mainline is taken whatever a controller chose: the end of a draft job
    (finish_draft). The main job's seal, a first implementation that passes the draft job's own
    comparison, or a stop of the advice (attempts, behavior repairs, time or tokens) ends a draft
    job, and a batch its agent chose before that does not run on (strategies.controller._open). The
    save of drafts an author call left is no such step and comes first (_preliminary): a batch
    still makes it.

    So is the restore the advice decides before that end (restore_candidate, _waiting_draft), once
    the main job has sealed: the main job then only waits for its import, and a round before the
    restore could choose nothing that is still wanted. At the limit on behavior repairs, where the
    restore of the candidate that failed least is the usual advice, an agent that answered with one
    more repair was refused and asked again, round after round. While the main job has not sealed
    the restore is a step the agent is asked before, as in any job."""
    if not isinstance(step, Step) or pair.role(state.config) != "draft":
        return False
    return step.tool == "finish_draft" or step.tool == "restore_candidate" and pair.main_sealed(state.config)


def _prepares(state):
    """Whether the job owes the candidate's preparation and makes it by itself
    (freeze.preparation_due: the candidate no longer holds what the owner's recipes had put beside
    its source and no preparation was made for it yet, or the one that was made failed and is made
    once more). Made at once (_at_once) it comes before every other step but the save of the drafts
    an author call left (that save makes the next candidate, which would lose them again), and
    before the stop on an unusable baseline, which an agent may override; otherwise it comes before
    the next step that observes the candidate (ready).

    Not in a draft job that only writes (a pair's draft job without the owner's parallel mode:
    _draft): it compares nothing, so nothing there would ever read what the recipes leave, and its
    main job prepares the candidate it imports in its own worktree. Its preparation stays owed: a
    tool that observes the candidate, called there by hand, is refused until one is made
    (job_tools.verify._workspace)."""
    if freeze.preparation_due(state) is None:
        return False
    return pair.role(state.config) != "draft" or planned(state)


def _at_once(state):
    """Whether the preparation the job owes (_prepares) is made now, before the mainline's next
    step, or waits for the next step that observes the candidate (ready).

    At once, as every owed preparation was, unless every recipe declares the paths it builds from
    (freeze.declared_inputs: the owner's ``inputs`` of each recipe). A recipe is a command, and the
    job cannot read from it which files a build depends on. Where a first implementation is
    written in layers, each save was followed by the recipes while nothing looked at the candidate
    in between: on one reported run twelve preparations, seven of them so; on a recorded one ten
    that failed, four of them on a candidate that did not hold the build's entry yet.

    With the declaration, at once only where the save gave the recipes something new to build and
    everything to build it from: what the candidate holds of the declared paths is not what the
    newest preparation of its worktree ran on, it holds every one of them (freeze.build_inputs),
    and every scope that owns original files among them is written (unwritten: a declared
    directory that two layers write holds something after the first of them, and the build then
    ran at once, failed twice for the other layer's files, and an author was called for it).
    A build error then still shows right after the save of the scope that wrote the build's files,
    which is the only feedback on them a job has before its first comparison. Every other save
    (pure Python beside an extension, a layer written before the build's entry) leaves the
    preparation to the step that needs it.

    A preparation that failed is made once more at once, and so is one that did not end with
    every recipe (freeze.preparation_due's ``failed`` and ``unfinished``): whichever way the first
    one came about, the second belongs to it."""
    due = freeze.preparation_due(state)
    if due is None or due["failed"] or due.get("unfinished"):
        return True
    inputs = freeze.build_inputs(state)
    if inputs is None:
        return True
    if not inputs["changed"] or inputs["absent"]:
        return False
    owners = freeze.input_owners(state, freeze.declared_inputs(state.config))
    return not unwritten(state, [name for _, name in owners])


def unwritten(state, owners):
    """Of the scopes ``owners``, those the job has not written yet while it still writes its first
    implementation scope by scope (_authored: ``layered``, and the scopes a saved implement call
    wrote). None of them once that is over (a call for the whole selection, an imported draft, a
    controller's own calls, an author that failed): what the candidate then lacks is not a layer
    that is still to come."""
    if not owners:
        return []
    walked = _authored(state)
    return [name for name in owners if name not in walked["written"]] if walked["layered"] else []


def waits(state):
    """Whether the job owes the candidate's preparation and has left it for the step that observes
    the candidate or delivers it (ready): rounds of a controller are held in that state, which
    they never were while every owed preparation was made right after its save."""
    return state.checkpoint is not None and _prepares(state) and not _at_once(state)


def ready(state, step):
    """``step`` as a job takes it, whoever chose it (the mainline, a controller's batch or its
    delegation): the candidate's preparation instead, where ``step`` observes the candidate
    (OBSERVING: run_checks, compare_behavior, check_installation, compare_performance,
    run_benchmark) or delivers it (AWAITED) while the job owes the preparation (_prepares) and it
    waited (_at_once). The step is then chosen again after it: the preparation has no place in a
    batch or a delegation and ends neither (owed). Without it an observing tool would refuse
    (job_tools.verify._unprepared), which stays the guard for a call that comes by another way
    (one by hand).

    The delivery is among them since a restore or a selection is a save too. A candidate whose
    build files are those of the one prepared last waits (_at_once), the evidence of the same code
    is current, so nothing observes it again, and the job went from the restore to the delivery
    with nothing built: the delivery's replay of the original's tests then ran on a worktree
    without the extension. The preparation in front of it puts back what was there and keeps the
    revision (freeze.prepare_target: revision_kept), so no comparison is made again for it."""
    if isinstance(step, Step) and step.tool in AWAITED and state.checkpoint is not None and _prepares(state):
        return Step("prepare_environment", {"target": "candidate"}, caller=CALLER)
    return step


def _build_call(state):
    """The mainline's author call for a candidate whose preparation failed for good, or None: one
    implement call for the scope that owns the files the recipes read (freeze.build_failure, which
    says when a failure can be attributed at all: the recipes declare their inputs, the candidate
    holds them all and the recipes passed on the original). run_agent gives the call the end of
    the recipes' output (authoring.request_feedback), so the step itself carries none of it: a
    controller reads the step and never the output.

    An implement call for the scope, not a repair: while a first implementation is written scope
    by scope, any other author call ends its layers (_authored: layered), and the scopes not
    written yet would never be. It is the call that wrote the scope, made again on what it wrote.

    One call for a failure. None where an author call for the scope was told a failure of this
    build and no preparation has passed since (freeze.build_told: the mainline's own call, or a
    controller's): told of this very candidate, a second call would be told what the first was;
    told of an earlier one, the recipes failed again after the call, which is where the job
    makes no further call for the build alone and says what to keep next time (the stop rule:
    job_tools.suggest.build_stopped; it made up to three such calls before, each on another
    candidate, and delivered with the gap all the same). What follows is the comparison's: a
    candidate that was not built has regressed (freeze.not_built), and the repairs of that
    comparison, which the owner's limits bound, are told where the build failed. A call that was told nothing of the
    build is no such call (the scope's first writing, a call made while the failure had no
    author), and a build that passed after its call and fails later is told anew. None too while
    requests of a split wait to be written again (_authored: another author call would drop
    them), where no author call can start, and where the owner's attempt limit leaves no more
    calls than the layers still to be written take. Not in a pair's draft job (freeze.build_owner)."""
    if state.checkpoint is None or not state.config.get("prepare_checks") or pair.role(state.config) == "draft":
        return None
    failure = freeze.build_failure(state)
    if failure is None:
        return None
    if freeze.build_told(state, failure["scope"]) is not None:
        return None
    walked = _authored(state)
    if walked["reruns"] or walked["retry"] or not _callable(state, "implement"):
        return None
    allowed = authoring.left(state.config, state.progress)
    if allowed is not None and walked["layered"]:
        layers = _waves(state, _partition(state))
        if allowed <= sum(len(_groups([name for name in layer if name not in walked["written"]])) for layer in layers):
            return None
    return Step("run_agent", {"role": "implement", "scope": failure["scope"]}, caller=CALLER)


def _joins_call(state):
    """The mainline's author call for a candidate that lacks a name which a file the job keeps as the
    original's imports from rewritten code (job_tools.joins.standing: read from the candidate's
    source, nothing runs), or None: one implement call for the scope that owns the rewritten
    file, which is told the names (authoring.request_feedback: feedback.carried_joins). A kept
    file is never edited, and where its capability has no valid test no check would ever show
    the miss: before, it was found by a probe at the delivery, if the kept module could be
    imported on this machine at all, and repaired by nobody.

    An implement call for the scope, as for a failed build (_build_call), and under the same
    conditions. One call for the same missing names of a scope, and JOIN_CALLS for a scope at
    most (joins.called): what is still missing then is a gap of the delivery (joins.gap). Not
    while the scope is still to be written (joins.written), and not in a pair's draft job, whose
    main job takes its files over and reads the joins of its own candidate."""
    from ..job_tools import joins
    if state.checkpoint is None or pair.role(state.config) == "draft":
        return None
    for scope, digest in joins.standing(state).items():
        given = joins.called(state, scope)
        if digest in given or len(given) >= joins.JOIN_CALLS:
            continue
        walked = _authored(state)
        if walked["reruns"] or walked["retry"] or not _callable(state, "implement"):
            return None
        allowed = authoring.left(state.config, state.progress)
        if allowed is not None and walked["layered"]:
            layers = _waves(state, _partition(state))
            if allowed <= sum(len(_groups([name for name in layer if name not in walked["written"]])) for layer in layers):
                return None
        return Step("run_agent", {"role": "implement", "scope": scope}, caller=CALLER)
    return None


def owed(state, step):
    """Whether ``step`` of the mainline is the candidate's preparation that a save left owed
    (_prepares), made at once (_at_once). It is the program's own step and nobody's choice: no agent is asked before it,
    and it is taken before the next call of a batch or of a delegation, which then go on as they
    were chosen (strategies.controller._next). An agent that had to find this out saw every check
    of a new candidate fail for one missing file, prepared, and compared again: on the recorded
    detectron2 run three of six rounds and three comparisons went to it."""
    return (isinstance(step, Step) and step.tool == "prepare_environment" and state.checkpoint is not None
            and step.params == {"target": "candidate"} and _prepares(state))


def _importing(state):
    """Whether the step of a pair's main job is the import of its draft job's first implementation
    (job_tools.pair.import_draft): the contract is sealed (the caller
    comes after it), no import is on record (also one that found no draft: that is final), and the
    job has made no author call and holds no candidate or drafts of its own."""
    if pair.role(state.config) != "main" or pair.import_state(state) is not None:
        return False
    return not state.progress.get("author_attempts") and not _holds(state)


def _draft(state, advised):
    """A draft job's step where it is the advice's turn (see mainline), without the owner's
    parallel mode (with it the step is _waiting_draft's: planned): the layers of the first
    implementation as any controller job's mainline writes them (_layer, with the requests of a
    split that are written again, _rerun), the advice's own implement call for a selection of one
    scope or after refused output, and, once a saved candidate holds every scope, finish_draft,
    which seals what the main job imports (pair.draft_ready then ends the mainline). Such a job
    compares nothing, repairs nothing and never delivers: where the scopes were walked and one has
    no saved files (an author failed), or the advice would do anything else, the job ends failed
    (pair.DraftIncomplete), and its main job writes the first implementation itself. So does a
    draft job one of whose author calls failed after it wrote files (its session ended with an
    error and left drafts: run_agent's outcome failed), in whichever layer and also where the
    selection is one scope: a single job compares such drafts as they are, a main job must not be
    handed them as a first implementation. A call whose session failed and wrote nothing is
    refused output, as in any job (rejected, runner_failed_without_output): it is made again, and
    the drafts of the call that then ends well are complete."""
    if planned(state):
        return _waiting_draft(state, advised)
    failed = next((op for op in state.history if op.get("tool") == "run_agent" and op.get("status") == "ok"
                   and (op.get("result") or {}).get("outcome") == "failed"), None)
    if failed is not None:
        return Stop(pair.DraftIncomplete("The first implementation is incomplete: the author call of "
                                         + ((failed.get("params") or {}).get("scope") or "the selection") + " failed"))
    action = advised["next"]["action"]
    walked = _authored(state)
    if action in ("initial", "verify") or walked["retry"]:
        found = _rerun(state, walked["reruns"]) if walked["reruns"] else _layer(state, walked)
        if found is not None:
            return found
    if action == "verify":
        found = _partition(state)
        names = [name for layer in scopes.layers(found) for name in layer] if len(found) > 1 else []
        missing = [name for name in names if name not in walked["written"]]
        # A call for the whole selection that ended well wrote every scope (the mainline makes that call for a
        # selection of several scopes where the owner's attempt limit is below the layers' calls, and after a
        # layer whose group saved nothing): its saved drafts are the first implementation, complete.
        whole = any(op.get("tool") == "run_agent" and op.get("status") == "ok"
                    and (op.get("result") or {}).get("outcome") == "completed" and _whole(_request(op.get("params")))
                    for op in state.history)
        if (missing or walked["reruns"]) and not whole:
            return Stop(pair.DraftIncomplete("The first implementation is incomplete: no saved files for "
                                             + ", ".join(missing or [item.get("scope") or "a request"
                                                                     for item in walked["reruns"]])))
        return Step("finish_draft", caller=CALLER)
    if action == "initial" or action in ("pause", "wait", "fail") or advised["next"]["reason"] in BUDGET_STOPS:
        return _advised(state, advised)
    return Stop(pair.DraftIncomplete("A draft job writes the first implementation and nothing else; the advice was "
                                     + str(action)))


def _waiting_draft(state, advised):
    """A draft job's step in parallel mode (planned), where it is the advice's turn: the draft job
    does not end with its first implementation. While its main job still freezes the contract it
    compares what it wrote with the original's own checks (its one baseline: the checks the
    original came with, never the main job's designed tests) and repairs what fails, as a single
    job would: its controller is asked before each author call of the first implementation and,
    from its first comparison on, at every step (strategies.controller.admission), so what is
    repaired and for how many rounds is the agent's decision. What it found and repaired is no
    evidence of anything: the main job compares the imported candidate with its own baseline, in
    full.

    The layers of the first implementation, and the requests of a split written again, come first
    while there are any (_layer, _rerun), also after the main job sealed: it waits for them.
    Otherwise the job ends (finish_draft, which a controller's batch does not hold up: forced) as
    soon as it holds a candidate and its main job has sealed, the advice would deliver (the
    candidate passes the draft job's comparison), or the advice stops (attempts, behavior repairs,
    time or tokens are spent, or it waits for an owner): the main job takes the candidate as it is.
    The drafts an author call left are saved before the advice is read (_preliminary), so a repair
    that had just ended when the main job sealed is the candidate handed over, not compared here.
    A restore the advice decides is made before the job ends, so the candidate handed over is the
    better one; once the main job has sealed it is taken without a round, like the end (forced).
    A draft job without a candidate takes the advice's step as any job; where that is
    a stop, the job ends without a draft and its main job writes the first implementation itself.

    Where the owner turned performance acceptance on, a draft job measures nothing: it froze no
    performance contract, and its main job holds the imported candidate to the original's
    performance. So its advice misses no comparison of a candidate that passed (_observed,
    performance.measures), and the job ends there as it does without performance acceptance. Any
    other evidence the advice misses is observed as before.

    An author that failed, or a cut of the controller's that left scopes unwritten, does not end
    this draft job as it ends one that only writes (DraftIncomplete): the comparison shows what is
    missing and a repair or an implement call writes it, here or in the main job."""
    advice = advised["next"]
    action = advice["action"]
    walked = _authored(state)
    if action in ("initial", "verify") or walked["retry"]:
        found = _rerun(state, walked["reruns"]) if walked["reruns"] else _layer(state, walked)
        if found is not None:
            return found
    if ledger.candidate(state) is not None and action not in RESTORING and (
            pair.main_sealed(state.config) or action not in ("initial", "verify", *ROLES)):
        return Step("finish_draft", caller=CALLER)
    return _advised(state, advised)


def _advised(state, advised):
    """The step of the advice ``advised`` (advise(state)) once nothing comes before it (see mainline)."""
    progress = state.progress
    head = ledger.head(progress)
    advice = advised["next"]
    action, reason = advice["action"], advice["reason"]
    if action in ROLES:
        return Step("run_agent", {"role": ROLES[action]}, caller=CALLER)
    if action == "verify":
        kind = advice["missing"][0]
        params = ({"check_names": advice["screen"]} if kind == "verification" and advice["screen"] else
                  {"check_names": ["candidate-check-" + str(index) for index, _
                                   in enumerate(state.config["candidate_checks"], 1)]} if kind == "checks" else {})
        return Step(OBSERVE[kind], params, caller=CALLER)
    if action in RESTORING:
        return Step("restore_candidate", {"candidate_id": advice["restore"], "reason": reason}, caller=CALLER)
    if action == "deliver":
        candidate = advice["candidate"]
        if reason == "frozen_evidence_changed":
            return Stop(ex.CheckpointInvalid("The comparison of " + candidate + " saw frozen inputs change, so it is "
                                             "no evidence to deliver on"), overridable=True)
        if next(row["scope"] for row in advised["candidates"] if row["candidate"] == candidate) == "targeted":
            return Step("compare_behavior", caller=CALLER)  # deliver needs a full comparison, not a screen
        if (head["selected"] or {}).get("id") != candidate:
            return Step("select_candidate", {"candidate_id": candidate, "reason": reason}, caller=CALLER)
        return Step("deliver", {"reason": reason}, caller=CALLER)
    rejected = advice.get("rejected")
    if action == "pause":
        return Stop(ex.RunnerOutputRejected(
            "Generated output was rejected " + str(progress.get("consecutive_rejections")) + " times in a row (last: "
            + str(rejected) + "); fix the runner, then resume.", rejected))
    if action == "wait" or reason in BUDGET_STOPS:
        # Nothing accepted can be delivered and the budget is spent: the job waits for its owner, who
        # adds to it or asks for what there is. A controller's agent may still decide otherwise.
        return Stop(ex.budget_wait(reason), overridable=_holds(state))
    return Stop(ex.RejectedOutputLimit("The configured author attempts were used and no verified candidate can be "
                                       "delivered", rejected), overridable=_holds(state))


def _holds(state):
    """Whether the job holds what it may still deliver without an author call: a saved candidate,
    drafts of its own an author call left that no save took yet (see _unsaved), or an
    implementation workspace whose drafts can be saved as one: one the controller made
    (create_implementation_workspace), or one of a parallel group that started (run_parallel_agents
    makes a workspace for each request before any author starts, and a group that saved nothing,
    such as one a session that could not run or a stop ended, leaves their drafts there)."""
    return bool(ledger.recorded(state.history, state.progress)) or _unsaved(state) is not None or any(
        op["tool"] == "create_implementation_workspace" and op["status"] == "ok"
        or op["tool"] == "run_parallel_agents" and op["status"] not in UNCOUNTED for op in state.history)


def _unsaved(state):
    """The job's own author call whose drafts no save took yet, with whether it has ended:
    ``(call, ended)``; None without one. It is authoring.unsaved, the test a controller job's
    restore, merge and selection of another candidate keep such drafts by (authoring.keep_drafts),
    so that what the advice saves next is what those refuse to replace: also the drafts a call that
    ended without a result (cancelled, stopped, or its worker died) changed."""
    return authoring.unsaved(state)


def _parallel(state):
    """Whether the owner switched the parallel mode on in a controller job (job_tools.parallel_mode;
    off by default): the mainline then repairs failures of several scopes in one group. The layers
    of a first implementation need no mode (job_tools.layering). A fixed job's mainline has neither."""
    return _final(state) and parallel_mode(state.config) is not None


def _parallel_step(state, advised):
    """The parallel mainline's step where it is not the advice's (controller-tools-design 16.4.5), with
    the action it follows (see mainline), or None. While the advice would start the first
    implementation or verify the newest candidate (initial, verify), the requests of the job's
    latest split whose files its merge does not hold are written again one by one (_rerun), else
    the next layer of a first implementation of several scopes is written (_layer). Such a request
    whose call or save was refused is written again once more, whichever author mode the advice then
    retries (a repair's for a repair request), as the advice retries any refused output (_authored:
    retry). Where it decides a repair, failures in several scopes are repaired in one split
    (_repair), but not right after a group that saved nothing (no_candidate): another one like it
    would most likely make nothing again, and with no refusal on record the pause after refusals in
    a row would never stop it, so the advice's one repair call follows, as a first implementation's
    layers end there (decision 60). The mainline never speculates: only a controller groups authors
    so. A delegation takes these steps as any other (normal knows a split's outcomes) and still stops
    before a repair, the controller's decision: also before a repair request written again, whose
    action is its role's decision."""
    action = advised["next"]["action"]
    if action != "verify" and action not in ROLES:
        return None
    walked = _authored(state)
    if action in ("initial", "verify") or walked["retry"]:
        found = _rerun(state, walked["reruns"]) if walked["reruns"] else _layer(state, walked)
        role = found and found.params.get("role", "implement")  # a layer's split names its requests' role
        return found and (found, action if role == "implement" else authoring.ROLES[role])
    if action in ("behavior_repair", "delivery_repair") and not walked["empty"] and _parallel(state):
        found = _repair(state)
        return found and (found, action)
    return None


def _authored(state):
    """What the job's author calls wrote of its scopes, read from its journal in order.

    ``written``: the scopes an implement call for one wrote (run_agent with a scope, or a request of
    a run_parallel_agents split) that a candidate holds: a save of the drafts the call left (one that
    did not return leaves them waiting for the save made again, unless it sealed its candidate before
    its worker died, see _sealed_saves), with those of every call before it that the same save took,
    since an author call works on the drafts no save took yet and one whose output was refused leaves
    them as the calls before it made them (a call that ended without a result, whose line cannot say
    whether its author started, only for a save right after it); or the candidate a split's merge
    made, which holds no request that lost a path or whose drafts were not saved (see _again), also
    one sealed before a worker that died could write the split's line (_sealed_split), and besides
    them what its base held: a split built on another candidate than the one the job held does not
    hold what a later candidate added. ``reruns``: those requests of the job's latest split that no
    save of a call made again took yet, in their order but for the one a call wrote again last, which
    comes first (_same: a controller's call of the request's role and scope or capabilities is one,
    whatever instructions it gives, in whichever order it takes them, as the run page tells one,
    run_flow.reruns), while no other author call or replacement of the drafts came since (the
    controller then took over); ``retry``: the first of them was written again and that call, or the
    save of its drafts, was refused, with nothing since (the advice retries refused output in that
    call's mode, see _parallel_step). ``layered``: every author call of the job is an implement call
    for a scope and no restore, merge or selection replaced the drafts, so the job still writes its
    first implementation scope by scope (the mainline's layers, or a controller's calls of the same
    form). ``empty``: the job's latest author call is a group that saved nothing (no_candidate). A
    call that never started is none (UNCOUNTED), and one whose output was refused wrote nothing: a
    split whose candidate was refused (rejected) is taken again, as a refused save is. A reviewer's
    call is none either (_reviews): it writes no draft, so the layers and the reruns go on after it.

    An author that failed ends both the layers and the reruns, as the fixed pipeline's
    scope-by-scope call ends at a failed session (_sessions), and what was saved is verified as it
    is (the owner's decision 58): a run_agent call that ended failed (a non-zero exit, also at
    nanolize's time limit), and a split one of whose requests did (its status, as
    run_workspace_agents reports a call; a request that only lost a path is no failure). So does a
    split that merged nothing (no_candidate), which another one like it would most likely repeat."""
    written, reruns, layered, retry, empty = set(), [], True, False, False
    drafted = []  # (request, whether its call returned) of the author calls whose drafts no save took yet
    holds = {}  # candidate id -> the scopes written into it, of the candidates a save or a split made while layered
    sealed = _sealed_saves(state)
    for position, op in enumerate(state.history):
        tool = op.get("tool")
        if op.get("status") in UNCOUNTED or tool not in (*AUTHORS, *REPLACING, "save_candidate", "import_draft"):
            continue
        if tool == "import_draft":
            # A pair's main job took its draft job's files (imported: its candidate holds every scope the
            # draft job wrote) or integration refused them and they stay as drafts (rejected): either way
            # the layers are over, and what follows is the comparison or one implement call for the whole
            # selection. An import that found no draft changed nothing: the main job writes the layers.
            result = _imported(state, op)
            if result.get("outcome") in ("imported", "rejected"):
                layered, reruns, retry, drafted = False, [], False, []
                if result["outcome"] == "imported":
                    written = set((result.get("draft") or {}).get("scopes") or ())
                    holds[result.get("candidate_id")] = frozenset(written)
            continue
        if _reviews(op):
            continue  # a reviewer reads and reports: it writes no draft, so it takes nothing over
        if tool in AUTHORS:
            empty = tool == "run_parallel_agents" and op["status"] == "ok" and op.get("outcome") == "no_candidate"
        if tool == "save_candidate":
            if op["status"] != "ok" and position not in sealed:
                continue  # it did not return: the drafts wait for the save that is made again (_preliminary)
            saved, taken = op["status"] != "ok" or op.get("outcome") == "done", [request for request, _ in drafted]
            if saved:
                written.update(request["scope"] for request in taken if _implements(request))
                holds[(op.get("result") or {}).get("candidate_id") or sealed.get(position)] = frozenset(written)
            left = [item for item in reruns if not any(_same(call, item) for call in taken)]
            if len(left) < len(reruns):  # those it took are written again, or the latest of them (first) again
                reruns, retry = (left, False) if saved else (reruns, True)
            drafted = []
        elif tool in REPLACING or tool == "run_workspace_agents":  # a workspace's call leaves the job's drafts alone
            layered, reruns, retry = False, [], False
            drafted = [] if tool in REPLACING else drafted
        elif tool == "run_agent":
            request, refused = _request(op.get("params")), _refused(state, op)
            failed = op["status"] == "ok" and op.get("outcome") == "failed"  # its author exited non-zero
            layered = layered and _implements(request) and not failed
            # A request of the split written again, whichever it is (the controller may take them in any order),
            # comes first: it is the one written again once more when this call or the save of its drafts is refused.
            found = next((index for index, item in enumerate(reruns) if _same(request, item)), None)
            reruns = [] if found is None or failed else [reruns[found], *reruns[:found], *reruns[found + 1:]]
            retry = bool(reruns) and refused
            if not refused:
                drafted = [*(item for item in drafted if item[1]), (request, op["status"] == "ok")]
        else:
            params, result = op.get("params") or {}, op.get("result") or {}
            requests = [_request(item) for item in params.get("requests") or []]
            split = params.get("group") == "split"
            layered = layered and split and all(_implements(item) for item in requests)
            drafted, reruns, retry = [], [], False
            if split and op["status"] != "ok":  # its line holds no merge: one may have been sealed all the same
                result = _sealed_split(state, op, len(requests))
            if not split or result is None:
                continue
            entries = result.get("requests") or []
            if any(entry.get("status") == "failed" for entry in entries) or op.get("outcome") == "no_candidate":
                layered = False  # an author failed (decision 58), or nothing was merged: the advice decides
            elif result.get("candidate_id"):
                if params.get("base") is not None and params["base"] != op.get("candidate"):
                    # Built on another candidate than the one the job held: base's files went back to the drafts
                    # first, as a restore puts them, so its candidate holds what base held, never what a later
                    # candidate added (what base holds is known for a candidate a save or a split made here).
                    written = set(holds.get(params["base"], ()))
                again = _again(result, len(requests))
                reruns = [requests[index] for index in again]
                written.update(item["scope"] for index, item in enumerate(requests)
                               if index not in again and _implements(item))
                holds[result["candidate_id"]] = frozenset(written)
    return {"written": written, "reruns": reruns, "layered": layered, "retry": retry, "empty": empty}


def _reviews(op):
    """Whether the author call of the journal line ``op`` only reviewed: run_agent of the reviewer
    role, or a workspace batch all of whose requests are reviewers. A reviewer changes no
    generated file (what it changes is discarded) and its report comes back in the call's result,
    so such a call neither ends the layers of a first implementation nor drops the requests of a
    split that wait to be written again. While no tool returned a report a controller could not
    call a reviewer, so every author call of a controller's was one that wrote drafts."""
    params = op.get("params") or {}
    if op.get("tool") == "run_agent":
        return params.get("role") == "reviewer"
    requests = params.get("requests") or []
    return op.get("tool") == "run_workspace_agents" and bool(requests) and all(
        isinstance(item, dict) and item.get("role") == "reviewer" for item in requests)


def _sealed_split(state, op, count):
    """What the run_parallel_agents split of the journal line ``op``, which did not return (its worker
    died, or a stop ended it), made when its merge was sealed before its line was written: the
    result its line would hold, as far as _authored reads one (candidate_id, rerun and each of its
    ``count`` requests' status and saved version), or None when no merge of it was sealed (then it
    made nothing, and its requests are written again). The merge's candidate record names the
    group (made.group.operation) and its parts, each request's saved version in request order; a
    request lost a path where an earlier part had copied the same path with other bytes or another
    mode, as the merge took them (authoring.parts_plan with on_conflict first). Each request's
    status is the line's, else that of its workspace's call (the workspace's record names the group
    and the request)."""
    from ..job_tools import operation_id, workspaces
    identity = operation_id(op)
    records = {record["id"]: record for record in ledger.candidates(state)}
    merged = next((record for record in records.values() if record["made"].get("by") == "merge"
                   and (record["made"].get("group") or {}).get("operation") == identity), None)
    if merged is None:
        return None
    parts = [part for part in merged["made"].get("parts") or [] if part["candidate_id"] in records]
    owner, lost = {}, set()
    for part in parts:
        record, since = records[part["candidate_id"]], records.get(part.get("changed_since"))
        # The files the merge copied for the part: never the report mapping, which it combines (merged_files).
        names = authoring.merged_files(authoring.changed_since(record, since)[0] if part.get("changed_since")
                                       else sorted(record["archive"]["files"]))
        for name in names:
            held = (record["archive"]["files"][name], record["archive"]["modes"].get(name))
            if owner.setdefault(name, held) != held:
                lost.add(part["request"])
    statuses = {entry.get("request"): entry.get("status") for entry in (op.get("result") or {}).get("requests") or []}
    root = state.job_dir / workspaces.ROOT
    for directory in sorted(root.iterdir()) if len(statuses) < count and root.is_dir() else []:
        try:
            record = ex._read(directory / "record.json")
        except (OSError, ValueError):
            continue
        group = record.get("group") or {}
        if group.get("operation") == identity and record.get("calls"):
            statuses.setdefault(group.get("request"), record["calls"][-1].get("status"))
    versions = {part["request"]: part["candidate_id"] for part in parts}
    return {"candidate_id": merged["id"], "rerun": sorted(lost),
            "requests": [{"request": number, "status": statuses.get(number), "candidate_id": versions.get(number)}
                         for number in range(1, count + 1)]}


def _sealed_saves(state):
    """sealed_saves of the job's journal, its records read as the ledger reads them."""
    return sealed_saves(state.history, getattr(state, "progress", {}),
                        lambda item: ledger._content(state.job_dir, item)["made"])


def sealed_saves(history, progress, made):
    """The saves of the journal ``history`` that did not return (their worker died, or a stop ended them)
    but sealed their candidate before that, by their position in it: {position: the candidate's id}.
    Such a candidate is one no journal line names, only the state head in ``progress`` (see
    ledger.recorded), that an author's drafts made (``made(reference)``: how its record says it was
    made, by author; an import of a pair's draft makes one so too, marked with its ``draft``, and that
    one is the import's, never a save's: pair.import_state reads it), and a save takes the next number,
    so it is the first of those whose number comes after every candidate the lines before the save
    name and before every one the lines after it name. A save that sealed nothing (recovery undid it) has none: the
    drafts wait for the save that is made again, which names its candidate. The parallel mainline
    (_authored) and the run page's layers (run_dashboard._layers) read such a save as one that returned."""
    lines = [position for position, op in enumerate(history) if op.get("tool") == "save_candidate"
             and op.get("status") not in UNCOUNTED and op.get("status") != "ok"]
    if not lines:
        return {}
    named = [[int(item["id"].rsplit("-", 1)[1]) for item in op.get("artifacts") or [] if item.get("kind") == "candidate"]
             for op in history]
    known = {number for numbers in named for number in numbers}
    unnamed = sorted(int(item["id"].rsplit("-", 1)[1]) for item in ledger.recorded(history, progress)
                     if int(item["id"].rsplit("-", 1)[1]) not in known and (made(item) or {}).get("by") == "author"
                     and not (made(item) or {}).get("draft"))
    found = {}
    for position in lines:
        floor = max([0, *(number for numbers in named[:position] for number in numbers), *(
            int(value.rsplit("-", 1)[1]) for value in found.values())])
        ceiling = min([float("inf"), *(number for numbers in named[position + 1:] for number in numbers)])
        number = next((number for number in unnamed if floor < number < ceiling), None)
        if number is not None:
            found[position] = candidate_id(number)
    return found


def _request(params):
    """An author call's request as the mainline tells one from another and makes it again (run_agent's
    parameters): its role (implement unless it names one) and what it names; a scope stands for its
    capabilities, which run_agent takes from it."""
    params = params or {}
    request = {"role": params.get("role") or "implement"}
    for key in ("scope", "capabilities", "issue_ids", "instructions"):
        if params.get(key) and not (key == "capabilities" and params.get("scope")):
            request[key] = params[key]
    return request


def _whole(request):
    """Whether an author call's ``request`` (_request) writes the whole selection: an implement call
    that names no scope, no capabilities and no issues, whatever its instructions."""
    return request["role"] == "implement" and not any(request.get(key) for key in ("scope", "capabilities", "issue_ids"))


def _implements(request):
    """Whether an author call's ``request`` (_request) writes one scope of the first implementation."""
    return request["role"] == "implement" and bool(request.get("scope"))


def _same(request, other):
    """Whether the author call's ``request`` (_request) writes the request ``other`` of a split again: the same
    role and the scope it names, else the same capabilities, whatever instructions or issue ids it gives (the
    controller's guide has it name the paths a request lost in its instructions), as the run page tells a
    request written again (run_flow.reruns, the owner's decision 65); a request that names neither is the
    same only as it was."""
    def named(item):
        return (("scope", item["scope"]) if item.get("scope") else
                ("capabilities", sorted(item["capabilities"])) if item.get("capabilities") else item)
    return request["role"] == other["role"] and named(request) == named(other)


def _refused(state, op):
    """Whether the author call of the journal line ``op`` had its output refused, so that it left the
    drafts as they were: its outcome, and for a call that raised once its refusal was on record (a
    runner that could not run), its receipt."""
    if op["status"] == "ok":
        return op.get("outcome") == "rejected"
    return any(item["kind"] == "agent" and ledger._content(state.job_dir, item).get("status") == "rejected"
               for item in op.get("artifacts") or [])


def _again(result, count):
    """The requests of a split (of ``count``) whose files the candidate its merge made does not hold, which
    are to be written again, as indexes of its requests in their order: those that lost a path to an
    earlier one (rerun) and those whose drafts were not saved (no candidate_id: the author was refused,
    changed no file, or a save refused its drafts). A split names a request by its number, from 1."""
    numbers = {*(result.get("rerun") or []), *(entry.get("request") for entry in result.get("requests") or []
                                               if not entry.get("candidate_id"))}
    return sorted(number - 1 for number in numbers if type(number) is int and 1 <= number <= count)


def _rerun(state, reruns):
    """run_agent for the first of ``reruns`` (see _authored), as its request was made, on the candidate
    the split's merge made, when an author call of its role can start now; None (the advice's step,
    which verifies that candidate as it is) otherwise."""
    request = reruns[0]
    return Step("run_agent", dict(request), caller=CALLER) if _callable(state, request["role"]) else None


def _layer(state, walked):
    """The step of the next layer of a first implementation of several scopes (scopes.partition, in
    the dependency layers of scopes.layers, which chain the parts of a group cut into parts): its
    scopes no call wrote yet (``walked``, see _authored), two or more in one run_parallel_agents
    split (more than GROUP in calls of at most GROUP, see _groups), one by run_agent for its scope,
    whose drafts the next step saves. None, which leaves the step to the advice (the comparison once
    every scope is written), with fewer than two scopes, once every scope is written, once another
    author call or a replacement of the drafts came or an author failed (see _authored), when no
    author call can start now (what was written is verified as it is, as the fixed pipeline's
    scope-by-scope call ends where time or tokens end), and while nothing is written when the
    owner's attempt limit leaves fewer author calls than the layers take: the whole selection is
    then one call, as without the parallel mode."""
    if not walked["layered"]:
        return None
    layers = _waves(state, _partition(state))
    pending = [[name for name in layer if name not in walked["written"]] for layer in layers]
    if not any(pending) or not _callable(state, "implement"):
        return None
    allowed = authoring.left(state.config, state.progress)
    if not walked["written"] and allowed is not None and allowed < sum(len(_groups(layer)) for layer in pending):
        return None
    number, layer = next((number, layer) for number, layer in enumerate(pending, 1) if layer)
    if len(layer) == 1:
        return Step("run_agent", {"role": "implement", "scope": layer[0]}, caller=CALLER)
    return Step("run_parallel_agents", {"group": "split", "requests": [{"role": "implement", "scope": name}
                                                                       for name in _groups(layer)[0]],
                                        "reason": (LAYER if _by_layer(state) else GROUPED).format(
                                            number=number, count=len(layers))}, caller=CALLER)


def _repair(state):
    """The repair the advice decides, as one run_parallel_agents split when what fails on the current
    candidate is in two scopes or more: one repair call for each such scope, in the partition's order,
    with the ids of its scope's issues that fail on it (controller_memory: unresolved). None, the
    advice's one repair call, with fewer than two scopes, when an issue's capabilities are in more
    than one scope or in none (a check of the whole selection, of a group cut into parts, the owner's
    own checks), and when the failures are in more scopes than one call takes (GROUP)."""
    found = _partition(state)
    if len(found) < 2:
        return None
    from .. import controller_memory
    owners = {}
    for scope in found:
        for name in scope["capabilities"]:
            owners.setdefault(name, set()).add(scope["id"])
    failing = {}
    for issue in (controller_memory.feedback(state.config, state) or {}).get("issues") or []:
        if issue["status"] != "unresolved":
            continue
        within = set().union(*(owners.get(name, set()) for name in issue["capabilities"]))
        if len(within) != 1:
            return None
        failing.setdefault(within.pop(), []).append(issue["id"])
    if not 2 <= len(failing) <= GROUP:
        return None
    return Step("run_parallel_agents", {"group": "split", "requests": [
        {"role": "repair", "scope": scope["id"], "issue_ids": sorted(failing[scope["id"]])}
        for scope in found if scope["id"] in failing], "reason": REPAIRS}, caller=CALLER)


def _callable(state, role):
    """Whether an author call of ``role`` can start now: what run_agent requires (authoring.authorable:
    an attempt the owner allows, the job's time and the owner's tokens) and the owner's limits on a
    kind of call, which authoring.spend refuses one over: on optimizations (their number, and one
    that could only be for size, size_only), on behavior repairs (repair_policy.behavior_repair_limit)
    and, in a job that judges
    performance, on performance repairs. A repair call is one of those when the evidence of the
    current code makes it one (authoring.role_mode: its behavior is accepted and its performance
    comparison failed), as after a split made for performance whose candidate the controller
    verified, and a behavior repair otherwise: a request of it written again would be refused once
    the repairs of its kind are spent, and a step of the mainline that is refused ends the job."""
    if authoring.authorable(state) is not None:
        return False
    if role == "optimize":
        return (state.config.get("max_optimization_attempts", 0) > state.progress.get("optimization_attempts", 0)
                and size_only(state.config, state.progress) is None)
    if role == "repair":
        left = behavior_repairs_left(state.config, state.progress)  # None: the owner set no limit
        if not performance.enabled(state.config):
            return left != 0
        spent = performance_evidence.repairs(state.config, state.progress)
        if spent["used"] < spent["max"] and left != 0:
            return True  # whichever kind the evidence makes the call, one of it is left
        speeding = authoring.role_mode(Context(state.config, state, CALLER), role) == authoring.SPEEDING
        return spent["used"] < spent["max"] if speeding else left != 0
    return True


def _waves(state, found):
    """The groups the mainline writes the scopes ``found`` (_partition) in, each once the one before
    it is saved; none for fewer than two scopes. The dependency layers (scopes.layers), and while
    the owner's parallel mode is on (planned) the groups that end sooner: all scopes in one, or in
    two (scopes.ways, its mainline), unless the owner's mode keeps the layers (its ``layers``).
    Every author is lent the original's source of what its scope
    builds on, so no scope has to wait for another to be written; before, the mode's mainline
    wrote by layer too, and on ten measured selections the layers were a chain or nearly one."""
    if len(found) < 2:
        return []
    if _by_layer(state):
        return scopes.layers(found)
    told = scopes.ways(ex._read(state.job_dir / "plan.json"), parallel_mode(state.config)["max_agents"])
    return next(way["groups"] for way in told if way.get("mainline"))


def _by_layer(state):
    """Whether the mainline writes a first implementation by dependency layer: without the owner's
    parallel mode, where the mode says so (its ``layers``), and in a job saved before it had the setting."""
    return not planned(state) or parallel_mode(state.config).get("layers", True)


def _partition(state):
    """The selected capabilities in scopes (scopes.partition of the plan in force); none when the plan
    cannot be read."""
    try:
        return scopes.partition(ex._read(state.job_dir / "plan.json"))
    except (OSError, ValueError, KeyError):
        return []


def _groups(names):
    """``names`` in consecutive groups of at most GROUP, as even as they can be: 21 are 11 and 10, never
    20 and one, which run_parallel_agents would not take."""
    count, groups, start = -(-len(names) // GROUP), [], 0
    for index in range(count):
        end = start + len(names) // count + (index < len(names) % count)
        groups.append(names[start:end])
        start = end
    return groups


def taken(state, step):
    """The advice's ``step`` as a controller job takes it when its agent did not choose: a
    comparison that would find no original baseline (freeze.original_baseline refuses it: the
    original's environment was prepared, or what its checks read drifted, since the newest capture)
    captures the baseline first, and so does the seal of the contract on a baseline whose
    fingerprint no longer holds (seal_contract refuses it; what the records show, _freeze sees). The
    original is fingerprinted only here, where the job's worker takes the step under its owner's
    execution authorization (the probe starts each check's interpreter), never for the advice the
    agent or job-show read."""
    captured = state.job_dir / "baseline-result.json"
    if not (isinstance(step, Step) and (step.tool == "compare_behavior" or step.tool == "seal_contract"
                                        and layout(state.config) == "separate" and captured.is_file())):
        return step
    root, plan = freeze.original_root(state.job_dir, state.progress), ex._read(state.job_dir / "plan.json")
    baselines = {"sealed": ex._read(captured)} if step.tool == "seal_contract" else freeze._baselines(state)
    found = guard.find(baselines, freeze._fingerprint(Context(state.config, state, CALLER), root, plan),
                       freeze._bound(state))[1]
    return step if found is not None else Step("capture_baseline", caller=CALLER)


def unusable(state):
    """Why the original baseline the job would compare with now is no usable oracle
    (freeze.baseline_problems, see _baseline); empty when it is usable, and once an owner's
    authorization brought other requirements: the sealed baseline never observed them (the
    readiness audit is theirs now), their own baselines are captured in the re-freeze, and an
    unusable one is a gap acceptance reports."""
    if ledger.head(state.progress)["requirements_contract"] != contract.INITIAL:
        return []
    return freeze.baseline_problems(state.config, _baseline(state))


def _baseline(state):
    """The original baseline the job would compare with now, as far as its records tell without
    fingerprinting the original (see taken): the newest one captured under the contract in force,
    when that contract holds every requirement, and the original's environment revision now (one
    whose fingerprint is incomplete also under the candidate's, as baseline_guard.find takes it).
    So a usable recapture clears the stop an unusable sealed baseline made, and a newer unusable one
    brings it back. Without such a capture (the original was prepared since, or a selection of the
    checks is in force, whose baseline is diagnostic) it is the one the contract was sealed with."""
    revisions = ledger.revisions(state.progress)
    if contract.whole(freeze._contract(state)[0]):
        # The contract a baseline of the contract in force belongs to: for one that was saved over the
        # requirements with no selection, the contract that carries them (contract.baseline_contract).
        belongs = contract.baseline_contract(state)
        for record in reversed(list(freeze._baselines(state).values())):
            guard = record.get("reuse_guard") or {}
            if (guard.get("contract") == belongs
                    and guard.get("original_environment_revision") == revisions["original_environment_revision"]
                    and (guard.get("complete")
                         or record.get("environment_revision") == revisions["environment_revision"])):
                return record
    return ex._read(state.job_dir / "baseline-result.json")


def _freeze(state):
    """The next freeze step, each once and in the job's order (freeze.order): the worktrees
    (create_workspace), when the owner configured preparation recipes the original's preparation
    and then the candidate's, the original baseline, the designed leaf tests, the baseline again on
    the tree that holds them (freeze.capture_owed) and the sealed contract. A controller job's order
    leaves out the test design when its leaf test policy turns it off (freeze.switched_off). In a controller job the original baseline
    is captured again before the seal when its record shows it stale (freeze.stale: the original was
    prepared after it), which seal_contract would refuse; and where a design call named its leaves,
    one more design comes before the seal, for the targets no call was asked to design for
    (freeze.design_again): the step is taken once for every target, not once by its name."""
    steps = freeze.order(state.config)
    order = [(steps[0], {}),
             *[("prepare_environment", {"target": target}) for target in ("original", "candidate")
               if state.config.get("prepare_checks")],
             *[(name, {}) for name in steps[1:]]]
    if layout(state.config) == "shared":  # one worktree, prepared once (also without recipes, as plugin's)
        order = [(name, {}) for name in steps]
    # Of every launch (see freeze._in_order): a resumed freeze goes on where it stopped, also after the
    # steps an agent took with other parameters. Running a preparation again would advance the
    # original's environment revision and leave the baseline captured after it stale.
    separate = layout(state.config) == "separate"
    # A design that read an unsafe baseline designed nothing (not_run, unsafe_baseline). In a controller job it
    # is not the order's design step: once a capture is safe again the step is taken, for every target. (In a
    # fixed job the mainline forces no capture, and its design step stays taken as it was.)
    done = {_frozen(op["tool"], op.get("params") or {}) for op in state.history
            if op["status"] == "ok" and not (separate and _undesigned(op))}
    name, params = next(item for item in order if _frozen(*item) not in done)
    captured = state.job_dir / "baseline-result.json"
    unsafe = captured.is_file() and freeze._unsafe(ex._read(captured))
    if unsafe and (name == "seal_contract" or (separate and name == "design_leaf_tests")):
        # seal_contract refuses an unsafe baseline: taken unasked it would come back blocked and fail the
        # job with no word of why, and a design that reads one designs nothing. No agent is asked before
        # the first comparison, so the rule is fixed, and in a controller job it comes before the design:
        # the baseline is captured again once (force), and one that is still unsafe stops the job for
        # its owner (strategies.controller._unanswered pauses it), who resumes it once the cause is gone.
        if separate and not _forced(state):
            return Step("capture_baseline", {"force": True}, caller=CALLER)
        return Stop(ex.BaselineUnusable("The original baseline is unsafe: its checks changed frozen inputs, so it "
                                        "is no oracle to seal the contract on"), overridable=True)
    if name == "seal_contract" and (leaves := freeze.design_again(state)):
        # A design call that named its leaves (an owner's, by hand) is the order's design step whatever it
        # named: the seal would leave the job's other targets (leaves without a valid test, original tests
        # to migrate) as gaps that no tool closes after it. It comes before the capture the first design
        # owes, so that both designs pay one capture.
        return Step("design_leaf_tests", {"leaves": leaves}, caller=CALLER)
    if name == "seal_contract" and freeze.settle_unfinished(state):
        # A settle that wrote its record and did not return (its worker died, or a cancellation landed, before
        # or after it saved the plan): taken again first, with that record. A capture taken first found a plan
        # that is not its baseline's and nothing changed for its reuse guard: a controller job captured so
        # forever, and never reached the settle or the seal.
        return Step("settle_untested", caller=CALLER)
    if name == "seal_contract" and freeze.capture_owed(state):
        # The seal refuses a baseline that is not the job's plan's (design_leaf_tests committed files after its
        # capture, in either layout) or that a comparison would not use (a controller job: the original was
        # prepared after its capture): taken unasked it would come back blocked and fail the job. A plain
        # capture makes it current, as the guard reuses only a saved baseline whose complete fingerprint holds
        # now. What the records cannot show (a changed installation) the worker sees before it seals (taken).
        # The capture a settle owes is forced: the plan changed and nothing its checks read did, so the reuse
        # guard of a controller job would hand back the baseline of the plan before it, and the seal refuse it.
        # By the settle's record (freeze.settled_since), not by its journal line: a capture that kept what the
        # settle had left out changed the plan again, and owes the same.
        settled = freeze.settled_since(state) and freeze.redesigned(state, ex._read(captured))
        # In a job whose freeze runs the wider way (execution._freeze_wide), a settle that kept every
        # capability owes no run of the checks: the capture is asked without force, finds the saved baseline
        # by its fingerprint and binds what it observed to the plan the settle made (freeze._capture), or
        # captures where it cannot.
        if settled and ex._freeze_wide(state.config) and freeze.settled_kept_all(state):
            settled = False
        return Step("capture_baseline", {"force": True} if settled else {}, caller=CALLER)
    if name == "seal_contract" and freeze.settle_owed(state):
        # The job's baseline is its plan's, and it leaves selected capabilities without a valid test that the
        # owner's policy keeps as the original's or leaves out of the edition. The job settles them now, once:
        # the plan it makes is not the baseline's, so the rule above takes the capture, and the seal follows.
        return Step("settle_untested", caller=CALLER)
    return Step(name, params, caller=CALLER)


def _undesigned(op):
    """Whether the journal line ``op`` is a test design that designed nothing because the baseline it
    read was unsafe (design_leaf_tests' not_run, unsafe_baseline)."""
    result = op.get("result") or {}
    return (op.get("tool") == "design_leaf_tests" and result.get("outcome") == "not_run"
            and result.get("reason") == "unsafe_baseline")


def _forced(state):
    """Whether this session's newest capture of the original baseline was a forced one: the mainline
    captures an unsafe baseline again once before it stops for the owner (_freeze), in every session,
    so a resumed job tries once more."""
    ended = [op for op in state.ops if op.get("status") == "ok" and op.get("tool") in ("capture_baseline", "settle_untested")]
    at = next((index for index in reversed(range(len(ended))) if ended[index]["tool"] == "capture_baseline"), None)
    if at is None or not (ended[at].get("params") or {}).get("force"):
        return False
    # The capture a settle owes is forced for the settle (_freeze), not as this retry: an unsafe one gets its retry.
    return not (at and ended[at - 1]["tool"] == "settle_untested")


def _frozen(name, params):
    """A freeze step as the freeze tools tell one from another (freeze._in_order): by its name, and a
    preparation also by its target, the parameter's default (original) when the call named none,
    whichever of the owner's recipes it ran."""
    return name, params.get("target", "original") if name == "prepare_environment" else None


def announce_stop(state, reason, restored=None):
    """Announce the repair stop a restore (of the candidate ``restored``) or a delivery applies when its
    ``reason`` is one of STOP_REASONS, as plugin announces a stop it records: once per job, so the
    delivery that follows a stop's restore says nothing again. The restore's candidate record keeps
    the reason, which is how later advice knows the stop (see recorded)."""
    if reason not in STOP_REASONS or state.progress.get("stop_reason") or any(
            record["made"]["by"] == "restore" and record["made"].get("reason") in STOP_REASONS
            for record in ledger.candidates(state)):
        return  # announced before, also by the decision a fixed job adopted (its progress keeps the stop)
    # Delivered on a full comparison of its code: a fresh one, or one made earlier on the same files (ledger.current).
    ex._event(state.job_dir, "repair_stopped", ex._STOP_TEXT[reason] + "; " + (
        restored + " is restored and delivered on a full comparison of its code." if restored
        else "the current candidate is delivered."), event_codes=[reason])
