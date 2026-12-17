# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance: what the evidence bound to the current candidate establishes, and what delivery makes of it.

The kernels are plain functions over evidence the caller passes in. None executes a check,
changes the job or chooses a next action; a controller job's agent decides what to do about a gap.

- audit_coverage: plugin's static readiness audit of the original requirements, as an observation;
- measure_code: plugin's token measurement and static inspection of the candidate's files;
- unstable_observations: the checks that both failed and passed on the same code;
- evaluate_acceptance(profile): the gaps between the bound evidence and acceptance;
- delivery: the status deliver gives the candidate and whether it may be pushed.

The controller's tools audit_coverage,
measure_code and evaluate_acceptance below, and deliver in job_tools.deliver, read the evidence
from the job's ledger (bound_evidence): the newest records of the current code (ledger.current:
bound to the current binding or, in a controller job, to another candidate with the same content
and every other binding field equal; a comparison only when it is full, a run of checks only when
it ran every owner delivery check).

The verdicts are plugin's. Profile "behavior" passes exactly when plugin's behavior acceptance
(rewrite_stages.checks_accepted) holds for the bound evidence. Profile "delivery" passes when
plugin's delivery would be "succeeded" (the original baseline ready, every obligation verified,
installation passed, the size measured) and the candidate is the one the
agent selected. Neither passes while an observation is unstable. A gap carries the controller
branches' name for what is missing. Gaps of both profiles:

- current_full_behavior_comparison_missing_or_failed: no full comparison of the current code
  (in a fixed job: the newest comparison bound to this candidate is missing or a screen), or it
  ran under a diagnostic contract (a selection of the checks), did not pass, has a failed check or
  saw frozen inputs change. One that is unverified for nothing but capabilities it left
  unverified (capabilities_alone) says why under ``causes`` (obligation_causes);
- original_retained_checks_not_passed: a retained check of the requirements has no passing verdict
  (not compared: missing_result; never observed on the original: original_baseline_not_passed, a
  gap and never a pass). A check the original itself failed, or did not run the same way twice,
  never was an oracle: it is listed under ``not_criteria`` with why (repair_policy.NOT_CRITERIA)
  and is no gap of this kind. It still leaves the original baseline unverified, so delivery
  reports original_coverage_incomplete, which names it, and is never succeeded;
- owner_delivery_checks_not_passed: an owner delivery check did not pass in the bound run (one its
  owner excluded because it cannot be executed here did not run: listed under ``excluded`` too;
  one whose batch got no GPU on a compute node did not run either: listed under ``no_gpu`` too);
- installation_not_passed: configured installation checks have not passed (for delivery, also
  when none are configured). One whose steps passed but those its owner excluded because they
  cannot be executed here (status not_run, workflow.check_installation) is no failure and a gap
  of delivery alone, which lists those steps (``not_run``) with the ``reason``;
- unstable_observations: a check both failed and passed on this content and environment
  (controller_memory.observed_code), so rerunning a check until it passes is never a pass, also
  not after a call that changes nothing a verdict depends on (the same checks saved again as
  another contract, a preparation that runs no recipe). A comparison's verdicts count against the
  same observation of the original (controller_memory.compared_with): one that changed because
  the original showed something else (its environment prepared, a baseline captured again) is
  none, and a check that is no criterion (see below) has no verdict.

Gaps of delivery alone:

- original_coverage_incomplete: the coverage audit or the original baseline is not ready, or that
  baseline is no usable oracle as plugin's seal judges it (freeze.baseline_problems: a selected
  leaf without a valid test under strict validation, no stable output contract, ...). Why a
  baseline is not ready is in the detail: ``baseline_checks``, the original's checks its own runs
  left no oracle, by alias and why (failed_on_original, flaky_on_original,
  unstable_output_on_original, tree_dependent_output for an output that differs with the tree the
  original runs in, excluded_cannot_run_here, or original_baseline_not_passed for one
  that gave no verdict), and ``baseline_issues``, the codes of its other issues; ``stale`` says why
  that baseline is not the one a capture would keep now (another contract, or the original's
  environment prepared since). A job whose original fails a check, or runs one unstably,
  therefore delivers at most completed_with_gaps. So does a job whose comparison set checks
  aside because they fail only as the job's scope baseline fails them (scope_baseline: the
  original fails them once what the selection removes is taken out): ``baseline_checks`` names
  them under fails_in_scope_baseline, also where the baseline itself is ready. They are gaps of
  the scope: no author is asked to repair them, and nothing after the seal closes them. A
  candidate that passes such a check has no gap for it;
- behavior_obligations_incomplete: the comparison's obligation ledger is not complete; ``causes``
  says why (obligation_causes);
- original_checks_not_verified: the conversion left original checks out of acceptance and some of
  their tests are still unverified (original_checks): nothing in this job judged what they pinned;
- performance_not_preserved: the job holds its candidate to the original's performance (an owner's
  switch) and criteria of the performance comparison bound to this candidate failed: benchmarks
  ran slower than allowed (the detail's status is failed). It is never a failure: a candidate
  that keeps the behavior and is slower is delivered with that said, as the owner decided;
- performance_not_measured: such a job, and the comparison bound to this candidate decided
  nothing (the measurement was inconclusive, the frozen contract has no criterion: no_criteria,
  or nothing was measured: not_measured), while something should have been measured
  (performance_evidence.gap). A job that measures what its project declares is judged claim by
  claim there: the detail names the claims the contract has no criterion for (``unmeasured``)
  and those a comparison did not decide (``undecided``). Where every claim is not applicable
  (its capability is not in the edition, or is kept as the original's) or is one the job has no
  way to measure, as its plan showed before it was submitted, nothing was owed and there is no
  gap. Nor is there one beside a comparison that passed, whatever else the claims say. A job
  whose project declares no performance (the owner's setting lists no claim) has nothing to
  hold a candidate to: it has neither gap, with or without a comparison. Never a failure;
- candidate_preparation_not_passed: the owner configured preparation recipes and the newest
  preparation of the candidate's worktree did not pass (freeze.preparation_failed; a controller
  job, which prepares its candidates apart from the original). What was observed of the candidate
  was observed beside recipes that failed, so a check that needs what they leave may have failed
  for that, or passed without it. The detail counts the recipes that ran and those that did not
  pass. Missing evidence and never a failure, and closable: a preparation that passes ends it;
- carried_joins_broken: a file the job keeps as the original's imports, from a module an author
  rewrote, a name that the candidate does not provide (job_tools.joins.gap: read from the source,
  nothing was imported). The kept code that imports it fails where it is imported, whether or
  not a check of the job reaches it. Missing evidence in the sense of this report, never a
  failure: no check observed it. The mainline's author calls for it are spent or cannot be
  made when a delivery is decided (strategies.advice._joins_call comes before every decision),
  so it holds no delivery back (closable);
- code_size_not_measured: the comparison could not measure the candidate's size;
- unresolved_unknowns: the job's agent recorded a question about the behavior of selected
  capabilities as blocked (record_unknown) and has not settled it since (manage.held): by the
  job's own record something of the selection is not established. Missing evidence and never a
  failure, since nothing was observed, and always closable: the agent settles its question
  (resolved or dropped). A question that is open is a note and no gap. What a reviewer reported
  is no gap either: a finding that was neither repaired nor dismissed holds a delivery only as
  the blocked question its controller records for it;
- candidate_not_selected: the current candidate is not the selected one.

Each gap says whether it is a failure (the evidence shows the candidate failing, as plugin's
delivery counts failures: a failed or timed-out check, changed frozen inputs, a failed owner or
installation check, an unmeasured size) or only missing
evidence (a check its owner excluded because it cannot be executed here is never a failure), and
whether a tool of the job can still close it (``closable``, see closable: when that is uncertain,
it can). Reports name checks by alias (check-N, candidate-check-N, installation-N of the plan and
configuration passed in), never by their real names, commands or output.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .. import controller_memory as memory
from .. import execution as ex
from .. import original_checks
from .. import performance, performance_evidence, records
from .. import rewrite_stages as stages
from ..repair_policy import behavior_repair_limit, classify_verification_failures, criteria
from ..rewrite_policy import size_target_allows_delivery
from . import freeze, ledger, tool

PROFILES = ("behavior", "delivery")
COMPARISON = "current_full_behavior_comparison_missing_or_failed"
RETAINED = "original_retained_checks_not_passed"
GAPS = (COMPARISON, RETAINED, "owner_delivery_checks_not_passed",
        "installation_not_passed", "unstable_observations", "candidate_preparation_not_passed",
        "carried_joins_broken", "original_coverage_incomplete",
        "behavior_obligations_incomplete", original_checks.GAP, *performance_evidence.GAPS,
        "code_size_not_measured", "unresolved_unknowns",
        "candidate_not_selected")  # in the order a report lists them
LISTED = 50  # check ids a report lists per group
LIMITATIONS = ["Passing checks is not proof of semantic equivalence.",
               "The report lists gaps; it does not choose the next action."]
# The bound artifact kinds acceptance reads (a job without performance acceptance has none of the last).
EVIDENCE = ("verification", "checks", "installation", "performance")
# The reasons original_coverage_incomplete names that nothing the job's tools do after the seal
# changes while its baseline is current (a capture would observe the same original again: see
# closable): a check the original itself failed or ran unstably (such a check caps delivery at
# completed_with_gaps), that its owner excluded because it cannot be executed here, or that the
# candidate fails only as the original does once what the selection removes is taken out (the
# job's scope baseline: no tool changes the selection, and no repair is asked for such a check).
# And an output check whose output on the original differs with the tree it runs in
# (repair_policy.TREE_DEPENDENT): the original prints the same again, and a candidate's tree is another.
CAPPED = frozenset({"failed_on_original", "flaky_on_original", "unstable_output_on_original", "excluded_cannot_run_here",
                    "fails_in_scope_baseline", "tree_dependent_output"})
# The causes of an incomplete obligation ledger (obligation_causes) that nothing the job's tools do after
# the seal changes: a selected capability without a valid test, for which no test is designed after the
# seal (the owner's decision 33); a check that is no criterion, which the original itself failed, ran
# unstably or could not run here (B15); and a check that ran no case on the original (7.1 of
# controller-tools-design). Each depends on the original alone.
SETTLED_OBLIGATIONS = frozenset({"no_valid_test", "no_criterion", "no_case_on_original"})
# The gaps that stay once the owner's limit on behavior repairs is reached and the job has nothing better
# than the candidate it holds: the gap of a full comparison that failed, which only a repair would close,
# and those that only wait for that comparison to pass (evaluate_acceptance, closable).
CAPPED_WITH = (COMPARISON, RETAINED, "behavior_obligations_incomplete", *performance_evidence.GAPS)
# The reasons of the ledger's coverage obligations (obligations.build_obligation_ledger) that say a
# capability has no valid test: its leaf's checks passed with it knocked out, only pinned tests stand for
# it, or no check covers it at all.
NO_VALID_TEST = frozenset({"no_valid_leaf_test", "pinned_without_knockout_evidence", "no_complete_declared_coverage"})
# Why the comparison gap leaves nothing to deliver, by the gap's reason.
UNDELIVERABLE = {
    "not_compared": "No full behavior comparison of the current code under the contract and environment in force (a "
                    "targeted comparison is a screen and never counts): run compare_behavior without check_names first",
    "targeted": "The newest comparison bound to the current candidate is a screen: run compare_behavior "
                "without check_names first",
    "frozen_evidence_changed": "The comparison bound to the current candidate saw frozen inputs change "
                               "(frozen_evidence_changed), so it is no evidence to deliver on: save or restore a "
                               "candidate that leaves them alone and compare it",
    "diagnostic": "The contract in force selects some of the requirements' checks: save the complete contract "
                  "(save_contract without check_names), capture its baseline and compare again before delivering"}


def performance_enabled(config):
    """Whether the job judges performance (evaluate_acceptance takes the record under that name)."""
    return performance.enabled(config)


def _check_aliases(plan):
    return {check["name"]: "check-" + str(index + 1) for index, check in enumerate(plan["manifest"]["checks"])}


def kept_code(plan):
    """The selected capabilities of ``plan`` that are kept code: each owns files, all of them under
    the manifest's ``carry``, so every candidate holds them as the original's and no author writes
    them. What stays unverified of such a capability is no gap of a delivery (the owner's decision):
    the result lists it, and nothing of the rewrite is open."""
    from ..capabilities import wholly_carried
    return wholly_carried(plan) & set(plan["selection"]["kept"])


def baseline_ready(plan, baseline):
    """Whether the original baseline is ready as an oracle for what authors write: its own record
    says so, or everything it is not ready for is a check of kept code alone (kept_code: a check
    the original fails, runs unstably or cannot run here, each of whose capabilities is kept as
    the original's). Such a check judges no author's work, so a job that keeps a capability
    because its check fails in this test environment is not left with a gap for that check."""
    if (baseline or {}).get("verification_status") == "ready":
        return True
    named, others = _baseline_reasons(plan, baseline or {})
    if others or not named:
        return False
    judged = _of_kept_code(plan)
    return all(alias in judged for aliases in named.values() for alias in aliases)


def _of_kept_code(plan):
    """The checks of ``plan``'s manifest, by alias, that judge kept code alone (kept_code): each
    names a capability, and every capability it names is kept as the original's."""
    kept = kept_code(plan)
    return {alias for alias, check in zip(_check_aliases(plan).values(), plan["manifest"]["checks"])
            if check["capabilities"] and set(check["capabilities"]) <= kept}


def audit_coverage(config, plan, root):
    """Plugin's readiness audit of ``plan`` (the plan that carries the original requirements) on the
    original source in ``root``, as an observation. It is static: nothing is executed. The owner's
    leaf exemptions apply as they do when a job freezes its contract."""
    from ..execution_readiness import audit_execution_readiness
    from ..leaf_test_validity import exempted
    from . import builds
    return coverage_observation(plan, audit_execution_readiness(
        root, plan, require_behavior_checks=True, exempted=exempted(config.get("check_validation")),
        policy=config.get("check_validation"), built=builds(config)))  # the job's word: its preparation has run there


def coverage_observation(plan, audit):
    """A readiness audit of ``plan`` (a fresh one, or the one the job sealed when it froze) as an
    observation: "ready", or "incomplete" with the issues. Missing coverage is a result, never a
    refusal ("blocked" is what the registry journals for a call that did not run). Checks appear
    by alias."""
    alias, found = _check_aliases(plan), audit["coverage"]

    def named(names):
        return [alias[name] for name in names]
    return {"outcome": "ready" if audit["status"] == "ready" else "incomplete",
            # Without the detail text and paths: they name test files and unmapped source.
            "issues": [{"code": issue["code"], "capabilities": issue.get("capabilities", []),
                        **({"check": alias.get(issue["check"])} if "check" in issue else {}),
                        **({"paths": len(issue["paths"])} if "paths" in issue else {})} for issue in audit["issues"]],
            "coverage": {**{key: found[key] for key in ("selected_source_leaves", "covered_source_leaves",
                                                        "uncovered_source_leaves", "exempted_source_leaves")},
                         "leaf_checks": {leaf: named(names) for leaf, names in found["leaf_checks"].items()},
                         **{key: named(found[key]) for key in ("usable_checks", "output_contract_checks",
                                                               "retired_checks", "mixed_checks", "uninspected_checks")},
                         "adaptations": {alias[name]: named(names) for name, names in found["adaptations"].items()}},
            "limitations": audit["limitations"]}


def measure_code(plan, root):
    """The size and structure of the code in ``root``, from its files alone: plugin's token measurement,
    counted as a comparison counts a candidate (the original's unchanged tests, documents and launcher
    settings are free), and the static inspection. Returns (record, observation): the complete
    measurement, which a caller keeps as the bound ``measurement`` artifact, and its summary. The
    summary has totals and counts only: file and symbol names stay in the record."""
    from ..analysis import inspect_repository
    from ..code_size import measure_code_size
    from ..code_quality import measure_quality
    from ..code_size import _tokenizer
    code = measure_code_size(root, original=plan["size_measurement"])
    structure = inspect_repository(root, limit=100)
    # What the tokens are, how much of the public surface is documented and (where the plan's original is
    # another tree) how much of the candidate is the original line for line. Numbers only, and kept in the
    # record alone: the summary a source-free agent sees is unchanged.
    original = Path(plan["root"]) if isinstance(plan.get("root"), str) else None
    quality = measure_quality(root, code["inventory"], _tokenizer(),
                              original if original is not None and original.is_dir()
                              and original.resolve() != Path(root).resolve() else None)
    record = {"code": code, "structure": structure, "quality": quality,
              "limitations": ["Code metrics are proxies: they do not measure how hard the code is to work with."]}
    baseline, target = plan["size_measurement"]["total_tokens"], plan["source_budget"]["target_tokens"]
    complete = code["complete"] and structure["complete"]
    return record, {
        "outcome": "measured" if complete else "incomplete",
        "tokens": {"source": code["source_tokens"], "configuration": code["configuration_tokens"],
                   "total": code["total_tokens"], "baseline": baseline, "target": target,
                   "retained_percent": round(100 * code["total_tokens"] / baseline, 2) if baseline else None,
                   "target_met": code["complete"] and code["total_tokens"] <= target},
        "files": {"counted": len(code["inventory"]),
                  "unmeasured": sum(entry["category"] == "unmeasured" for entry in code["excluded_files"].values())},
        # Simplification candidates by kind, among the 100 highest ranked; candidate_count counts them all.
        "structure": {**structure["metrics"], "python_import_edges": structure["python_import_edges"],
                      "candidates": dict(Counter(item["kind"] for item in structure["candidates"])),
                      "candidate_count": structure["candidate_count"]},
        "warnings": len(code["warnings"]), "limitations": record["limitations"]}


KNOWN_UNSTABLE = "known-unstable.json"  # in a job directory: the checks its owner marked while it ran


def known_unstable(config):
    """The names of the checks the owner declared unstable: at the job's start
    (``known_unstable_checks``) or since (KNOWN_UNSTABLE, see ExecutionController.mark_unstable).
    Such a check still runs and its failures are still repaired; only its changing verdict on
    unchanged code, which no author can repair, stops counting against acceptance."""
    names = set(config.get("known_unstable_checks") or [])
    try:
        names.update(ex._read(Path(config["job_dir"]) / KNOWN_UNSTABLE).get("checks", []))
    except (OSError, ValueError, KeyError):
        pass
    return {name for name in names if isinstance(name, str)}


def unstable_observations(config, plan, history, binding):
    """The checks that both failed and passed on the code ``binding`` names (its content and
    environment, see controller_memory.observed_code), from every observation of it the ledger
    keeps: each with its alias, its issue id and the artifacts of either verdict. A comparison's
    verdicts count against the same observation of the original (controller_memory.compared_with):
    a verdict that changed with what the original showed is no instability of the candidate.
    Reading an artifact verifies its bytes. One the owner declared unstable (known_unstable) says so."""
    code, job_dir, seen, named, order = memory.observed_code(binding), Path(config["job_dir"]), {}, {}, {}
    if code is None:
        return []
    for item in ledger.index(history):
        if item["kind"] in memory.KINDS and memory.observed_code(item.get("binding")) == code:
            result = ledger.get(job_dir, history, item["id"])
            against, order[item["id"]] = memory.compared_with(item["kind"], result), len(order)
            for declaration, status, _ in memory._observations(plan, config, item["kind"], result):
                key = memory._identity(item["kind"], declaration)
                (seen.setdefault(key, {}).setdefault(against.get(declaration.get("name")), {})
                 .setdefault(status, []).append(item["id"]))
                named[key] = declaration.get("name")
    aliases, known, found = memory._aliases(plan, config), known_unstable(config), []
    for key, groups in seen.items():
        both = [group for group in groups.values() if "failed" in group and "passed" in group]
        if both:
            found.append({"id": aliases.get(key), "issue_id": key,
                          **{status: sorted((artifact for group in both for artifact in group[status]), key=order.get)
                             for status in ("failed", "passed")},
                          **({"known_unstable": True} if named.get(key) in known else {})})
    return found


def _verdicts(plan, config, kind, record):
    """Each configured check of ``kind`` by alias: True when it passed in ``record`` (the bound run),
    False when it ran there without passing (plugin's delivery makes no difference between a failed
    and an inconclusive owner check), None when it did not run there: also one its owner excluded
    because it cannot be executed here (check_executor.EXCLUDED), and one whose batch got no GPU
    (check_executor.NO_GPU), whose row says so."""
    from ..check_executor import NOT_RUN_HERE
    declarations, prefix = memory._declarations(plan, config, kind)
    excluded = {row.get("name") for row in (record or {}).get("results") or [] if row.get("reason") in NOT_RUN_HERE}
    observed = {declaration["name"]: status == "passed" for declaration, status, _ in
                memory._observations(plan, config, kind, record or {}) if declaration["name"] not in excluded}
    return {prefix + str(index + 1): observed.get(declaration["name"])
            for index, declaration in enumerate(declarations)}


def _excluded(plan, config, kind, record):
    """The configured checks of ``kind`` that ``record`` (the bound run) did not run because their
    owner excluded them as unrunnable here (check_executor.EXCLUDED), by alias: no run here runs them."""
    from ..check_executor import EXCLUDED
    declarations, prefix = memory._declarations(plan, config, kind)
    excluded = {row.get("name") for row in (record or {}).get("results") or [] if row.get("reason") == EXCLUDED}
    return [prefix + str(index + 1) for index, declaration in enumerate(declarations) if declaration["name"] in excluded]


def _no_gpu(plan, config, kind, record):
    """The configured checks of ``kind`` that ``record`` (the bound run) did not run because the batch
    they were sent in got no GPU (check_executor.NO_GPU: the scheduler refused the request, or did
    not start it within the time it may wait in the queue), by alias. Nothing of the candidate's
    made that so, and no repair changes it."""
    from ..check_executor import NO_GPU
    declarations, prefix = memory._declarations(plan, config, kind)
    starved = {row.get("name") for row in (record or {}).get("results") or [] if row.get("reason") == NO_GPU}
    return [prefix + str(index + 1) for index, declaration in enumerate(declarations) if declaration["name"] in starved]


def _listed(ids):
    return ids[:LISTED] + (["and " + str(len(ids) - LISTED) + " more"] if len(ids) > LISTED else [])


def _baseline_reasons(plan, baseline):
    """Why ``baseline`` (an original baseline's result) is not ready, as its own record says it:
    ({why: the checks by alias}, the codes of its other issues). A check the original did not pass
    is failed_on_original when it ran to a verdict that it fails, excluded_cannot_run_here when its
    owner excluded it (check_executor.EXCLUDED) and original_baseline_not_passed when it gave no
    verdict (it could not be launched, it ran out of time); one whose repeated runs differed is
    flaky_on_original or unstable_output_on_original, and one whose output differed in a copy of
    the tree is tree_dependent_output (repair_policy.ORIGINAL_ISSUES)."""
    from ..repair_policy import EXCLUDED, ORIGINAL_ISSUES, observed_failure
    alias = _check_aliases(plan)
    results = {result.get("name"): result for result in baseline.get("checks") or [] if isinstance(result, dict)}
    checks, others = {}, set()
    for issue in baseline.get("issues") or []:
        code = issue.get("code") if isinstance(issue, dict) else None
        if code not in ORIGINAL_ISSUES:
            others.update([code] if isinstance(code, str) else [])
            continue
        for name in issue.get("checks") or []:
            result = results.get(name) or {}
            why = (ORIGINAL_ISSUES[code] if code != "preexisting_failure"
                   else EXCLUDED if result.get("reason") == EXCLUDED
                   else "failed_on_original" if observed_failure(result) else "original_baseline_not_passed")
            if name in alias:
                checks.setdefault(why, set()).add(alias[name])
    return ({why: _listed(sorted(ids, key=lambda value: int(value.rsplit("-", 1)[1])))
             for why, ids in sorted(checks.items())}, sorted(others))


def _coverage_detail(plan, coverage, baseline, problems, stale, scope=()):
    """The entry of the gap original_coverage_incomplete (see the module docstring), or None when
    the coverage audit and the original baseline are ready, that baseline is a usable oracle and
    the comparison set no check aside as the scope's. A
    baseline captured "ready" can still be no oracle: strict leaf validation is in its
    leaf_coverage. One that is not ready says why: an original check that failed or ran unstably
    there is no criterion and no gap of its own (not_criteria), but this one, so the reader sees it
    here. ``stale``: a capture now would observe the original anew (its environment was prepared
    since, or another contract is in force), so what this baseline showed may change with it.
    ``scope``: the checks, by alias, that the comparison set aside because they fail only as the
    job's scope baseline fails them (the classification's not_criteria of that reason); they are
    named beside the checks the original's own runs left without an oracle, under
    fails_in_scope_baseline."""
    from ..repair_policy import SCOPE_FAILURE
    audited, captured = (coverage or {}).get("outcome"), (baseline or {}).get("verification_status")
    if captured != "ready" and baseline_ready(plan, baseline):
        captured = "ready"  # not ready only for checks of kept code, which judge no author's work
    scoped = sorted(scope or (), key=lambda value: int(value.rsplit("-", 1)[1]))
    if audited == "ready" and captured == "ready" and not problems and not scoped:
        return None
    named, others = _baseline_reasons(plan, baseline or {})
    if scoped:
        named = {**named, SCOPE_FAILURE: _listed(scoped)}
    return {"coverage": audited or "not_audited",
            "baseline": "unusable" if captured == "ready" and problems else captured or "not_captured",
            "issues": sorted({issue["code"] for issue in (coverage or {}).get("issues", [])}),
            **({"baseline_problems": list(problems)} if problems else {}),
            **({"baseline_checks": named} if named else {}), **({"baseline_issues": others} if others else {}),
            **({"stale": stale} if stale else {})}


def obligation_causes(report):
    """Why the obligation ledger of the comparison ``report`` is not complete: the sorted codes of
    what keeps its required capabilities from verified ([] for a complete ledger). ``report`` is
    None when the current code has no comparison.

    - not_compared: no comparison, or one that is no full comparison;
    - comparison_not_passed: the comparison did not pass, for another reason than the capabilities it
      left unverified (capabilities_alone): those are the ledger's own records, whose causes follow;
    - failed: an obligation failed (a check regressed, a capability or what it holds did);
    - no_valid_test: a coverage obligation that says the capability has no valid test (NO_VALID_TEST);
    - no_criterion: a check the original itself failed, ran unstably or could not run here, or an
      issue of the original that blocks a capability without another check (repair_policy.ORIGINAL_ISSUES);
    - no_case_on_original: a check whose run on the original executed no case;
    - for an internal capability of a graph-contract manifest that is verified through the external
      contract, the settled causes of what would show it, where nothing there is a criterion
      (_contract_causes);
    - unverified: any other obligation that is not verified (a check the candidate did not pass, a
      capability blocked by other evidence, a mixed check without its adaptation, ...).

    A capability that holds another counts that one's causes. The settled ones (SETTLED_OBLIGATIONS)
    depend on the original alone, so after the seal no tool of the job changes them (closable)."""
    if report is None or not isinstance(report.get("obligation_ledger"), dict):
        return ["not_compared"]
    found = report["obligation_ledger"]
    if found.get("summary", {}).get("complete") is True:
        return []
    causes = set()
    if report.get("verification_scope", "full") != "full":
        causes.add("not_compared")
    if report.get("status") != "checks_passed" and not capabilities_alone(report):
        causes.add("comparison_not_passed")
    checks = {check.get("name"): check for check in report.get("checks") or [] if isinstance(check, dict)}
    blockers = {item.get("id"): item.get("blockers") or [] for item in report.get("capability_results") or []
                if isinstance(item, dict)}
    records = {item.get("capability"): item for item in found.get("records") or [] if isinstance(item, dict)}
    known = {}

    def of(record):
        """The causes of one record that is not verified."""
        identity = record.get("capability")
        if identity in known:
            return known[identity]
        known[identity] = {"unverified"}  # what a record that names itself again counts
        own = {"failed"} if record.get("status") == "failed" else set()
        for item in record.get("obligations") or []:
            status, kind = item.get("status"), item.get("kind")
            if status in ("verified", "retired"):
                continue
            if status == "failed":
                own.add("failed")
            elif kind == "coverage" and item.get("reason") in NO_VALID_TEST:
                own.add("no_valid_test")
            elif kind == "coverage" and item.get("reason") == "blocking_evidence":
                own.add("no_criterion" if _original_blockers(blockers.get(identity), checks) else "unverified")
            elif kind == "declared_check":
                own.add(_settled_check(checks.get(item.get("check"))) or "unverified")
            elif kind == "retained_child" and item.get("capability") in records:
                own |= of(records[item["capability"]])
            elif kind == "external_contract":
                own |= _contract_causes(report, identity, checks) or {"unverified"}
            else:
                own.add("unverified")
        known[identity] = own or {"unverified"}
        return known[identity]
    for record in records.values():
        if record.get("required") and record.get("status") != "verified":
            causes |= of(record)
    return sorted(causes or {"unverified"})


def capabilities_alone(report):
    """Whether the full comparison ``report`` is unverified for nothing but the capabilities it left
    unverified: no check regressed (its status would be regressed), it compared checks, none of its
    issues is anything but a fact about the original (repair_policy.ORIGINAL_ISSUES: any other issue
    leaves a comparison unverified by itself, capability_verification's status), and a capability
    result is unverified. Why those capabilities are unverified is what the obligation ledger
    records, so the comparison's status then adds no cause to the ledger's (obligation_causes).

    It says nothing of the checks: one that gave no verdict leaves its capability unverified too,
    and the ledger then names a cause that is not settled (unverified), so the gap stays closable.

    Before, such a status counted as a cause of its own, comparison_not_passed, which a tool can
    always still close: a job with a selected capability that no check covers ended every full
    comparison unverified with each check passed, and a delivery that requires the best reachable
    status was held back for a gap that no comparison, repair or candidate changes after the seal
    (a tqdm job of 2026-11-18 compared a second time and spent a controller round to find out)."""
    from ..repair_policy import ORIGINAL_ISSUES
    if not isinstance(report, dict) or report.get("status") != "unverified" or not report.get("checks"):
        return False
    if report.get("verification_scope", "full") != "full":
        return False
    if any(not isinstance(issue, dict) or issue.get("code") not in ORIGINAL_ISSUES for issue in report.get("issues") or []):
        return False
    return any(isinstance(item, dict) and item.get("status") == "unverified"
               for item in report.get("capability_results") or [])


def _contract_causes(report, identity, checks):
    """Why the external contract shows nothing of the internal capability ``identity`` of a
    graph-contract manifest whatever a candidate does: the settled causes, or None when a check could
    still show it. Such a capability has no check of its own and holds when every criterion among the
    checks of the capabilities that show its behavior passed, and there is one (capability_verification's
    through_contract, graph_contract.verifiers). Where none of those checks is a criterion, no
    comparison, repair or candidate after the seal gives it one: no_valid_test without a check or with
    pinned checks only, no_criterion for a check the original failed, ran unstably or could not run.
    None where one is a criterion (what left the capability unverified is then something a tool may
    change: that check's verdict, a capability it holds, other evidence), where a mixed check may yet
    be adapted, and where the report does not hold its plan.

    Without this the fix for a capability no check covers stopped at the internal capabilities only it
    reaches: their obligation read unverified, a cause that can always still close."""
    from ..graph_contract import verifiers
    plan = report.get("plan")
    try:
        shown = set(verifiers(plan["capabilities"], set(plan["selection"]["kept"])).get(identity) or ())
        declared = {check["name"]: check for check in plan["manifest"]["checks"]}
    except (KeyError, TypeError, AttributeError):
        return None
    if not shown:
        return None
    causes = set()
    for name, check in checks.items():
        named = declared.get(name)
        if named is None or not set(named.get("capabilities") or ()) & shown or check.get("scope") == "retired":
            continue
        if check.get("scope") != "retained":
            return None
        if named.get("pinned") is True:
            causes.add("no_valid_test")
        elif check.get("criterion") is False:
            causes.add("no_criterion")
        else:
            return None
    return causes or {"no_valid_test"}


def _settled_check(check):
    """Why the compared check ``check`` (a report's ``checks`` item) can verify nothing whatever the
    candidate does, as obligation_causes names it: no_criterion when it is no criterion
    (repair_policy.not_criterion: the original failed it, ran it unstably or could not run it here),
    no_case_on_original when its run on the original executed no case; None otherwise."""
    from ..repair_policy import not_criterion
    if not isinstance(check, dict):
        return None
    if check.get("criterion") is False or not_criterion(check) is not None:
        return "no_criterion"
    cases = (check.get("baseline") or {}).get("cases")
    if isinstance(cases, dict) and type(cases.get("executed")) is int and cases["executed"] == 0:
        return "no_case_on_original"
    return None


def _original_blockers(issues, checks):
    """Whether every issue that blocks a capability (``issues``, its capability result's blockers) is a
    fact about the original alone: an issue of repair_policy.ORIGINAL_ISSUES whose every check is no
    criterion (_settled_check). Not without an issue, and not for a check that gave no verdict there."""
    from ..repair_policy import ORIGINAL_ISSUES
    if not issues:
        return False
    for issue in issues:
        named = issue.get("checks") or ([issue["check"]] if issue.get("check") else [])
        if (issue.get("code") not in ORIGINAL_ISSUES or not named
                or any(_settled_check(checks.get(name)) != "no_criterion" for name in named)):
            return False
    return True


def seal_caps(config, plan, *, coverage, baseline, problems, original):
    """The caps of a controller job's delivery status that are certain when its contract is sealed
    (controller-tools-design 7.1): each a gap of the delivery acceptance report that closable says no
    tool can close, judged on the best a candidate can show (every check that can pass passing, every
    measurement made), with its reason and the aliases, capabilities or counts it is about. A cap
    keeps the delivery at completed_with_gaps at best. ``plan`` is the sealed plan, ``coverage`` its
    coverage observation (coverage_observation), ``baseline`` the sealed original baseline with what
    makes it no usable oracle (``problems``, checks by alias) and ``original`` the record of the
    original checks the conversion left out (original_checks.load).

    The sources: no installation check configured; owner delivery checks and installation steps
    their owner excluded because they cannot be executed here, where the job knows it (_excluded_here);
    an original baseline that is no usable oracle (the selected leaves without a valid test under
    strict validation, no stable output) or that the original's own failures, instability and
    exclusions leave unverified (CAPPED), and a coverage audit that is not ready; selected
    capabilities that no check covers, which leave every full comparison unverified; capabilities whose
    obligations nothing verifies after the seal (selected leaves still without a valid test, checks
    that are no criterion or ran no case on the original: SETTLED_OBLIGATIONS); original tests the
    conversion left out that are still unverified; and, in a job that judges performance, a sealed
    performance contract no comparison can measure against (_unmeasurable: it has no criterion, the
    job froze none, or it cannot be read). A gap whose closable a capture of the original, a
    measurement or a repair could still change makes no cap, so a cap is never listed early.

    Kept code is no cap (kept_code: the capabilities whose files are all the original's, which no
    author writes): what stays unverified of it is no gap of a delivery, so a seal that listed it
    told the controller and the run page, every round, of a gap the delivery then did not have.
    A selected capability without a valid test, one no check covers, and a check the original
    failed, ran unstably or could not run here are left out where they are kept code's alone."""
    from ..check_executor import EXCLUDED
    found, carried, judged = [], kept_code(plan), _of_kept_code(plan)

    def cap(gap, detail, reason, **about):
        if not closable(config, gap, detail, sealed=True):
            found.append({"gap": gap, "reason": reason, **about})
    if not config.get("installation_checks"):
        cap("installation_not_passed", {"status": "not_configured"}, "not_configured")
    else:
        steps = _excluded_here(config, "installation")
        if steps:
            cap("installation_not_passed", {"status": "not_run", "not_run": steps, "reason": EXCLUDED}, EXCLUDED,
                steps=_listed(steps))
    checks = _excluded_here(config, "delivery")
    if checks:
        cap("owner_delivery_checks_not_passed", {"failed_checks": [], "not_run": checks, "excluded": checks},
            EXCLUDED, checks=_listed(checks))
    detail = _coverage_detail(plan, coverage, baseline, problems, None)
    if detail is not None and not closable(config, "original_coverage_incomplete", detail, sealed=True):
        gap = "original_coverage_incomplete"
        if detail["coverage"] != "ready":
            found.append({"gap": gap, "reason": "coverage_incomplete", "issues": detail["issues"]})
        if problems:
            # Each problem's text bounded (a leaf list may be long; the context shows the caps every round).
            found.append({"gap": gap, "reason": "baseline_unusable",
                          "problems": [problem if len(problem) <= 500 else problem[:500] + " ..." for problem in problems]})
        found += [{"gap": gap, "reason": why, "checks": ids}
                  for why, ids in ((why, [alias for alias in ids if alias not in judged])
                                   for why, ids in (detail.get("baseline_checks") or {}).items() if why in CAPPED) if ids]
    # A selected capability that no check covers is unverified in every comparison (the plan's unverified
    # capabilities, capability_verification), so every full comparison of this contract is. Not one whose
    # check also covers a capability left out (needs_adaptation): its ledger reason is the mixed check, which
    # is no settled cause, so that gap stays closable and is no cap.
    mixed = {capability for check in plan["checks"].get("needs_adaptation", []) for capability in check["capabilities"]}
    uncovered = sorted(set(plan.get("unverified_capabilities") or []) & set(plan["selection"]["kept"]) - mixed - carried)
    if uncovered:
        cap(COMPARISON, {"reason": "unverified", "causes": ["no_valid_test"]}, "no_valid_test",
            capabilities=_listed(uncovered))
    for reason, capabilities in _settled_capabilities(plan, baseline).items():
        capabilities = [name for name in capabilities if name not in carried]
        if capabilities:
            cap("behavior_obligations_incomplete", {"causes": [reason]}, reason, capabilities=_listed(capabilities))
    left = (original or {}).get("summary", {})
    if left.get("unverified"):
        cap(original_checks.GAP, dict(left), "original_tests_unverified", tests=left["unverified"],
            checks=left.get("checks"))
    unmeasured = _unmeasurable(config)
    if unmeasured is not None:
        # The gap as a delivery would report it after the comparison every candidate gets: its status
        # (no_criteria), or why nothing is measured (no_contract, design_not_run, contract_not_readable). None
        # where every claim of the contract is one nothing was to be measured of, or one the job has no way
        # to measure as its plan showed before it was submitted (performance_evidence.gap).
        name = performance_evidence.gap(config, unmeasured)
        if name is not None:
            detail = performance_evidence.gap_detail(config, unmeasured)
            cap(name, detail, detail.get("reason") or detail["status"])
    return found


def _unmeasurable(config):
    """The record every performance comparison of a job gives once its contract is sealed without
    measuring anything (performance.compare's and compare_performance's own): the contract has no
    criterion (``no_criteria``), the job froze none (not evaluated: ``no_contract``), the design of
    its benchmark files did not run to its end (``design_not_run``: performance.unusable) or the file
    is no contract (``contract_not_readable``). None for a job that does not judge performance, for a
    contract with a criterion (its comparisons measure, and a repair may still close the gap) and
    where the file cannot be looked at now (nothing is certain then). The criteria are counted as
    the contract's summary counts them, which is what every round's context shows
    (job.performance.criteria). No tool changes the contract after the seal: the design that writes
    it runs before the seal alone."""
    if not performance.measures(config):
        # Also where the project declares no performance (nothing was to be measured, and that is no gap) and
        # in the draft job of a pair, which measures nothing: its main job seals the contract.
        return None
    try:
        contract = performance.contract(config["job_dir"])
    except ValueError:
        return performance.not_evaluated("contract_not_readable")
    except OSError:
        return None
    if performance.unusable(contract):
        return performance.not_evaluated(performance.unusable(contract))
    if performance_evidence.controller_context(config, {}, contract)["criteria"]:
        return None
    return {"schema_version": 1, "operation": "performance_comparison", "status": "no_criteria"}


def _settled_capabilities(plan, baseline):
    """The selected capabilities whose obligations no comparison after the seal verifies, by the
    settled cause (SETTLED_OBLIGATIONS) the ledger will give them, from the plan and the original
    baseline alone: no_valid_test for the capabilities no check covers (the plan's unverified
    capabilities) and the selected leaves without a valid test whose every assessed knockout the
    checks survived (obligations.build_obligation_ledger's untested leaves); no_criterion and
    no_case_on_original for the capabilities of the retained checks the original failed, ran
    unstably or could not run here (CAPPED), or ran without executing a case."""
    from ..leaf_test_validity import knockout_evidence
    kept = set(plan["selection"]["kept"])
    declared = plan["manifest"]["checks"]
    untested = set(plan.get("unverified_capabilities") or []) & kept
    validity, coverage = baseline.get("validity"), baseline.get("leaf_coverage") or {}
    if isinstance(validity, dict) and isinstance(validity.get("matrix"), dict):
        measured = knockout_evidence(validity)
        for leaf in coverage.get("missing") or []:
            shown = {measured.get(check["name"], {}).get(leaf) for check in declared if leaf in check["capabilities"]}
            if shown - {None} == {"refuted"}:
                untested.add(leaf)
    named, _ = _baseline_reasons(plan, baseline)
    aliases = {alias: check for alias, check in zip(_check_aliases(plan).values(), declared)}
    capped = {aliases[alias]["name"] for why, ids in named.items() if why in CAPPED
              for alias in ids if alias in aliases}
    retained = {check["name"] for check in plan["checks"].get("retained", [])}
    idle = {result.get("name") for result in baseline.get("checks") or [] if isinstance(result, dict)
            and result.get("name") in retained and isinstance(result.get("cases"), dict)
            and result["cases"].get("executed") == 0}

    def of(names):
        return sorted({capability for check in declared if check["name"] in names
                       for capability in check["capabilities"] or kept if capability in kept})
    found = {"no_valid_test": sorted(untested), "no_criterion": of(capped), "no_case_on_original": of(idle - capped)}
    return {reason: capabilities for reason, capabilities in found.items() if capabilities}


def pinned_docstring_examples(baseline):
    """How many cases of the original's retained checks are doctests of production docstrings
    (docstring_examples), from the original baseline's record: {"cases", "checks"}, or None without
    one (or a record that cannot be read)."""
    try:
        results = ex.checks_api._load_baseline(Path(baseline["original_baseline_path"])).get("results", [])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    pinned = [len(result["docstring_examples"]) for result in results
              if isinstance(result, dict) and isinstance(result.get("docstring_examples"), dict)
              and result["docstring_examples"]]
    return {"cases": sum(pinned), "checks": len(pinned)} if pinned else None


def _excluded_here(config, kind):
    """The aliases of the owner's checks of ``kind`` ("delivery", "installation") that no run of this
    job runs because their owner excluded them as unrunnable here (check_executor.excluded: the job's
    exclude_unrunnable_checks and the GPUs a check declares, where it runs on this machine): an
    installation step always runs on this machine, a delivery check where the job's checks run
    (check_executor.STATE, as the job settled it). [] where none is, and where the job has not
    settled where its checks run (nothing is known then)."""
    from .. import check_executor
    if not config.get("exclude_unrunnable_checks"):
        return []
    declarations, prefix = memory._declarations({}, config, "installation" if kind == "installation" else "checks")
    found = [prefix + str(index) for index, check in enumerate(declarations, 1)
             if isinstance(check, dict) and check.get("gpus")]
    if not found or kind == "installation":
        return found
    import os
    try:
        settled = ex._read(Path(config["job_dir"]) / check_executor.STATE).get("kind")
    except (OSError, ValueError, KeyError, AttributeError):
        return []
    here = settled == "local" or os.environ.get(check_executor.ENVIRONMENT) == "local"
    return found if here else []


def closable(config, name, detail, *, sealed=True):
    """Whether a tool of the job can still close the gap ``name`` (``detail``: its entry of the
    report) before a delivery: a comparison, a repair or another candidate (with other content), a
    selection, the owner's installation checks, another capture of the
    original's baseline or an update of a recorded question (unresolved_unknowns closes when each
    blocked question is recorded as resolved or dropped, so it is always closable). Where it is
    uncertain the gap is closable, so a delivery that requires the best reachable status is held
    back, never made early. Not closable:

    - a gap that carries ``behavior_repairs`` (set by evaluate_acceptance from repairs_spent): the
      owner's limit on behavior and delivery repairs is reached and the job has nothing better
      than the candidate it holds (repairs_spent says when). No repair call is left then for the
      full comparison that failed (current_full_behavior_comparison_missing_or_failed), and what
      only waits for that comparison to pass stays with it: the retained checks and the
      obligations, and performance_not_measured where nothing was measured because behavior is
      not accepted. A delivery that requires the best reachable status is then made, as
      delivered_with_failures, with the failed checks listed. The owner's delivery checks and the
      installation are not written off this way: a check or a step that did not pass may have
      been inconclusive (it timed out, could not start), and another run of it, which is no
      repair, can still close its gap;
    - unstable_observations in a job nobody attends (manage.attended): only its owner can declare
      such a check unstable, and no repair is asked of a verdict that changes on unchanged code;
    - owner_delivery_checks_not_passed when every owner check that did not pass is one its owner
      excluded because it cannot be executed here (``excluded``: no run here runs it) or one whose
      batch got no GPU (``no_gpu``: the scheduler gave none, which no tool of the job changes; the
      job delivers with the gap, and does not send the batch again and again);
    - installation_not_passed when the owner configured no installation check (only an
      authorization adds one), or when every step passed but those its owner so excluded (not_run);
    - the original checks' tests once the contract is sealed (nothing verifies them later);
    - behavior_obligations_incomplete once the contract is sealed when every cause it names
      (``causes``, obligation_causes) is settled (SETTLED_OBLIGATIONS: a capability without a valid
      test, a check that is no criterion or ran no case on the original; the owner's decision 33).
      A failed obligation, one no comparison has shown yet or any other unverified one can still
      close;
    - current_full_behavior_comparison_missing_or_failed once the contract is sealed when the full
      comparison of the current code is unverified for nothing but capabilities it left unverified
      (``causes``, set only then: capabilities_alone) and every such cause is settled, as above: no
      comparison, repair or candidate after the seal gives a capability without a check one. A
      comparison that is missing, targeted, diagnostic, regressed, failed or unverified for anything
      else can still close;
    - original_coverage_incomplete once the contract is sealed, unless capturing the baseline again
      can change what it names: when that baseline is stale (``stale``: captured under another
      contract or before the original was prepared again), when a check of the original gave no
      verdict (a reason outside CAPPED) or the baseline has issues of another kind (``baseline_issues``),
      or when nothing names why it is not ready. The coverage audit is static, a selected leaf left
      without a valid test gets none after the seal (test design is refused then) and a check the
      original failed, ran unstably or its owner excluded (CAPPED) shows the same on the original
      observed again: none of these closes;
    - performance_not_preserved (a job that judges performance) when the comparison failed and the
      owner allows no further performance repair (``repairs``: the job then goes on as one without
      performance acceptance and delivers with the gap);
    - performance_not_measured once the contract is sealed when the
      frozen contract has no criterion (no_criteria) or the record says that nothing can be measured
      at all (no contract, a contract that cannot be read). So, once sealed, for a record of the
      command claims alone (``behavior``, performance_evidence.UNVERIFIED): it is information about
      code whose behavior has gaps, no performance repair exists for such a candidate and the
      record is not made again (verify.observe_performance), so it holds no delivery back by
      itself; what can still close is the behavior, which its own gaps say. A failed comparison
      with a repair left, an inconclusive one (it is made again) and one that only waited for the
      candidate's other evidence, or was never asked for, can still close. Both gaps of
      performance are read by this one rule: which of them a delivery has is said by its name."""
    if name in CAPPED_WITH and _spent(detail.get("behavior_repairs")):
        return False
    if name == "unstable_observations":
        from .manage import attended
        return attended(config)
    if name == "carried_joins_broken":
        # The mainline's calls for it come before any decision (advice._joins_call): at a delivery none is left.
        return False
    if name == "owner_delivery_checks_not_passed":
        excluded = set(detail.get("excluded") or ()) | set(detail.get("no_gpu") or ())
        return not (excluded and not detail.get("failed_checks") and set(detail.get("not_run") or ()) <= excluded)
    if name == "installation_not_passed":
        return bool(config.get("installation_checks")) and detail.get("status") != "not_run"
    if name == original_checks.GAP:
        return not sealed
    if name == "behavior_obligations_incomplete":
        causes = set(detail.get("causes") or ())
        return not (sealed and causes and causes <= SETTLED_OBLIGATIONS)
    if name == COMPARISON:
        causes = set(detail.get("causes") or ())
        return not (sealed and detail.get("reason") == "unverified" and not detail.get("failed")
                    and causes and causes <= SETTLED_OBLIGATIONS)
    if name == "original_coverage_incomplete":
        if not sealed or detail.get("stale"):
            return True
        if detail.get("baseline") in ("ready", "unusable"):  # captured ready: what is left is the audit's or the oracle's
            return False
        named = detail.get("baseline_checks") or {}
        return not named or bool(set(named) - CAPPED) or bool(detail.get("baseline_issues"))
    if name in performance_evidence.GAPS:
        status = detail.get("status")
        if detail.get("behavior") == performance_evidence.UNVERIFIED:
            return not sealed
        if status == "failed":
            spent = detail.get("repairs") or {}
            return spent.get("used", 0) < spent.get("max", 0)
        if status == "no_criteria":
            return not sealed
        if status == "not_measured":
            return not sealed or detail.get("reason") in (*performance_evidence.NOT_YET, "not_measured")
    return True


def _spent(repairs):
    """Whether a gap's ``behavior_repairs`` ({"used", "max"}; None: not said) says the owner's limit is reached."""
    return bool(repairs) and repairs.get("used", 0) >= repairs.get("max", 0)


def repairs_spent(state):
    """The behavior and delivery repairs a controller job used and its owner allows ({"used", "max"})
    once that limit is reached (repair_policy.behavior_repair_limit against the job's
    repair_attempts) and the job has nothing better than the candidate it holds; None otherwise.
    A failure is not written off while something that needs no repair call can still do better:

    - the mainline has a step before the advice is read (strategies.advice._preliminary: drafts an
      author call left that no save took, a contract to complete or to freeze again). The stop
      on a baseline that is no usable oracle is none: the job's agent may override it and
      deliver with that gap, so such a job is judged like any other;
    - an author's output is not the job's candidate yet (_pending);
    - the repair policy's next action is not deliver: a saved candidate that passed, or the best
      of the repair rounds, is restored first (a stop restores once, then delivers), and missing
      evidence is observed first;
    - other code that the job saved failed fewer items than the code the policy would deliver
      (the advice's candidates): the policy ranks repair rounds alone, so a candidate made
      another way (a delivery repair, a merge) may do better than what it names. Each code
      (candidates with the same files are one) is judged by the newest full comparison of it:
      an earlier, lower count of the same code is a check that changed its verdict, which no
      restore brings back.

    None in a fixed job too, which delivers on its adopted decision and asks nothing of closable,
    and before the contract is sealed."""
    config = state.config
    limit, used = behavior_repair_limit(config), state.progress.get("repair_attempts", 0)
    if limit is None or used < limit or state.checkpoint is None or not ledger.enabled(config):
        return None
    from ..strategies import DONE, Stop, advice
    first = advice._preliminary(state)
    # A delivered job's report stays what its delivery read; a stop its agent may override decides nothing here.
    if first not in (None, DONE) and not (isinstance(first, Stop) and first.overridable):
        return None
    if _pending(state):
        return None
    advised = advice.advise(state)
    if advised["next"]["action"] != "deliver":
        return None
    files = {record["id"]: records.digest(record["archive"]["files"]) for record in ledger.candidates(state)}
    newest = {}  # each code's failing items in the newest full comparison of it (a candidate without a record is its own code)
    for row in advised["candidates"]:
        if row["failures"] is not None and row["scope"] == "full":
            newest[files.get(row["candidate"], row["candidate"])] = row["failures"]
    current = advised["next"]["candidate"]
    mine = newest.get(files.get(current, current))
    if mine is None or any(count < mine for count in newest.values()):
        return None
    return {"used": used, "max": limit}


def _pending(state):
    """Whether an author's output could still become the job's candidate without another repair:

    - drafts in the job's own workspace that no save took, or its author call still running
      (authoring.unsaved);
    - since the job's current candidate was made, in any operation that started (it returned,
      still runs, or ended in a stop, a hold or an error: its line keeps the calls that ended and
      the candidates it saved, and they stay charged): a candidate saved from an implementation
      workspace (save_workspace_candidate, a speculating group's versions), which a restore or a
      merge can still take; a workspace batch, or a group that did not return, in which a call
      of an author (no reviewer's) ended without a refusal and changed files, whose drafts a save
      can still take; and a batch or a group that did not return and whose line does not say
      what its authors left (its calls or requests), unless it asked for reviewers alone.

    Output from before the current candidate was passed over when that one was made, a reviewer
    writes no code, and a call that was refused or changed nothing left nothing to adopt: none
    of these holds a delivery."""
    from ..strategies.advice import UNCOUNTED
    from .authoring import unsaved
    if unsaved(state) is not None:
        return True
    current = ledger.candidate(state)
    made = max((item["seq"] for item in ledger.index(state.history)
                if item["kind"] == "candidate" and item["id"] == current), default=0)
    for op in state.history:
        if op["seq"] <= made or op["status"] in UNCOUNTED:
            continue
        saved = any(item["kind"] == "candidate" and item["id"] != current for item in op.get("artifacts") or [])
        returned, result = op["status"] == "ok", op.get("result") or {}
        if op["tool"] in ("run_workspace_agents", "run_parallel_agents"):
            batch = op["tool"] == "run_workspace_agents"
            # What each author left: a batch's line keeps its calls, a group's that did not return its requests
            # (one that returned is judged by the versions it saved).
            calls = result.get("calls") if batch else None if returned else result.get("requests")
            asked = (op.get("params") or {}).get("requests") or [{}]
            if (not batch and saved) or any(
                    call.get("mode") != "review" and call.get("status") != "rejected"
                    and any((call.get("changes") or {}).values()) for call in calls or []):
                return True
            if calls is None and not returned and not all(item.get("role") == "reviewer" for item in asked):
                return True
        elif op["tool"] == "save_workspace_candidate" and saved:
            return True
    return False


def evaluate_acceptance(config, plan, profile="delivery", *, binding, verification, checks, installation,
                        coverage, baseline, selected, unstable, diagnostic=False, baseline_problems=(),
                        original=None, performance=None, performance_repairs=0, sealed=True,
                        baseline_stale=None, unknowns=(), repairs=None, preparation=None, joins=None):
    """The gaps between the evidence bound to the current candidate and acceptance (see the module
    docstring): {"outcome": "passed" or "incomplete", "profile", "gaps", "failed", "details", ...}.

    ``plan`` carries the original requirements. ``binding`` is the current one; ``verification``,
    ``checks`` and ``installation`` are the newest records of the code it names
    (bound_evidence; None: not observed on this code); ``coverage`` is audit_coverage's observation, ``baseline`` the
    original baseline's result (the one the comparison used) and ``baseline_problems`` why it is no
    usable oracle (freeze.baseline_problems), ``selected`` the selected candidate's id and
    ``unstable`` unstable_observations for the binding. ``diagnostic``: the contract in force is a
    proper selection of ``plan``'s checks, so no comparison is acceptance. ``original`` is the job's
    record of the original checks its conversion left out (original_checks.load), None without one.
    ``performance`` is the newest performance comparison of the code the binding names (None: none, as
    in every job that does not judge performance) and ``performance_repairs`` how many performance
    repairs the job spent; only a job with performance acceptance on reads them.
    ``sealed`` and ``baseline_stale`` (whether the contract is sealed, and why ``baseline`` is not
    the one a capture would keep now: the
    gap original_coverage_incomplete says it as ``stale``) decide which gaps are still closable
    (closable). ``unknowns`` are the questions the job's agent recorded as blocked and has not settled
    (manage.held: each with its id and capabilities). ``repairs`` is repairs_spent's: None, or the
    behavior and delivery repairs used and allowed ({"used", "max"}) once the owner's limit on them is
    reached and the job has nothing better than this candidate. Then the gap of a full comparison
    that failed, and those that only wait for that comparison to pass, say so (``behavior_repairs``)
    and are not closable (closable). No gap carries the key otherwise. ``preparation``: what the
    newest preparation of the candidate's worktree says where it did not pass
    (freeze.preparation_failed's counts), else None. ``joins``: what the static check of names
    between the kept files and the candidate's rewritten code says where a name is missing
    (job_tools.joins.gap's detail), else None."""
    if profile not in PROFILES:
        raise ValueError("An acceptance profile is behavior or delivery")
    report, gaps, spent = verification or {}, {}, repairs or None

    def gap(name, failed=False, **detail):
        gaps[name] = {"failed": bool(failed), **detail}

    classified = classify_verification_failures(plan, report)
    issues = sorted({issue.get("code") for issue in report.get("issues", []) if isinstance(issue.get("code"), str)})
    full = report.get("verification_scope", "full") == "full"
    if (verification is None or classified["unsafe"] or classified["failed_checks"] or not full or diagnostic
            or report.get("status") != "checks_passed"):
        reason = ("not_compared" if verification is None else "frozen_evidence_changed" if classified["unsafe"]
                  else "targeted" if not full else "diagnostic" if diagnostic else report.get("status"))
        failed = bool(classified["unsafe"] or classified["failed_checks"] or classified["candidate_defects"]
                      or ex.UNSAFE_ISSUES & set(issues))
        gap(COMPARISON, failed, reason=reason,
            failed_checks=_listed([check["id"] for check in classified["failed_checks"]]),
            failed_capabilities=classified["failed_capabilities"], issues=issues,
            # A comparison that is unverified for its unverified capabilities alone: why they are (closable).
            **({"causes": obligation_causes(report)} if reason == "unverified" and capabilities_alone(report) else {}))
    # The criteria: what the original failed or ran unstably is listed apart (not_criteria), no gap of
    # this kind. It leaves the original baseline unverified: delivery's original_coverage_incomplete names it.
    retained = criteria(plan, report, classified)
    if classified["unverified_checks"] or not retained or not all(passed for _, passed in retained):
        alias, reasons = _check_aliases(plan), {}
        for item in classified["unverified_checks"]:
            reasons.setdefault(item["reason"], []).append(item["id"])
        # A check the candidate left inconclusive by timing out is one of its failures (ex._unresolved_failures).
        gap(RETAINED, "verification_timed_out" in reasons,
            not_passed=_listed([alias.get(item.get("name")) for item, passed in retained if not passed]),
            unverified={reason: _listed(ids) for reason, ids in reasons.items()})
    owner = _verdicts(plan, config, "checks", checks)
    if not all(owner.values()):
        # Of those not run, the ones their owner excluded as unrunnable here (no run here runs them: see closable).
        excluded = _excluded(plan, config, "checks", checks)
        starved = _no_gpu(plan, config, "checks", checks)  # their batch got no GPU: not run, and no failure
        gap("owner_delivery_checks_not_passed", False in owner.values(),
            failed_checks=_listed([alias for alias, passed in owner.items() if passed is False]),
            not_run=_listed([alias for alias, passed in owner.items() if passed is None]),
            **({"excluded": _listed(excluded)} if excluded else {}),
            **({"no_gpu": _listed(starved)} if starved else {}))
    installed = (installation.get("status") if installation is not None
                 else None if config.get("installation_checks") else "not_configured")
    # not_run: every step passed but those the owner excluded because they cannot be executed here
    # (workflow.check_installation). That is no failure and does not refuse behavior, as the owner's
    # delivery checks so excluded do not; delivery lists those steps as not run, with the reason.
    refused = installed not in {"passed", "not_configured", "not_run"}
    # Plugin's predicate has the last word: whatever else it refuses is at least no accepted comparison.
    if not gaps and not refused and not stages.checks_accepted(plan, report, True, {"status": installed}):
        gap(COMPARISON, reason="not_accepted", failed_checks=[], failed_capabilities=[], issues=issues)
    if refused or profile == "delivery" and installed != "passed":  # delivery needs a real installation
        from ..check_executor import EXCLUDED
        steps = _verdicts(plan, config, "installation", installation)
        gap("installation_not_passed", installation is not None and refused, status=installed or "not_observed",
            failed_checks=[alias for alias, passed in steps.items() if passed is False],
            **({"not_run": [alias for alias, passed in steps.items() if passed is None], "reason": EXCLUDED}
               if installed == "not_run" else {}))
    # A verdict that changes on unchanged code is a gap no author call can close. The checks the
    # owner declared unstable are listed (known_unstable) and do not make that gap.
    declared = [item for item in unstable or [] if item.get("known_unstable")]
    unstable = [item for item in unstable or [] if not item.get("known_unstable")]
    if unstable:
        gap("unstable_observations", checks=unstable)
    if profile == "delivery":
        # The owner's preparation recipes did not pass beside this candidate: whatever was observed of it was
        # observed without what they leave. Said, and no failure: no check judged the candidate by it.
        if preparation:
            gap("candidate_preparation_not_passed", **preparation)
        # A kept file imports a name the candidate's rewritten code does not provide: read from the source,
        # observed by no check, so said and no failure.
        if joins:
            gap("carried_joins_broken", **joins)
        # The checks this comparison set aside as the scope's (repair_policy.SCOPE_FAILURE) are named with the
        # checks the original's own runs left without an oracle: a gap of the scope, never a failure.
        from ..repair_policy import SCOPE_FAILURE
        detail = _coverage_detail(plan, coverage, baseline, baseline_problems, baseline_stale,
                                  [item["id"] for item in classified["not_criteria"] if item["reason"] == SCOPE_FAILURE])
        if detail is not None:
            gap("original_coverage_incomplete", **detail)
        summary = report.get("obligation_ledger", {}).get("summary", {})
        if summary.get("complete") is not True:
            # Under a diagnostic contract the comparison judged a selection of the checks: what it left
            # unverified the complete contract may verify. Where its status no longer says so as a cause
            # (capabilities_alone), the gap says that the requirements were not compared.
            gap("behavior_obligations_incomplete", capabilities={
                key: summary.get(key) for key in ("retained", "verified", "failed", "partial", "unknown")},
                causes=sorted({*obligation_causes(verification),
                               *(["not_compared"] if diagnostic and capabilities_alone(report) else [])}))
        # Tests that left acceptance with their check and that nothing stands for: missing evidence,
        # never a failure, since no candidate was judged by them. The counts are test functions as written.
        left = (original or {}).get("summary", {})
        if left.get("unverified"):
            gap(original_checks.GAP, **{key: left[key] for key in ("checks", "tests", "public", "unverified",
                                                                   "public_unverified")})
        # The job holds its candidate to the original's performance and the comparison bound to this
        # candidate did not pass: said, and never a failure (performance_evidence).
        # Not where the project declares no performance: nothing was to be held, so nothing is missing.
        missed = performance_evidence.gap(config, performance)
        if missed is not None:
            gap(missed, **performance_evidence.gap_detail(config, performance, performance_repairs))
        if verification is not None and not size_target_allows_delivery(report):
            gap("code_size_not_measured", True, budget_status=report.get("budget_status", "unverified"))
        # Questions the job's agent recorded as blocked and has not settled: by the job's own record
        # something of the selection is not established. No failure: nothing was observed.
        if unknowns:
            gap("unresolved_unknowns", count=len(unknowns), unknowns=_listed([item["id"] for item in unknowns]),
                capabilities=_listed(sorted({name for item in unknowns for name in item.get("capabilities") or ()})))
        if not binding.get("candidate") or selected != binding["candidate"]:
            gap("candidate_not_selected", candidate=binding.get("candidate"), selected=selected)
    # The owner's limit on behavior repairs is reached and the job has nothing better than this candidate
    # (``repairs``): no repair call is left for a full comparison that failed (not one a delivery refuses
    # anyway, which another comparison still closes). It stays, and with it the retained checks and the
    # obligations, which cannot pass while it fails, and a performance comparison that measures nothing
    # before behavior is accepted.
    held = gaps.get(COMPARISON, {})
    if spent and held.get("failed") and held["reason"] not in UNDELIVERABLE:
        unmeasured = gaps.get(performance_evidence.UNMEASURED, {})
        waiting = unmeasured.get("status") == "not_measured" and unmeasured.get("reason") in (
            "behavior_acceptance_pending", "not_measured")
        for name in (COMPARISON, RETAINED, "behavior_obligations_incomplete",
                     *([performance_evidence.UNMEASURED] if waiting else [])):
            if name in gaps:
                gaps[name]["behavior_repairs"] = dict(spent)
    for name, detail in gaps.items():
        detail["closable"] = closable(config, name, detail, sealed=sealed)
    names = [name for name in GAPS if name in gaps]
    return {"outcome": "incomplete" if names else "passed", "profile": profile, "gaps": names,
            "failed": any(gaps[name]["failed"] for name in names), "details": {name: gaps[name] for name in names},
            # Observed unstable, declared unstable by the owner: listed, and no gap.
            **({"known_unstable": declared} if declared else {}),
            # No criteria: the original itself failed them or ran them unstably. Listed, and no gap of
            # their own (for delivery, original_coverage_incomplete names them as what left the baseline unverified).
            **({"not_criteria": [{"check": item["id"], "reason": item["reason"]} for item in classified["not_criteria"]]}
               if classified.get("not_criteria") else {}),
            "binding": binding, "limitations": list(LIMITATIONS)}


def summary(config, report, *, delivering=None):
    """A delivery acceptance report (evaluate_acceptance's) as a controller's context carries it every
    round, short: each gap in the report's order with failed, closable and its detail without long
    text (an unstable check by alias alone, a baseline problem's text cut as capture_baseline cuts
    it); the status a delivery would give now (``status``: delivery's, blocked with its ``reason``
    when nothing can be delivered) and whether one that requires the best reachable status would be
    made now (``best_reachable``: deliverable and no gap a tool can still close; a failure is one
    a tool can still close until the owner's limit on repairs is reached, see closable), both
    judged on ``delivering``, the report the delivery itself would read (a controller job's delivery
    selects the current candidate when none is: the report without candidate_not_selected then;
    ``report`` by default); the checks that are no criterion (``not_criteria``) and those the owner
    declared unstable (``known_unstable``), each by alias with why, at most LISTED of each, so that a
    controller, which has no evaluate_acceptance, still sees why a gap is there or is not (decision
    47). Ids, counts, reason codes and the baseline problems' texts only, as the report gives them."""
    delivering = report if delivering is None else delivering
    decided = delivery(config, delivering)
    gaps = []
    for name in report["gaps"]:
        detail = report["details"][name]
        brief = {key: value for key, value in detail.items() if key not in ("failed", "closable", "baseline_problems")}
        if name == "unstable_observations":
            brief["checks"] = [item.get("id") for item in detail.get("checks") or []][:LISTED]
        if detail.get("baseline_problems"):
            brief["baseline_problems"] = _bounded(detail["baseline_problems"])
        gaps.append({"gap": name, "failed": detail["failed"], "closable": detail["closable"], **brief})
    blocked = decided["outcome"] == "blocked"
    open_gaps = [delivering["details"][name] for name in delivering["gaps"]]
    listed = {"not_criteria": [{"check": item["check"], "reason": item["reason"]}
                               for item in report.get("not_criteria") or []][:LISTED],
              "known_unstable": [{"check": item.get("id"), "reason": DECLARED_UNSTABLE}
                                 for item in report.get("known_unstable") or []][:LISTED]}
    return {"status": decided["outcome"], **({"reason": decided["reason"]} if blocked else {}),
            "best_reachable": not blocked and not any(item["closable"] for item in open_gaps),
            "gaps": gaps, **{key: value for key, value in listed.items() if value}}


# Why a check the summary lists under known_unstable is no gap: its owner declared it unstable (known_unstable).
DECLARED_UNSTABLE = "owner_declared_unstable"


def _bounded(problems):
    """Problem texts as capture_baseline names them: each cut at freeze.PROBLEM_TEXT characters."""
    return [problem if len(problem) <= freeze.PROBLEM_TEXT else problem[:freeze.PROBLEM_TEXT] + " ..."
            for problem in problems]


def frozen_inputs_changed(report):
    """Whether the comparison ``report`` saw frozen inputs change (repair_policy's ``unsafe``, which
    no plan changes): nothing it observed is evidence, and evaluate_acceptance gives its comparison
    gap that reason before any other, a diagnostic contract's included."""
    return bool(classify_verification_failures({}, report)["unsafe"])


def delivery(config, acceptance):
    """What deliver does with the current candidate, from its delivery acceptance report alone.

    Nothing is delivered ("blocked", so a report is never made up) without a candidate, without
    a full comparison of its code (none; in a fixed job also a screen as the newest one), under a
    diagnostic contract, or when that comparison saw frozen inputs change, which makes nothing it
    observed evidence. Otherwise the status is
    "succeeded" when acceptance passed, "delivered_with_failures" when the evidence shows the
    candidate failing (never "failed", which says a job did not finish) and "completed_with_gaps"
    when evidence is only missing or, in a job that judges performance, the candidate did not hold
    the original's. ``publication`` is "push" only for a succeeded delivery to the
    remote the owner authorized, and never for a fork; else it is "not_requested" or why the
    owner's remote gets nothing."""
    if acceptance["profile"] != "delivery":
        raise ValueError("Delivery is decided by the delivery profile")
    details = acceptance["details"]
    refusal = ("No candidate to deliver: save one and compare it first" if not acceptance["binding"].get("candidate")
               else UNDELIVERABLE.get(details.get(COMPARISON, {}).get("reason")))
    if refusal:
        return {"outcome": "blocked", "reason": refusal, "acceptance": acceptance}
    status = ("succeeded" if acceptance["outcome"] == "passed" else "delivered_with_failures" if acceptance["failed"]
              else "completed_with_gaps")
    if config.get("fork_of") or not config.get("publish_remote"):
        publication = "not_requested"
    elif status == "succeeded":
        publication = "push"
    else:
        publication = ("blocked_unresolved_failures" if acceptance["failed"]
                       else "blocked_performance" if set(performance_evidence.GAPS) & set(details)
                       else "blocked_missing_installation"
                       if details.get("installation_not_passed", {}).get("status") == "not_configured"
                       else "blocked_verification_gaps")
    return {"outcome": status, "publication": publication, "acceptance": acceptance}


def bound_evidence(ctx):
    """What acceptance reads in the job's current state, as (the plan, evaluate_acceptance's keyword
    arguments); see bound_artifacts."""
    plan, evidence, _ = bound_artifacts(ctx)
    return plan, evidence


def bound_artifacts(ctx):
    """What acceptance reads in the job's current state, as (the plan, evaluate_acceptance's keyword
    arguments, the index entry of each kind's record: None for a kind not observed): the newest
    verification, checks and installation records of the current code (ledger.current:
    in a controller job also one observed on another candidate with the same content and binding,
    and only a full comparison and a run of every owner delivery check), the selected candidate of
    the state head, the original's coverage and baseline, the unstable observations of the current
    code, the questions the job's agent recorded as blocked and has not settled (manage.held), what
    the newest preparation of the candidate's worktree says where it failed, and
    what decides which gaps can still be closed (closable: whether the contract is sealed and,
    in a controller job after the seal, why that baseline is not the one a capture would keep now
    (freeze.stale)).

    The plan is the requirements' (job_tools.contract), read and never stored (_requirements):
    acceptance is judged against what the job must deliver, whatever the contract in force
    selects, and evaluate_acceptance, a query, writes nothing. The coverage is the readiness audit of
    those requirements (made when the job created its workspace, again for an owner's new
    requirements). The baseline is the one the bound comparison was made with (its result names
    the baseline artifact), else the one the contract was sealed with, with what makes it no
    usable oracle (checks by alias, as seal_contract reports them)."""
    from . import contract, joins
    from .manage import held
    state = ctx.state
    current, _ = freeze._contract(state)
    run = ledger.head(state.progress)
    plan = _requirements(ctx, current)
    binding = ledger.binding(state)
    evidence = {kind: ledger.current(state, kind) for kind in EVIDENCE}
    compared = evidence["verification"][0]
    used = next((op.get("result", {}).get("baseline") for op in state.history
                 if compared is not None and op["seq"] == compared["seq"]), None)
    sealed = ctx.job_dir / "baseline-result.json"
    baseline = (ledger.get(ctx.job_dir, state.history, used) if used
                else ex._read(sealed) if sealed.is_file() else None)
    # Only a controller job captures its original baseline again after the seal (the shared layout's is final).
    stale = (freeze.stale(state, baseline) if baseline is not None and state.checkpoint is not None
             and ledger.enabled(ctx.config) else None)
    return plan, dict(binding=binding, **{kind: found[1] for kind, found in evidence.items()},
                      coverage=coverage_observation(plan, ctx.read("execution-readiness.json")),
                      baseline=baseline, selected=(run["selected"] or {}).get("id"),
                      unstable=unstable_observations(ctx.config, plan, state.history, binding),
                      diagnostic=not contract.whole(current), original=original_checks.load(ctx.job_dir, plan),
                      baseline_problems=freeze.baseline_problems(ctx.config, baseline, _check_aliases(plan))
                      if baseline is not None else [], sealed=state.checkpoint is not None,
                      baseline_stale=stale, unknowns=held(state),
                      repairs=repairs_spent(state), preparation=freeze.preparation_failed(state),
                      joins=joins.gap(state),
                      # Only a job that judges performance says how many of its repairs it spent.
                      **({"performance_repairs": state.progress.get("performance_repair_attempts", 0)}
                         if performance_enabled(ctx.config) else {})), \
        {kind: found[0] for kind, found in evidence.items()}


def _requirements(ctx, current):
    """The plan of the contract that carries the job's requirements (contract.requirements_plan;
    ``current``: the record of the contract in force, freeze._contract), read and never stored, so
    that a query writes nothing. Before the first seal, and while the owner's reviewed contract is
    in force (a change of contract stores its plan, contract.adopt_initial), it is plan.json as the
    checkpoint sealed it."""
    from . import contract
    state = ctx.state
    if state.checkpoint is None:  # no contract changes before the first seal: plan.json is the reviewed one
        return ctx.read("plan.json")
    run = ledger.head(state.progress)
    if contract.plan_path(ctx.job_dir, run["requirements_contract"]).is_file() or run["contract"] != contract.INITIAL:
        return contract.requirements_plan(ctx.job_dir, run["requirements_contract"], current)
    sealed = ctx.job_dir / "plan.json"
    if state.checkpoint["frozen_hashes"].get(str(sealed)) != ex._sha256(sealed):
        raise ex.CheckpointInvalid("The job's plan is not the plan its checkpoint sealed")
    return ex._read(sealed)


def _prepared(state):
    return None if (state.job_dir / "plan.json").is_file() else "Create the job's workspace first (create_workspace)"


@tool("audit_coverage", "verify", "Read the coverage audit of the original requirements: the selected leaves the "
      "usable checks cover, each leaf's checks by alias and what is missing. Static: nothing is executed, and "
      "incomplete coverage is a result, not a refusal.",
      requires=_prepared, effects="read_state", neutral=True)
def audit(ctx):
    # The audit is of the requirements (made with the workspace, again for an owner's new requirements), so
    # its checks are named by the aliases of their plan, whatever the contract in force selects.
    return coverage_observation(_requirements(ctx, freeze._contract(ctx.state)[0]), ctx.read("execution-readiness.json"))


@tool("measure_code", "verify", "Measure the source and configuration tokens of the worktree's code against the "
      "original and the size target, and inspect its structure, from its files alone (no check runs). The "
      "complete measurement is saved as an artifact; the result has totals and counts.",
      requires=_prepared, effects="write_evidence", neutral=True)
def measure(ctx):
    record, observation = measure_code(ctx.read("plan.json"), ctx.worktree)
    ctx.save("measurement", record)
    return observation


@tool("evaluate_acceptance", "verify", "List the gaps between the evidence of the current code and "
      "acceptance: profile behavior is what the repair policy calls behavior accepted, delivery what a succeeded "
      "delivery needs. Each gap says whether it is an observed failure or only missing evidence, and whether a tool "
      "can still close it (closable; when that is uncertain, it can). Read-only: it "
      "changes nothing and chooses no next action (adopt: the fixed strategy's step, see decide.adopt).",
      params={"profile": {"type": "string", "enum": list(PROFILES), "default": "delivery"},
              "adopt": {"type": "boolean", "default": False,
                        "description": "Fixed jobs only: record the repair policy's decision for the verified "
                                       "candidate or refused output, as plugin's pipeline does, and follow it."}},
      requires=_prepared, effects="read_state", neutral=True)
def evaluate(ctx, profile="delivery", adopt=False):
    if adopt:
        from .decide import adopt as adopted
        return adopted(ctx)
    plan, evidence = bound_evidence(ctx)
    return evaluate_acceptance(ctx.config, plan, profile, **evidence)
