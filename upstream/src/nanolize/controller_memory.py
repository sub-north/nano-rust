# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-round memory for controller jobs, rebuilt from the job's run ledger on every use.

Ported from the controller branches' controller_feedback and controller_repair_context. Every
delivery-check, verification and installation artifact (see job_tools.ledger) is replayed in
order into issues that persist across candidates. An issue is one check declaration; its
identity is a digest of the declaration, so it survives renumbering, and it keeps when it first
and last failed, how often, whether it failed again after passing, every observation and the
candidates that observed it. Against the current candidate an issue is unresolved (it still
fails on this candidate and these drafts), verified_resolved (it passed on them) or
awaiting_retest (the code changed since it was observed). The status follows the latest
observation of the current code: in a controller job one of another candidate with the same
files, contract, revisions and check environment counts while its owner keeps evidence reuse on
(ledger.same_code, ledger.reuses), as acceptance and the advice read evidence, and in a fixed job
it is the latest observation when it was of the current candidate (_verdict_now). ``unstable``
marks an issue that both failed and passed on the code that observation
was made on (the same content and environment, see observed_code) and, for a comparison, against
the same observation of the original (compared_with), which acceptance reports as a gap. A check
that is no criterion of a comparison (the original failed it or ran it flakily) is observed in
none: it neither fails nor passes there.

Three views are built from the same replay:
- handoff: the bounded summary (at most 80 active and 20 resolved issues, without their
  observation lists) for the controller's context and every author;
- repair_history: what the summary leaves out or what deserves a closer look (omitted issues,
  repeated failures, issues that failed again after passing);
- repair_context: for one author call, the complete history of the issues it targets (chosen
  by capabilities or issue ids, else every issue whose last observation did not pass) and of
  related issues, the repairs to preserve and the author calls made in between.

The owner's diagnostics (job_tools.manage.record_diagnostics: reviewed explanations of issues
that failed in one piece of evidence) are attached to their issues after the issues' statuses
are set, so they can never resolve an issue.

All of it guides the controller and the author; it never decides acceptance, which reads only
the current candidate's evidence. It contains check aliases, capabilities and failure classes,
never check commands, test sources or raw output.
"""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path

from . import records, rewrite
from .repair_policy import BY_EXIT_STATUS, classify_verification_failures, owner_check_errors

ISSUE_LIMIT, RESOLVED_LIMIT, FILE_LIMIT = 80, 20, 40
DIAGNOSTICS, CLIP = 3, 400  # an issue's latest explanations; the handoff's length of each of their texts
KINDS = ("checks", "verification", "installation")  # the artifact kinds that observe check declarations
HISTORY_TOOL = "get_feedback_history"  # where the views say every issue is listed (an author's, an owner's)
# Where a controller's views say it: the file of its round's workspace (strategies.controller._workspace), as
# it does not see get_feedback_history (strategies.controller.HIDDEN_TOOLS).
HISTORY_FILE = "issues.jsonl"


def generated(snapshot):
    return {name: digest for name, digest in snapshot.items() if not name.startswith(rewrite.CONTROL + "/")}


def changes(before, after):
    before, after = generated(before), generated(after)
    groups = {"added": sorted(after.keys() - before.keys()), "removed": sorted(before.keys() - after.keys()),
              "modified": sorted(name for name in before.keys() & after.keys() if before[name] != after[name])}
    return {"counts": {key: len(paths) for key, paths in groups.items()},
            "files": {key: paths[:FILE_LIMIT] for key, paths in groups.items()},
            "truncated": any(len(paths) > FILE_LIMIT for paths in groups.values())}


def observed_code(binding):
    """What a verdict was observed on, for comparing verdicts: the content and the environment of
    ``binding``. The content is the digest of the sealed tree's files, so the same bytes saved as
    another candidate, under another commit, are the same code and a restore does not make a failed
    check new. The environment is the check environment's digest (it fingerprints the checks of the
    contract in force) and the candidate's environment revision, which only a preparation that ran
    a recipe or an owner's authorization advances. Not the contract's id: the same checks saved
    again as another contract change nothing a verdict depends on (an issue's identity pins its
    check's declaration). None when the binding names no content (no sealed tree), which is
    comparable with nothing."""
    binding = binding or {}
    content = binding.get("content_sha256")
    if not content:
        return None
    return records.digest([content, *(binding.get(key) for key in ("environment_revision", "environment"))])


# What a comparison's verdict of a check reads of the original's run, beside the candidate's own run
# (verification.compare_result): its outcome, its cases and the number of tests it ran.
ORIGINAL_OBSERVED = ("status", "exit_code", "case_status", "tests_ran")


def compared_with(kind, result):
    """For a comparison (``kind`` verification), by check name: a digest of what the original showed
    in the baseline the check was compared with (ORIGINAL_OBSERVED, and its output where the output
    is compared). A verdict is observed on the candidate's code and against that. One that changed
    because the original showed something else (its environment prepared, a baseline captured
    again that saw another output) says nothing of the candidate; one that changed while the
    original showed the same is unstable, whatever was captured again in between. Empty for the
    other kinds, whose verdicts read the code alone."""
    if kind != "verification":
        return {}
    found = {}
    for check in result.get("checks") or []:
        original = check.get("baseline") if isinstance(check.get("baseline"), dict) else {}
        read = ORIGINAL_OBSERVED + (("stdout_sha256", "stderr_sha256") if check.get("compare") == "output" else ())
        found[check.get("name")] = records.digest({key: original.get(key) for key in read})
    return found


def _identity(kind, declaration):
    # Never expose check argv, test paths or private names; aliases can be renumbered.
    return kind + "-" + records.digest(declaration)


def _declarations(plan, config, kind):
    if kind == "verification":
        return plan["manifest"]["checks"], "check-"
    if kind == "installation":
        return config.get("installation_checks") or [], "installation-"
    return config.get("candidate_checks") or [], "candidate-check-"


TOLD_TO_AUTHOR = ("assertions", "omitted_assertions", "output_difference")  # of a failed check: for its repair alone


# The kinds of entry a repair is told of a failed check's cases (repair_policy._assertions), as an issue counts them.
ENTRY_KINDS = ("transform_failed", "missing_module", "raised", "compared")
# The entries whose cause is one file of the candidate, and the field of the entry that names it: a file the
# project's transform refused, and a file that asked for a module it did not find (not a module that a file of
# the original names: no file of the candidate asked for it).
FILE_OF_ENTRY = {"transform_failed": "file", "missing_module": "from"}


def _told_files(plan, entries):
    """The files of the candidate that the entries a repair is told name as the cause
    (FILE_OF_ENTRY), as an issue names them: [{"kind", "file", "line" where a transform gave one,
    "capabilities": the selected capabilities whose files hold it, where the plan lists it}], each
    file once a kind. A path of the candidate's own and what the plan says of it: not the
    transform's message, not the file's line as it is written, not what was asked for."""
    kept = set(plan.get("selection", {}).get("kept") or [])
    owners = {}
    for node in plan.get("capabilities") or []:
        if isinstance(node, dict) and node.get("id") in kept:
            for path in node.get("files") or []:
                owners.setdefault(path, []).append(node["id"])
    found = []
    for entry in entries:
        for kind, field in FILE_OF_ENTRY.items():
            told = entry.get(kind)
            if not isinstance(told, dict) or not isinstance(told.get(field), str):
                continue
            item = {"kind": kind, "file": told[field],
                    **({"line": told["line"]} if kind == "transform_failed" and type(told.get("line")) is int else {}),
                    **({"capabilities": owners[told[field]]} if told[field] in owners else {})}
            if item not in found:
                found.append(item)
    return found


def _author_told(plan, failed):
    """A failed check as an issue keeps it: without what only its repair is told (TOLD_TO_AUTHOR), and
    with how much that is (``author_told``): how many entries the repair reads of the check's
    failing cases (``assertion_cases``) and, where there is one, how many of each kind
    (``kinds``, ENTRY_KINDS: what a failed assertion compared, the message of an error a file of
    the candidate raised, a file the project's transform refused, a module that was not found);
    whether it reads where a program's output first differs (1 or 0); and of how many capabilities
    it is lent the original's files when it is called for this check's capabilities (those, their
    declared dependencies and their ancestors: source_reference.scope). Where an entry's cause is
    one file of the candidate, ``files`` names it (_told_files): who decides whether a repair is
    worth asking, and of which capability, has to know that hundreds of cases fail for one file
    and whose it is. Counts, kinds and the candidate's own paths only: the lines themselves reach
    no controller, whose words reach the authors of every call."""
    from .source_reference import scope
    lent = scope(plan, failed.get("capabilities") or [])
    entries = [entry for entry in failed.get("assertions") or [] if isinstance(entry, dict)]
    kinds = {kind: sum(kind in entry for entry in entries) for kind in ENTRY_KINDS}
    files = _told_files(plan, entries)
    return {**{key: value for key, value in failed.items() if key not in TOLD_TO_AUTHOR},
            "author_told": {"assertion_cases": len(failed.get("assertions") or []),
                            **({"kinds": {kind: count for kind, count in kinds.items() if count}} if any(kinds.values()) else {}),
                            **({"files": files} if files else {}),
                            "output_difference": int(bool(failed.get("output_difference"))),
                            "lent_capabilities": sum(len(lent[key]) for key in ("capabilities", "dependencies", "ancestors"))}}


def _observations(plan, config, kind, result):
    declarations, prefix = _declarations(plan, config, kind)
    if kind == "verification":
        kept = set(plan.get("selection", {}).get("kept", []))
        # What a repair of each failed check is told beside this (assertion_feedback) stays with the
        # author: an issue says how much of it there is, in counts, and which file of the candidate an entry
        # names as the cause (_author_told).
        classified = classify_verification_failures(plan, result, errors=True, assertions=True)
        failures = {item["id"]: _author_told(plan, item) for item in classified["failed_checks"]}
        gaps = {item["id"] for item in classified["unverified_checks"]}
        # No criterion (repair_policy.criteria): the original failed it, ran it flakily or could not run it.
        # One whose output alone was unstable, or differs with the tree it runs in, is judged by its exit
        # status and cases, and observed so.
        aside = {item["id"] for item in classified.get("not_criteria", [])
                 if item.get("reason") not in BY_EXIT_STATUS}
        present = {check.get("name") for check in result.get("checks", [])
                   if check.get("current", {}).get("reason") != "deferred_repair_check"}
        for index, declaration in enumerate(declarations):
            alias, declared = prefix + str(index + 1), set(declaration.get("capabilities", []))
            if declaration.get("name") not in present or (declared and not declared & kept) or alias in aside:
                continue  # an omitted screened check, retired functionality or no criterion resolves nothing
            yield declaration, ("unverified" if classified["unsafe"] else "failed" if alias in failures
                                else "unverified" if alias in gaps else "passed"), failures.get(alias, {})
        return
    read = []

    def required():  # what the original declares to require, as the job's baseline recorded it; read when first asked, once
        if not read:
            baseline = _maybe(Path(config["job_dir"]) / "baseline-result.json") if config.get("job_dir") else None
            read.append(((baseline or {}).get("scope_evidence") or {}).get("declared_requirements"))
        return read[0]
    for declaration in declarations:
        rows = [row for row in result.get("results", []) if row.get("name") == declaration.get("name")]
        if not rows:
            continue  # delivery checks stop at the first failure; later ones were not observed
        row = rows[0] if len(rows) == 1 else {}
        code = row.get("exit_code")
        status = ("passed" if row.get("status") == "passed" and code == 0 and type(code) is int
                  else "failed" if row.get("status") == "failed" and type(code) is int and code != 0
                  else "unverified")
        # The owner's own check: its errors, with a missing name only its own command spells (repair_policy).
        yield declaration, status, ({"failure_kind": "check_failed", "exit_code": code,
                                     **owner_check_errors(declaration, row, required)} if status == "failed" else {})


def failed_issue_ids(config, history, artifact_id, plan=None):
    """The ids of the issues that failed in one evidence artifact: the only issues an owner's
    diagnostics of that evidence may explain. An artifact the ledger does not index is a
    KeyError, one that observes no check declarations (not one of KINDS) a ValueError.

    ``config`` and ``plan`` hold the checks the evidence observed: the configuration and the
    plan it was observed under (job_tools.manage.record_diagnostics), which need not be the
    job's own now. Without a plan, the job's plan.json."""
    from .job_tools import ledger
    item = next((entry for entry in ledger.index(history) if entry["id"] == artifact_id), None)
    if item is None:
        raise KeyError(artifact_id)
    if item["kind"] not in KINDS:
        raise ValueError(str(artifact_id) + " observes no checks")
    job_dir = Path(config["job_dir"])
    result = ledger.get(job_dir, history, artifact_id)
    return {_identity(item["kind"], declaration) for declaration, status, _ in
            _observations(plan if plan is not None else _maybe(job_dir / "plan.json"), config, item["kind"], result)
            if status == "failed"}


def _maybe(path):
    from .execution import _read
    try:
        return _read(path) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _snapshot(authoring):
    """The drafts' digests, or None when they cannot be read (links, unreadable files): unknown."""
    try:
        return rewrite.authoring_snapshot(authoring) if authoring.is_dir() else {}
    except (OSError, ValueError):
        return None


def _sealed(job_dir, state, current):
    """The current candidate's sealed authoring files. A frozen checkpoint seals no drafts, so
    after rejected output or between candidates they are the verified candidate's (the saved
    candidate's, where a candidate is never sealed as verified: after an author call that only
    wrote drafts)."""
    checkpoint = state.checkpoint
    if checkpoint["phase"] in {"edited", "verified"}:
        return checkpoint.get("authoring_files") or {}
    for phase in ("verified", "edited") if current else ():
        record = _maybe(job_dir / "checkpoints" / (str(current) + "-" + phase + ".json"))
        if record:
            return record.get("authoring_files") or {}
    return {}


def _aliases(plan, config):
    return {_identity(kind, declaration): prefix + str(index + 1) for kind in KINDS
            for declarations, prefix in [_declarations(plan, config, kind)]
            for index, declaration in enumerate(declarations)}


def _replay(config, state, plan):
    """Every issue (by identity, with all its observations), every author receipt and, by issue
    identity, every verdict of its check in order, also those before the issue's first failure, as
    (artifact id, candidate, status): what an issue's status is read from (_verdict_now). From the
    ledger in order. Reading an artifact verifies its bytes, so changed evidence stops here."""
    from .job_tools import ledger
    job_dir = Path(config["job_dir"])
    issues, receipts, verdicts, every = {}, [], {}, {}
    for item in ledger.index(state.history):
        if item["kind"] == "agent":
            receipt = ledger.get(job_dir, state.history, item["id"])
            receipts.append({"artifact": item["id"], "seq": item["seq"], **{key: receipt.get(key) for key in (
                "attempt", "workspace_id", "mode", "source", "status", "exit_code", "changes", "generated_sha256")}})
            continue
        if item["kind"] not in KINDS:
            continue
        result = ledger.get(job_dir, state.history, item["id"])
        commit = (item.get("binding") or {}).get("commit")
        provenance = {"candidate": item["candidate"], "evidence": item["kind"], "artifact": item["id"],
                      "commit": commit[:12] if isinstance(commit, str) else None, "seq": item["seq"],
                      **({"scope": result.get("verification_scope", "full")} if item["kind"] == "verification" else {})}
        code, against = observed_code(item.get("binding")), compared_with(item["kind"], result)
        for declaration, status, detail in _observations(plan, config, item["kind"], result):
            key = _identity(item["kind"], declaration)
            # Also the passes before an issue's first failure; a comparison's against the same original.
            seen = verdicts.setdefault((key, code, against.get(declaration.get("name"))), set())
            seen.add(status)
            every.setdefault(key, []).append((item["id"], item["candidate"], status))
            if status == "failed":
                last = issues[key]["last_observation"] if key in issues else {}
                # A check without declared capabilities is an obligation of every selected one.
                issue = issues.setdefault(key, {
                    "id": key, "kind": item["kind"], "first_seen": provenance, "failure_count": 0, "reopened_count": 0,
                    "capabilities": sorted(set(declaration.get("capabilities") or plan["selection"]["kept"])),
                    "observed_candidates": [], "observations": []})
                # Failing again on the same candidate (a resumed job verifies it again) is one failure, not two.
                again = last.get("status") == "failed" and last.get("candidate") == item["candidate"]
                issue.update(last_failure=provenance, failure=detail, failure_count=issue["failure_count"] + int(not again),
                             reopened_count=issue["reopened_count"] + int(last.get("status") == "passed"))
            if key in issues:
                issue = issues[key]
                issue["last_observation"] = {"status": status, **provenance}
                issue["unstable"] = code is not None and {"failed", "passed"} <= seen
                issue["observations"].append({"status": status, **({"detail": detail} if detail else {}), **provenance})
                if item["candidate"] not in issue["observed_candidates"]:
                    issue["observed_candidates"].append(item["candidate"])
                if status == "passed":
                    issue["last_resolution"] = provenance
    return issues, receipts, every


def _previous(job_dir, state, receipts):
    """The job's last author call or restore. A call sealed as running never returned: it is
    incomplete and borrows nothing from the call before it. A call the sealed progress names as
    ended (author_call) whose receipt is not on record was stopped after the checkpoint that sealed
    it and before its receipt: it is that call, as the progress sealed it, not the one before it."""
    done = [item for item in receipts if item.get("source") != "workspace_author"]
    last = done[-1] if done else None
    call = state.progress.get("author_call") or {}
    if call.get("status") == "running":  # sealed before a run_agent call that never returned (see authoring)
        return {"attempt": call.get("attempt"), "mode": call.get("mode"), "exit_code": None, "author_called": True,
                "status": "incomplete"}
    fields = ("attempt", "mode", "exit_code", "status")
    if call and not any(item.get("source") == "author" and all(item.get(key) == call.get(key) for key in fields)
                        for item in done):
        return {"attempt": call.get("attempt"), "mode": call.get("mode"), "exit_code": call.get("exit_code"),
                "author_called": True, "status": call.get("status")}
    return last and {"attempt": last["attempt"], "mode": last["mode"], "exit_code": last["exit_code"],
                     "author_called": last["source"] == "author", "status": last["status"]}


class Selection(ValueError):
    """A caller selected capabilities that are not selected ones, or issue ids that are not on record."""


def select(plan, issues, capabilities=None, issue_ids=None):
    """The issues a caller asked for: those of the named capabilities and those named by id (all
    of them when neither is given). Raises Selection for anything but selected capabilities and
    recorded issue ids, so a wrong selection is refused before it costs an author call."""
    for label, values, allowed in (("capabilities", capabilities, set(plan["selection"]["kept"])),
                                   ("issue_ids", issue_ids, {item["id"] for item in issues})):
        if values is not None and (not isinstance(values, list) or not values or len(set(values)) != len(values)
                                   or any(not isinstance(value, str) or value not in allowed for value in values)):
            raise Selection(label + " must be a nonempty list of distinct " + (
                "selected capability ids" if label == "capabilities" else "recorded issue ids") + ", or null")
    if capabilities is None and issue_ids is None:
        return list(issues)
    return [item for item in issues
            if set(capabilities or []) & set(item["capabilities"]) or item["id"] in (issue_ids or [])]


def replay(config, state):
    """The ledger read once, for several calls of feedback on the same state (one per author of a
    workspace batch): every artifact is megabytes of evidence. (plan, issues, receipts, every
    check's verdicts, see _replay), or None before the contract is frozen."""
    plan = _maybe(Path(config["job_dir"]) / "plan.json")
    return None if plan is None or state.checkpoint is None else (plan, *_replay(config, state, plan))


def feedback(config, state, *, authoring=None, previous=None, capabilities=None, issue_ids=None, replayed=None,
             controller=False):
    """The memory views for the current candidate and the drafts in ``authoring`` (the job's own by
    default; an implementation workspace's for its author, with that workspace's last call as
    ``previous``): {"handoff", "repair_history", "repair_context", "issues"}, or None before the
    contract is frozen. ``issues`` is the complete list, newest observation first. ``replayed``
    is an earlier replay() of this state. The views name where every issue is listed: the history
    tool (history_tool), or for a ``controller`` round the file of its workspace (history_file)."""
    from .job_tools import ledger
    job_dir = Path(config["job_dir"])
    replayed = replayed or replay(config, state)
    if replayed is None:
        return None
    plan, issues, receipts, every = replayed
    listed = {"history_file": HISTORY_FILE} if controller else {"history_tool": HISTORY_TOOL}
    filters = {} if controller else {"filters": ["capabilities", "issue_ids"]}  # the history tool's own
    issues = copy.deepcopy(issues)  # statuses and diagnostics are set per view
    snapshot = _snapshot(Path(authoring) if authoring is not None else job_dir / "authoring")
    checkpoint, current = state.checkpoint, ledger.candidate(state)
    attempt = int(current.rsplit("-", 1)[1]) if current else None
    sealed = _sealed(job_dir, state, attempt)
    matches = current is not None and snapshot is not None and generated(snapshot) == generated(sealed)
    aliases = _aliases(plan, config)
    observed_now = _of_current_code(config, state)
    for key, issue in issues.items():
        verdict = _verdict_now(config, issue, every.get(key, ()), observed_now) if matches else None
        issue["status"] = ("verified_resolved" if verdict == "passed" else "unresolved" if verdict == "failed"
                           else "awaiting_retest")
        issue["current_obligation_id"] = aliases.get(key)
    _diagnose(job_dir, issues, matches, observed_now)
    ordered = sorted(issues.values(), key=lambda issue: issue["last_observation"]["seq"], reverse=True)
    active = [issue for issue in ordered if issue["status"] != "verified_resolved"]
    resolved = [issue for issue in ordered if issue["status"] == "verified_resolved"]
    summary = [{key: _clipped(value) if key == "diagnostics" else value for key, value in issue.items()
                if key != "observations"} for issue in active[:ISSUE_LIMIT] + resolved[:RESOLVED_LIMIT]]
    head = (checkpoint.get("candidate_tree") or {}).get("head")
    now = {"attempt": attempt, "candidate": current, "commit": head[:12] if isinstance(head, str) else None,
           "draft_matches_candidate": matches,
           "generated_sha256": None if snapshot is None else records.digest(generated(snapshot))}
    handoff = {"schema_version": 2, "diagnostic_only": True, "current": now,
               "previous_attempt": previous if authoring is not None else _previous(job_dir, state, receipts),
               "changes_since_candidate": None if snapshot is None else changes(sealed, snapshot),
               "issues": summary, "issue_counts": dict(Counter(issue["status"] for issue in ordered)),
               "total_issues": len(ordered), "omitted_issues": len(ordered) - len(summary), **listed}
    history = {"omitted_issues": len(ordered) - len(summary),
               # Failures on more than one candidate (failure_count counts a candidate once).
               "repeated_failure_issue_ids": [issue["id"] for issue in active if issue["failure_count"] > 1],
               "reopened_issue_ids": [issue["id"] for issue in active if issue["reopened_count"] > 0],
               **listed, **filters}
    return {"handoff": handoff, "repair_history": history, "issues": ordered,
            "repair_context": _repair_context(plan, ordered, receipts, now, capabilities, issue_ids)}


def _of_current_code(config, state):
    """Whether evidence of a check (by its artifact's id and the candidate it was observed on) was
    observed on the code the job holds now, as a function of those two. In a controller job it is
    the rule acceptance and the advice read evidence by (ledger.current): the artifact's binding is
    the same code as the current binding (ledger.same_code: that binding, or another candidate's
    with the same content and every other field equal), or exactly the current binding while the
    owner turned evidence reuse off (ledger.reuses). A fixed job's evidence is the current
    candidate's, by its id, as before."""
    from .job_tools import ledger
    current = ledger.candidate(state)
    if not ledger.enabled(config):
        return lambda artifact, candidate: candidate == current
    now = ledger.binding(state)
    bindings = {item["id"]: item.get("binding") for item in ledger.index(state.history)}
    same = ledger.same_code if ledger.reuses(config) else (lambda observed, bound: observed == bound)
    return lambda artifact, candidate: current is not None and same(bindings.get(artifact), now)


def _verdict_now(config, issue, verdicts, observed_now):
    """The verdict ``issue``'s status follows (passed, failed, unverified), or None when there is
    none for the code the job holds now (awaiting_retest). In a controller job the newest verdict of
    its check (``verdicts``, _replay's, before its first failure too) observed on that code
    (``observed_now``, _of_current_code): a restore of compared files holds the verdicts of their
    comparison, as acceptance and the advice read it (ledger.current). In a fixed job its last
    observation when that was of the current candidate, as before."""
    from .job_tools import ledger
    if not ledger.enabled(config):
        last = issue["last_observation"]
        return last["status"] if observed_now(last["artifact"], last["candidate"]) else None
    return next((status for artifact, candidate, status in reversed(verdicts) if observed_now(artifact, candidate)),
                None)


def _diagnose(job_dir, issues, matches, observed_now):
    """Attach the owner's diagnostics to the issues they explain: an issue's latest DIAGNOSTICS
    ones (omitted_diagnostics counts the earlier; the owner's job state lists every record). One
    applies to the current draft only while the drafts match the current candidate and its
    evidence was observed on the code the job holds now (``observed_now``, _of_current_code: the
    rule an issue's status follows)."""
    from .job_tools.manage import recorded_diagnostics
    # In the order recorded: the file sorts ids as text, which puts diagnostics-10 before diagnostics-2.
    for _, record in sorted(recorded_diagnostics(job_dir).items(), key=lambda item: int(item[0].rsplit("-", 1)[1])):
        provenance = {"evidence_id": record["evidence_id"], "candidate": record["candidate"],
                      "recorded_at": record["recorded_at"],
                      "applies_to_current_draft": matches and observed_now(record["evidence_id"], record["candidate"])}
        for entry in record["diagnostics"]:
            if entry["issue_id"] in issues:
                issues[entry["issue_id"]].setdefault("diagnostics", []).append({**entry, **provenance})
    for issue in issues.values():
        if len(issue.get("diagnostics", [])) > DIAGNOSTICS:
            issue["omitted_diagnostics"] = len(issue["diagnostics"]) - DIAGNOSTICS
            issue["diagnostics"] = issue["diagnostics"][-DIAGNOSTICS:]


def _clipped(diagnostics):
    """Diagnostics as the handoff carries them, in every round's prompt: each text at most CLIP
    characters, with clipped naming the shortened fields. The repair context of the issues an
    author call targets, and the issue history, keep the full text."""
    def one(item):
        long = sorted(key for key, value in item.items() if isinstance(value, str) and len(value) > CLIP)
        return {**item, **{key: item[key][:CLIP] for key in long}, **({"clipped": long} if long else {})}
    return [one(item) for item in diagnostics]


def _repair_context(plan, issues, receipts, now, capabilities, issue_ids):
    """Everything on record about the issues one author call is about (see the module docstring).

    The targets are the issues the caller selected, else those whose last observation did not
    pass (a changed draft makes every issue awaiting_retest, so the status cannot choose them).
    Related issues share a capability with the targets, or a module the owner's diagnostics of
    a target name. diagnostic_groups gathers the diagnostics that give a cause by module and
    cause, so one reported root cause is repaired once; an explanation without a cause names
    none. Receipts of author calls made between an issue's first and last observation locate the
    changes in between; they do not prove that a change caused a resolution.
    """
    def modules(issue):
        return {item["module"] for item in issue.get("diagnostics", []) if item.get("module")}
    chosen = select(plan, issues, capabilities, issue_ids)
    explicit = capabilities is not None or issue_ids is not None
    if not explicit:
        chosen = [issue for issue in chosen if issue["last_observation"]["status"] != "passed"]
    scope = set(capabilities or []) | {name for issue in chosen for name in issue["capabilities"]}
    diagnosed = set().union(*map(modules, chosen))
    targets = {issue["id"] for issue in chosen}
    related = [issue for issue in issues if issue["id"] not in targets
               and (scope & set(issue["capabilities"]) or diagnosed & modules(issue))]
    selected = chosen + related
    groups = {}
    for issue in selected:
        for item in issue.get("diagnostics", []):
            if item.get("cause"):
                group = groups.setdefault((item.get("module"), item["cause"]), {
                    "module": item.get("module"), "owner_reported_cause": item["cause"], "issue_ids": [],
                    "evidence_ids": [], "provenance": []})
                source = {key: item[key] for key in ("evidence_id", "candidate", "applies_to_current_draft")}
                for key, value in (("issue_ids", issue["id"]), ("evidence_ids", item["evidence_id"]),
                                   ("provenance", source)):  # which code each explanation describes
                    if value not in group[key]:
                        group[key].append(value)
    intervals = [(issue["first_seen"]["seq"], issue["last_observation"]["seq"]) for issue in selected]
    return {"schema_version": 1, "diagnostic_only": True, "current": now,
            "selection": "explicit" if explicit else "outstanding_observations",
            "target_issue_ids": [issue["id"] for issue in chosen], "capabilities": sorted(scope),
            "issues": copy.deepcopy(selected), "other_issue_count": len(issues) - len(selected),
            "diagnostic_groups": list(groups.values()),
            "preserve_repair_issue_ids": [issue["id"] for issue in selected if issue.get("last_resolution")],
            "retest_obligation_ids": sorted({issue["current_obligation_id"] for issue in selected
                                             if issue.get("current_obligation_id")}),
            "intervening_attempts": [receipt for receipt in receipts
                                     if any(first <= receipt["seq"] <= last for first, last in intervals)],
            "attempts_establish_causation": False, "history_tool": HISTORY_TOOL}


def issue_history(config, state, capabilities=None, issue_ids=None):
    """Every issue with all its observations, newest first; optionally only the selected ones
    (see select, which raises Selection for a wrong selection)."""
    views = feedback(config, state)
    if views is None:
        return []
    return select(_maybe(Path(config["job_dir"]) / "plan.json"), views["issues"], capabilities, issue_ids)


def handoff(config, state, *, authoring=None, previous=None):
    """The bounded issue summary alone (see feedback), or None before the contract is frozen."""
    views = feedback(config, state, authoring=authoring, previous=previous)
    return views and views["handoff"]
