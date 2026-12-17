# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller's own bookkeeping and its questions to the owner.

record_unknown (from feedback-memory) keeps an open question about missing semantics: the
capabilities it concerns, its status, what blocks it and the next step. Recording one refuses
nothing. A question whose status is ``blocked`` says that it could not be settled and concerns the
behavior of selected capabilities: while it stays so, a delivery has the gap unresolved_unknowns
(held, job_tools.acceptance) and is completed_with_gaps at best; ``open`` is a note that holds
nothing, and ``resolved`` and ``dropped`` settle a question. A delivery's result lists the
questions nobody settled (unsettled).

request_clarification (from controller-history-recovery) asks the owner. The same question
about the same capabilities is asked once; with wait it holds the job (resumable once the
owner answers). The owner reads pending questions in job-state (MCP job_state) and answers
with ``answer_clarification`` (CLI job-answer, MCP job_operation(action="answer")), outside
the controller's tools. Answers reach the controller's
later rounds and, in controller jobs, the author's feedback; they are guidance, never a
change to the frozen contract, knowledge, checks or baseline, and never a pass.

flag_check puts a check the controller suspects of over-constraining the rewrite (one that pins
an incidental detail the contract does not ask for, say) in front of the owner: the context, the
run page and the delivered result list it under ``flagged_checks``. It changes no verdict, gap or
check; only the owner can act on it.

All three may cite evidence: ids of the job's ledger artifacts (see ledger), which the owner can
look up. ``record_diagnostics`` (from controller-baseline-reuse) is the owner's other message:
a reviewed, source-free explanation of issues that failed in one piece of saved evidence,
which the issue handoff carries to the controller and the author (see controller_memory).
Owner writes may name the owner revision they were reviewed against (see ledger.owner_revision).
"""
from __future__ import annotations

import re
from pathlib import Path

from .. import execution as ex
from . import Refused, context, ledger, tool

FILE = "unknowns.json"
CLARIFICATIONS = "clarifications.json"
FLAGS = "flagged-checks.json"  # in a job directory: the checks flag_check recorded, by alias
DIAGNOSTICS = "diagnostics.json"
TEXT = {"type": ["string", "null"], "maxLength": 2000}
EVIDENCE = {"type": ["array", "null"], "items": {"type": "string", "maxLength": 40}, "maxItems": 50}
FIELDS = {"issue_id", "summary", "module", "expected", "actual", "cause"}  # of one diagnostic entry
MAX_ENTRIES, MAX_FIELD = 100, 4000
SHOWN = 50  # the questions of each kind a controller round is shown; every one stays on file for the owner


def _capabilities(ctx, capabilities):
    """The capabilities a question is about, sorted; once the plan exists they must be selected ones."""
    named = sorted(set(capabilities or []))
    plan = ctx.job_dir / "plan.json"
    unknown = [value for value in named if value not in ex._read(plan)["selection"]["kept"]] if plan.is_file() else []
    if unknown:
        raise Refused("capabilities outside the selection: " + ", ".join(unknown[:5]))
    return named


def _evidence(ctx, evidence):
    """The cited artifact ids, in order without repeats; an id the ledger does not index is refused."""
    cited = list(dict.fromkeys(evidence or []))
    known = {item["id"] for item in ledger.index(ctx.state.history)}
    missing = [value for value in cited if value not in known]
    if missing:
        raise Refused("evidence names artifacts that are not on record: " + ", ".join(missing[:5])
                      + " (" + ctx.hint("get_run_state lists the artifact index", "the context's artifact_index lists "
                                        "those on record") + ")")
    return cited


KEPT = object()  # record_unknown: a parameter the call did not pass (an update keeps the recorded value)
NEW = {"capabilities": [], "status": "open", "blocker": None, "next_step": None, "evidence": []}  # a new question's


@tool("record_unknown", "verify", "Record or update an open question about missing semantics (the capabilities it "
      "concerns, its status, blocker and next step) for later rounds and the owner. The outcome is recorded, with the "
      "question's status beside it; an update (unknown_id) keeps what it does not pass, and null clears a field. "
      "The call refuses nothing, but a question left blocked is the delivery gap unresolved_unknowns: the delivery "
      "is completed_with_gaps at best until an update makes the question resolved or dropped. The delivered result "
      "lists every question left open or blocked.",
      params={"question": {"type": "string", "maxLength": 2000}, "unknown_id": {"type": ["string", "null"], "maxLength": 40},
              "capabilities": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200},
              "status": {"type": "string", "enum": ["open", "blocked", "resolved", "dropped"],
                         "description": "open (a new question's default): a note, which holds nothing. blocked: "
                                        "the question cannot be settled in this job and concerns the behavior of "
                                        "selected capabilities; it holds a delivery at completed_with_gaps. "
                                        "resolved or dropped: settled."},
              "blocker": TEXT, "next_step": TEXT, "evidence": EVIDENCE},
      required=("question",), effects="write_state", neutral=True)
def record_unknown(ctx, question, unknown_id=None, capabilities=KEPT, status=KEPT, blocker=KEPT, next_step=KEPT,
                   evidence=KEPT):
    """The question's status is a field of the result, never its outcome: a status "blocked" is no
    refusal (a refused call ends the controller's batch, while the question is on record). What a
    blocked question holds is the delivery (held)."""
    path = ctx.job_dir / FILE
    unknowns = ex._read(path) if path.is_file() else {}
    if unknown_id is not None and unknown_id not in unknowns:
        return {"outcome": "blocked", "reason": "Unknown unknown_id; omit it to record a new question"}
    cited = _evidence(ctx, None if evidence is KEPT else evidence)
    named = _capabilities(ctx, None if capabilities is KEPT else capabilities)
    before = {**NEW, **unknowns.get(unknown_id, {})}
    identity = unknown_id or "unknown-" + str(len(unknowns) + 1)
    unknowns[identity] = {"question": " ".join(question.split()),
                          **{key: before[key] if value is KEPT else given for key, value, given in (
                              ("capabilities", capabilities, named), ("status", status, status),
                              ("blocker", blocker, blocker), ("next_step", next_step, next_step),
                              ("evidence", evidence, cited))},
                          "updated_at": ex._now()}
    ex._save(path, unknowns)
    return {"outcome": "recorded", "unknown_id": identity, "status": unknowns[identity]["status"]}


def unknowns(state):
    path = state.job_dir / FILE
    return ex._read(path) if path.is_file() else {}


UNSETTLED = ("open", "blocked")  # the statuses of a question nobody settled; resolved and dropped settle one
LINE = 300  # characters of a question, or of what blocks it, in a delivery's result


def held(state):
    """The recorded questions that hold a delivery below succeeded (acceptance's gap
    unresolved_unknowns), by id with their capabilities: those whose status is ``blocked``, which
    says that a question about the behavior of selected capabilities could not be settled. An
    ``open`` question is a note and holds nothing; ``resolved`` and ``dropped`` settle one."""
    return [{"id": key, "capabilities": list(item.get("capabilities") or [])}
            for key, item in unknowns(state).items() if item.get("status") == "blocked"]


def unsettled(state):
    """The questions nobody settled (UNSETTLED), as a delivery's result lists them for the owner: id,
    status, capabilities, the artifacts cited, and one line each for the question and for what
    blocks it, as the owner's records word a text (execution._owner_text: no control character, the
    job's and the original's paths named ``<private>``, any other absolute path ``<path>``), cut at
    LINE characters. At most SHOWN, of more the blocked ones before the newest open ones, as a
    round's context keeps the pending ones (_shown); the delivery acceptance report counts every
    blocked one."""
    def said(value):
        return ex._owner_text(state.config, value, limit=LINE)
    return [{"id": key, "status": item["status"], "capabilities": list(item.get("capabilities") or []),
             "question": said(item.get("question")), "blocker": said(item.get("blocker")),
             "evidence": list(item.get("evidence") or [])}
            for key, item in _shown({key: item for key, item in unknowns(state).items()
                                     if item.get("status") in UNSETTLED},
                                    lambda item: item["status"] == "blocked").items()]


def _shown(records, pending):
    """At most SHOWN records, so a round's context stays bounded however many exist (question_counts
    has the totals): the pending ones first, so that later settled ones never push out an early
    open question, then the latest, in the order of their numbers."""
    def number(key):
        return int(key.rsplit("-", 1)[1])
    kept = sorted(records, key=lambda key: (not pending(records[key]), -number(key)))[:SHOWN]
    return {key: records[key] for key in sorted(kept, key=number)}


@context("unknowns")
def shown_unknowns(state):
    return _shown(unknowns(state), lambda item: item["status"] in {"open", "blocked"})


@context("question_counts")
def question_counts(state):
    """How many questions are on file, of which unknowns and clarifications show at most SHOWN each."""
    return {"unknowns": len(unknowns(state)), "clarifications": len(clarifications(state))}


def _clarifications(job_dir):
    path = job_dir / CLARIFICATIONS
    return ex._read(path) if path.is_file() else {}


@tool("request_clarification", "verify", "Ask the owner a concrete question about missing semantics (the same question "
      "is asked once, whatever evidence it cites); with wait, hold the job until the owner answers (a job its "
      "owner does not attend only records the question and goes on). Answers are guidance, never a pass.",
      params={"question": {"type": "string", "maxLength": 2000},
              "capabilities": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 200}, "maxItems": 200},
              "wait": {"type": "boolean"}, "evidence": EVIDENCE},
      required=("question",), effects="write_state", neutral=True)
def request_clarification(ctx, question, capabilities=None, wait=False, evidence=None):
    text, selected = " ".join(question.split()), _capabilities(ctx, capabilities)
    if not text:
        return {"outcome": "blocked", "reason": "Ask a concrete question"}
    # The owner said nobody answers while the job runs: a job held for an answer would never go on.
    # The question is put on record all the same, and the call says that the job does not wait.
    unattended = bool(wait) and not attended(ctx.config)
    wait = bool(wait) and not unattended
    if wait and ctx.checkpoint is None:  # before the first checkpoint a held job could not resume
        return {"outcome": "blocked", "reason": "Waiting for an answer needs the frozen contract (seal_contract first)"}
    cited = _evidence(ctx, evidence)
    with ex._lock(ctx.job_dir / "clarifications.lock"):
        requests = _clarifications(ctx.job_dir)
        same = next((key for key, item in requests.items()
                     if item["question"].lower() == text.lower() and item["capabilities"] == selected), None)
        identity = same or "clarification-" + str(len(requests) + 1)
        if same is None:
            requests[identity] = {"question": text, "capabilities": selected, "answer": None, "asked_at": ex._now()}
        # Evidence is not part of the question: asking again adds what it cites.
        requests[identity]["evidence"] = list(dict.fromkeys([*requests[identity].get("evidence", []), *cited]))
        requests[identity]["waiting"] = bool(wait) and requests[identity]["answer"] is None
        ex._save(ctx.job_dir / CLARIFICATIONS, requests)
    item = requests[identity]
    if item["answer"] is not None:
        return {"outcome": "answered", "request_id": identity, "answer": item["answer"]}
    if item["waiting"]:
        ex._event(ctx.job_dir, "awaiting_owner", "The controller asked the owner a question and waits for the answer "
                  "(" + identity + ").")
        raise ex.AwaitingOwner("Waiting for the owner to answer " + identity + "; answer it (nanolize job-answer), then resume")
    return {"outcome": "asked", "request_id": identity, **({"note": UNATTENDED} if unattended else {})}


UNATTENDED = ("Nobody attends this job (controller_policy owner_attends is false): the request is on record and the job "
              "does not wait for its owner; go on from the evidence there is")


def attended(config):
    """Whether the job may pause for its owner: unless the owner said nobody attends it (a job of
    the fixed strategy, and one made before the setting, are attended)."""
    return (config.get("strategy") or {}).get("owner_attends") is not False


def waiting(job_dir):
    """The questions a held job waits for the owner to answer."""
    return sorted(key for key, item in _clarifications(job_dir).items() if item.get("waiting") and item["answer"] is None)


def expect_revision(job_dir, expected_revision):
    """Refuse an owner write reviewed against another owner revision than the job's current one,
    so a decision made on a stale view is not applied; None skips the check."""
    current = ledger.owner_revision(job_dir)
    if expected_revision is not None and expected_revision != current:
        raise ex.IdempotencyConflict("The job's owner revision is " + current + ", not " + str(expected_revision)
                                     + "; review the job's current state (job-state) first")


def answer_clarification(job_dir, request_id, answer, expected_revision=None):
    """The owner's answer to one question (idempotent; a different second answer is refused)."""
    job_dir, text = Path(job_dir), " ".join(answer.split()) if isinstance(answer, str) else ""
    expect_revision(job_dir, expected_revision)
    if not text or len(text) > 4000:
        raise ValueError("An answer is 1 to 4000 characters of source-free behavior description")
    with ex._lock(job_dir / "clarifications.lock"):
        requests = _clarifications(job_dir)
        if request_id not in requests:
            raise ValueError("No such clarification request: " + str(request_id))
        item = requests[request_id]
        if item["answer"] not in (None, text):
            raise ValueError(str(request_id) + " already has a different answer")
        item.update(answer=text, waiting=False, answered_at=item.get("answered_at") or ex._now())
        ex._save(job_dir / CLARIFICATIONS, requests)
    return {"request_id": request_id, **item}


def clarifications(state):
    return _clarifications(state.job_dir)


@context("clarifications")
def shown_clarifications(state):
    return _shown(clarifications(state), lambda item: item["answer"] is None)


ALIAS = re.compile(r"(check|candidate-check|installation)-([1-9][0-9]*)")


def _check(ctx, check):
    """``check`` when it is the alias of one of the job's checks, as acceptance names them: check-N of
    the requirements' contract, candidate-check-N of the owner's delivery checks, installation-N of
    the owner's installation checks; anything else is refused."""
    match = ALIAS.fullmatch(check)
    if not match:
        raise Refused("check is a check's alias: check-N, candidate-check-N or installation-N, never its name")
    kind, number = match.group(1), int(match.group(2))
    if kind == "check":
        if not (ctx.job_dir / "plan.json").is_file():
            raise Refused("The job has no contract yet: create_workspace plans it")
        from . import acceptance, freeze
        count = len(acceptance._requirements(ctx, freeze._contract(ctx.state)[0])["manifest"]["checks"])
    else:
        count = len(ctx.config.get("candidate_checks" if kind == "candidate-check" else "installation_checks") or [])
    if number > count:
        raise Refused("Not a check of this job: " + check + " (it has " + str(count) + " " + kind + " checks)")
    return check


@tool("flag_check", "verify", "Record that a check seems to over-constrain the rewrite (it pins something the "
      "contract does not ask for, for example an incidental detail), with your reason and the artifacts that show it, "
      "for the owner: the context, the run page and the delivered result list it under flagged_checks. Flagging the "
      "check again replaces the reason and adds the evidence. It changes no verdict, gap or check.",
      params={"check": {"type": "string", "maxLength": 40,
                        "description": "The check's alias: check-N, candidate-check-N or installation-N."},
              "reason": {"type": "string", "minLength": 1, "maxLength": 500}, "evidence": EVIDENCE},
      required=("check", "reason"), effects="write_state", neutral=True)
def flag_check(ctx, check, reason, evidence=None):
    alias, text = _check(ctx, check), " ".join(reason.split())
    if not text:
        raise Refused("Give the reason in words")
    cited = _evidence(ctx, evidence)
    with ex._lock(ctx.job_dir / "flagged-checks.lock"):
        path = ctx.job_dir / FLAGS
        flags = ex._read(path) if path.is_file() else {}
        earlier = flags.get(alias) or {}
        flags[alias] = {"check": alias, "reason": text,
                        "evidence": list(dict.fromkeys([*earlier.get("evidence", []), *cited])),
                        "flagged_at": earlier.get("flagged_at") or ex._now(), "updated_at": ex._now()}
        ex._save(path, flags)
    return {"outcome": "recorded", "check": alias, "flagged_checks": len(flags)}


def flagged(job_dir):
    """The checks flag_check recorded, in the order they were first flagged: each one's alias, the
    latest reason and the evidence cited."""
    path = Path(job_dir) / FLAGS
    flags = ex._read(path) if path.is_file() else {}
    return [{key: item[key] for key in ("check", "reason", "evidence")}
            for item in sorted(flags.values(), key=lambda item: item["flagged_at"])]


@context("flagged_checks")
def shown_flags(state):
    """The checks flagged so far (flag_check), at most SHOWN, the latest first flagged last."""
    return flagged(state.job_dir)[-SHOWN:]


def answered(job_dir):
    """The owner's answers, for the author's feedback."""
    return [{"request_id": key, "question": item["question"], "capabilities": item["capabilities"],
             "answer": item["answer"]} for key, item in _clarifications(job_dir).items() if item["answer"] is not None]


def recorded_diagnostics(job_dir):
    """The owner's diagnostics records, by id (see record_diagnostics)."""
    path = Path(job_dir) / DIAGNOSTICS
    return ex._read(path) if path.is_file() else {}


def _entries(diagnostics):
    """The diagnostic entries with surrounding whitespace removed; anything else is a ValueError."""
    if not isinstance(diagnostics, list) or not 1 <= len(diagnostics) <= MAX_ENTRIES:
        raise ValueError("diagnostics is a list of 1 to " + str(MAX_ENTRIES) + " entries")
    entries = []
    for entry in diagnostics:
        if not isinstance(entry, dict) or set(entry) - FIELDS or not {"issue_id", "summary"} <= set(entry):
            raise ValueError("A diagnostic has issue_id and summary, and optionally " + ", ".join(
                sorted(FIELDS - {"issue_id", "summary"})) + "; nothing else")
        if any(not isinstance(value, str) or not value.strip() or len(value) > MAX_FIELD for value in entry.values()):
            raise ValueError("Every diagnostic field is text of 1 to " + str(MAX_FIELD) + " characters")
        entries.append({key: value.strip() for key, value in entry.items()})
    if len({entry["issue_id"] for entry in entries}) != len(entries):
        raise ValueError("One record explains an issue once")
    return entries


def record_diagnostics(job_dir, evidence_id, diagnostics, expected_revision=None):
    """The owner's reviewed, source-free explanation of issues that failed in one piece of saved
    evidence (a checks, verification or installation artifact of the ledger).

    Each entry explains one issue that failed in that evidence, not merely one on record: an
    explanation of a pass, or of another observation, would mislead the author. The record keeps
    the candidate and commit the ledger says the evidence was observed on, never the caller's.
    The same entries for the same evidence return the existing record. Diagnostics guide the
    controller and the author through the issue handoff; they never change an issue's status,
    the evidence or any acceptance decision. Only the owner records them (CLI job-diagnose, MCP
    job_operation(action="diagnose")): this is not a tool, so the controller cannot.

    Nothing here reads what the owner wrote: the text is the owner's. One text of a comparison's
    report must not be put into it, since the controller and every author read it: what the
    report says of the issue check_report_not_trusted, which says how a rewritten report is found
    and is kept from authors (repair_policy._defect). The owner's host is told so where it is told
    how to record diagnostics: the tool's description (mcp_server.job_operation), the command's
    help (job-diagnose --diagnostics) and docs/job-tools.md.

    Which issues failed is read under what the evidence was observed under, as the ledger bound
    it: the owner's configuration as the authorizations in force at its owner revision extend
    it (contract.effective_config, as the job itself runs: job_runner.configured), and the plan
    of its contract. config.json is never rewritten, so a check that an authorization added is no
    check of it, and plan.json is the plan of the contract in force now, which a later contract
    that selects fewer checks replaced: read from those two, the failure of such a check was no
    failure of the evidence, and the owner's explanation of it was refused.
    """
    from .. import controller_memory
    from . import contract, read_journal
    job_dir = Path(job_dir)
    expect_revision(job_dir, expected_revision)
    entries = _entries(diagnostics)
    config = ex._read(job_dir / "config.json")
    journal = read_journal(job_dir, strict=ledger.enabled(config))
    history = [entry for entry in journal if entry.get("kind") == "op"]
    item = next((entry for entry in ledger.index(history) if entry["id"] == evidence_id), None)
    if item is None or item["kind"] not in controller_memory.KINDS:
        raise ValueError("Diagnostics explain a saved checks, verification or installation artifact; "
                         + str(evidence_id) + " is not one (job-state --all names each operation's artifacts)")
    bound = item.get("binding") or {}
    observed_under = contract.effective_config(config, contract.authorizations(job_dir, journal),
                                               bound.get("owner_revision", contract.INITIAL))
    # A job that keeps a plan for each contract has the one of the evidence's; any other has plan.json alone.
    kept = isinstance(bound.get("contract"), str) and contract.CONTRACT.fullmatch(bound["contract"]) \
        and contract.plan_path(job_dir, bound["contract"]).is_file()
    failed = controller_memory.failed_issue_ids(observed_under, history, evidence_id,
                                                contract.stored(job_dir, bound["contract"]) if kept else None)
    other = [entry["issue_id"] for entry in entries if entry["issue_id"] not in failed]
    if other:
        raise ValueError("Diagnostics explain issues that failed in " + evidence_id + "; these did not: "
                         + ", ".join(dict.fromkeys(other[:5])))
    with ex._lock(job_dir / "diagnostics.lock"):
        records = recorded_diagnostics(job_dir)
        identity = next((key for key, record in records.items()
                         if record["evidence_id"] == evidence_id and record["diagnostics"] == entries), None)
        if identity is None:
            identity = "diagnostics-" + str(len(records) + 1)
            records[identity] = {"evidence_id": evidence_id, "candidate": item["candidate"],
                                 "commit": (item.get("binding") or {}).get("commit"), "recorded_at": ex._now(),
                                 "diagnostics": entries}
            ex._save(job_dir / DIAGNOSTICS, records)
    return {"diagnostics_id": identity, **records[identity]}
