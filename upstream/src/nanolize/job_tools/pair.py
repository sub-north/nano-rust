# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pair inside a job: what a job of a pair refuses, and the two tools that join the jobs.

See nanolize.pair for what a pair is. Two rules hold in every call of a tool on a job of a pair
(refusal, asked by job_tools._call), and a third where the main job is driven by hand:

- Before the main job's seal only its own strategy changes it. Whoever runs the two jobs (the
  conversation that started them, the owner at the pages) sees the draft job's candidates and
  events while the main job's tests are still being made, and anything chosen with them in view
  would let an author's result shape the tests or the baseline: a design for chosen leaves, or
  for none; a flagged check; a preparation of chosen recipes; one more capture until a check
  falls out. So a call by hand of a tool that changes the job is refused there, whatever the
  tool; queries are answered. The mainline's own steps run. After the seal the tests are fixed
  and calls by hand are what they are in any job.
- A draft job never delivers and selects nothing for a delivery: the main job verifies the code
  and delivers it, so the acceptance evidence is the main job's, of the commit it delivers.
- By hand (a call, or a step of the mainline taken with job-step) the import takes what the draft
  job ended with and is refused while the draft job has not ended: no worker is there to wait
  for it, and whoever held the main job held the draft job with it, which the import would
  otherwise give up for good. A fork of the main job is a copy for trying things, and the draft
  job is not its own: its import takes a draft that is ready and otherwise none (unavailable,
  ``fork``), and it never waits for the draft job or ends it.

finish_draft ends a draft job, import_draft takes its candidate into the main job. The import is
one sealed transition of the main job: before it nothing of the draft job is recorded there, after
it the job has its first candidate (or the refused attempt at one), an author attempt charged for
it and the import on record. A worker that dies before it leaves nothing; the tool is called again.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import time

from .. import execution as ex
from .. import pair, records
from .. import rewrite_stages as stages
from . import BY_HAND, CONCURRENT, Refused, ledger, lookup, read_state, tool
from .authoring import _drafts, keep_drafts, number, reseal, save, saved, unchanged_worktree, unsaved_call

# What a draft job refuses, whoever calls: a selection is the first half of a delivery.
DRAFT_REFUSES = frozenset({"select_candidate", "deliver"})
OWNER = "owner"  # the caller of a tool called by hand (job_tools.invoke's default; job-call, the MCP job_operation)
# The share of the run time a main job has left, when its import starts, that it waits for its draft
# job at most. The rest is what it needs to write the first implementation itself and verify it.
WAIT_SHARE = 0.5
POLL = 1.0  # seconds between two looks at the draft job's record while the import waits
# Every so many looks the draft job's status is read as any status read reads it, which finds a worker
# that is gone (and, on a scheduler's backend, asks the scheduler): not every second.
RECONCILE = 15
# Why an import found no draft to take, by what its draft job's record says (unavailable's ``why``).
GONE = {"failed": "failed", "cancelled": "cancelled", "cancelling": "cancelled", "paused": "paused"}
# And in a fork of the main job, where the draft job is not ready at that moment: "fork" (_await).


def refusal(config, state, name, params, caller=OWNER):
    """Why the tool ``name`` with ``params``, called by ``caller``, is refused on this job of a pair
    now, or None (always None for a single job). See the module docstring for the rules."""
    role = pair.role(config)
    if role == "draft" and name in DRAFT_REFUSES:
        return ("This is the draft job of a pair: it writes the first implementation and never delivers. Its main "
                "job (" + pair.partner(config)["job_id"] + ") imports the candidate, verifies it and delivers")
    if (role == "main" and name == "import_draft" and BY_HAND.get() and not config.get("fork_of")
            and state.checkpoint is not None and pair.import_state(state) is None):
        # Taken by hand (a call, or a step of the mainline): the worker that would wait for the draft job
        # is not running, and whoever holds the main job holds the draft job with it.
        other, record = pair.partner(config), pair.partner_status(config) or {}
        status = record.get("status")
        # Not ended for this pair: under way or paused, or stopped with a resume offered and no stop of its
        # owner's own on it (it stopped because the main job did, and a resume of the main job resumes it:
        # execution's _resume_draft). A draft job that was never made is none to wait for.
        back = status not in ex.ENDED or (record.get("resume_available") is True
                                          and not (other["job_dir"] / ex.OWNER_STOP).is_file())
        if (other["job_dir"] / "config.json").is_file() and back and not _sealed_ready(config):
            if ex._waits_for_scope(record):
                # A resume of the main job leaves this draft job as it is (execution's _resume_draft).
                return ("By hand the import takes what the draft job ended with, and the draft job ("
                        + other["job_id"] + ") has not ended for this pair (" + str(status) + "): it is paused for "
                        "its scope baseline and goes on when it is resumed by its own id, not by a resume of this "
                        "job. A call by hand neither waits for it nor gives it up: resume it by its id and then "
                        "this job, whose worker waits for it; or resume this job alone, whose worker's import gives "
                        "up a draft job that is still paused; or cancel the draft job by its id first, and the "
                        "import then finds none to take")
            return ("By hand the import takes what the draft job ended with, and the draft job ("
                    + other["job_id"] + ") has not ended for this pair (" + str(status) + "): a resume of this job "
                    "brings it back. A call by hand neither waits for it nor gives it up: resume the job, whose "
                    "worker waits for the draft job, or cancel the draft job by its id first, and the import then "
                    "finds none to take")
    if role == "main" and state.checkpoint is None and caller == OWNER:
        spec = lookup(name)
        if spec is not None and not set(spec.effects) <= CONCURRENT:
            return ("This is the main job of a pair and its contract is not sealed yet: until then only the job's "
                    "own steps change it. Whoever calls a tool by hand can see what the draft job wrote, and "
                    "nothing chosen with that in view may reach the tests or the baseline. Queries are answered; "
                    "hold or cancel the job to stop it")
    return None


def _finishable(state):
    if pair.role(state.config) != "draft":
        return "Only the draft job of a pair ends this way"
    if state.checkpoint is None:
        return "The draft job's contract is not sealed yet (seal_contract first)"
    if pair.draft_ready(state) is None and ledger.candidate(state) is None:
        return "The draft job has no saved candidate yet"
    return None


def _ready_event(job_dir, ready):
    """The draft job's final record, from what it sealed (``ready``, pair.draft_ready)."""
    ex._event(job_dir, pair.READY, "The first implementation is written and saved ("
              + ready["candidate_id"] + ", " + str(ready["files"]) + " files in " + str(len(ready["scopes"])) + " scope"
              + ("" if len(ready["scopes"]) == 1 else "s") + "). This draft job ends here: its main job imports the "
              "candidate, verifies it and delivers.", status=pair.READY, resume_available=False,
              result={"status": pair.READY, "candidate_id": ready["candidate_id"], "scopes": len(ready["scopes"]),
                      "files": ready["files"]})


def settle_draft(config):
    """Give a draft job whose progress says ready the final record it owes. The seal comes first
    and the record second, so a worker that died in between left a job that is ready and does not
    say so; its next launch, whose mainline is done at once, says it here. Nothing for a job that
    is not a ready draft job, or whose record is final already."""
    state = read_state(config)
    ready = pair.draft_ready(state)
    if ready is not None and ex._read(state.job_dir / "public.json").get("status") not in ex.ENDED:
        _ready_event(state.job_dir, ready)


@tool("finish_draft", "rewrite", "End the draft job of a pair: its current candidate is what its main job imports "
      "as the first implementation. The candidate, the scopes and the digest of its generated files are sealed, and "
      "the job's status becomes draft_ready, which its main job's import waits for. Nothing is delivered, and "
      "nothing this job compared is evidence: the main job compares the candidate itself.",
      requires=_finishable, effects="write_state")
def finish_draft(ctx):
    """The caller (the mainline) knows that every scope is written; in parallel mode the caller is
    the mainline or the job's agent, and the candidate is whatever the job holds when it ends
    (strategies.advice._waiting_draft). What is recorded here is which candidate that is, checked
    once more against its archive, and which scopes the plan has. A call on a draft that is sealed
    as ready already only gives the job its final record again."""
    ready = pair.draft_ready(ctx.state)
    if ready is None:
        if unsaved_call(ctx.state):
            raise Refused("The drafts of an author call are not saved yet: save_candidate first")
        unchanged_worktree(ctx, ctx.checkpoint)
        candidate_id = ledger.candidate(ctx.state)
        record, _ = saved(ctx, candidate_id)  # its archive still holds the files its record names
        from ..scopes import partition
        ready = {"candidate_id": candidate_id, "scopes": [scope["id"] for scope in partition(ctx.read("plan.json"))],
                 "files": len(record["archive"]["files"]),
                 "generated_sha256": records.digest(record["archive"]["files"])}
        ctx.save("draft", ready)
        ctx.name()
        progress = ex._progress(ctx.config)
        progress[pair.DRAFT] = {"ready": ready}
        reseal(ctx, progress)
    _ready_event(ctx.job_dir, ready)
    return {"outcome": "ready", **ready}


def _importable(state):
    if pair.role(state.config) != "main":
        return "Only the main job of a pair imports a draft"
    if state.checkpoint is None:
        return ("The import needs the frozen contract (seal_contract first): nothing of the draft job reaches this "
                "job before its tests are fixed")
    found = pair.import_state(state)
    if found is not None:
        return "This job's import of its draft is made (" + str(found.get("outcome")) + "); it is made once"
    if state.progress["author_attempts"]:
        return "An author of this job has written already: a draft is imported before any author call"
    if ledger.candidate(state) is not None:
        return "This job has a candidate of its own already: a draft is imported before any"
    return None


def _draft(config):
    """The draft job's ready candidate, checked: ``(ready, record, archive)`` with what the draft
    job sealed (pair.draft_ready), the candidate's record and the directory of its archive; or
    ``(None, why)`` when there is none to take. ``why`` is no_candidate (the draft job sealed no
    ready candidate) or mismatch: the draft job is not this job's partner under the same owner,
    was made for another commit, manifest or selection, its progress is not what its checkpoint
    sealed, or its candidate is not what it sealed (its archive is verified against its record,
    file by file, and holds no link: ledger.archived)."""
    other = pair.partner(config)
    try:
        theirs = ex._read(other["job_dir"] / "config.json")
        state = read_state(theirs)
        ledger.check_progress(state)  # the progress its checkpoint sealed, not one written since
        ready = pair.draft_ready(state)
        if ready is None:
            return None, "no_candidate"
        if (Path(theirs["job_dir"]).resolve() != other["job_dir"].resolve() or pair.role(theirs) != "draft"
                or pair.partner(theirs)["job_id"] != config["job_id"]
                or theirs.get("owner_profile") != config.get("owner_profile")
                or any(theirs.get(key) != config.get(key) for key in ("base_commit", "manifest", "size_measurement"))
                or theirs["selection"] != config["selection"]):
            return None, "mismatch"
        record, archive = ledger.archived(other["job_dir"], state.history, ready["candidate_id"], state.progress)
        if records.digest(record["archive"]["files"]) != ready["generated_sha256"]:
            return None, "mismatch"
    except (OSError, ValueError, KeyError, TypeError):  # unreadable, changed or incomplete records
        return None, "mismatch"
    return ready, record, archive


def _sealed_ready(config):
    """Whether the draft job's progress, as it is on disk, says ready: read while the import waits,
    where the draft job's public record is not final yet or says something else (a worker that
    died between the seal and the record). _draft checks what is found against the checkpoint."""
    try:
        theirs = ex._read(pair.partner(config)["job_dir"] / "config.json")
        return bool((ex._progress(theirs).get(pair.DRAFT) or {}).get("ready"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _await(ctx):
    """Wait until the draft job is ready and return None, or why it will not be (unavailable's
    ``why``): its record says it failed, was cancelled or is paused (held by its owner, or waiting
    for one), or the wait's time is over (WAIT_SHARE of the run time this job has left). What the
    draft job sealed decides before what its record says: a draft that is sealed as ready is
    taken whatever became of its job afterwards. A cancellation of this job and its deadline end
    the wait as they end any step; the owner's hold is taken here, between two looks, so the call
    ends stopped and a resumed job calls it again."""
    from .. import job_runner
    config, other = ctx.config, pair.partner(ctx.config)
    if config.get("fork_of"):
        # A fork is a copy for trying things, and the draft job is its source job's: the fork takes a
        # draft that is ready now, and neither waits for the draft job nor ends it (_unavailable).
        status = (pair.partner_status(config) or {}).get("status")
        return None if status == pair.READY or _sealed_ready(config) else "fork"
    until = time.monotonic() + WAIT_SHARE * max(0.0, ex._deadline(config) - time.time())
    try:
        controller = pair.controller(config)
    except (OSError, ValueError, KeyError):
        return "mismatch"
    said, looks = False, 0
    while True:
        # This job's own stop first: a hold of the pair is written for the main job before the draft job,
        # so a draft job that took it at once is found paused only after this job's hold is there to take.
        ex._guard(config)
        if job_runner.holding(ctx.job_dir):  # the owner's hold: taken as between two steps (the call ends stopped)
            job_runner._held(read_state(config))
        try:
            # Its record as it is, and every so often as a status read settles it (a worker that is gone).
            record = controller.status(other["job_id"]) if looks % RECONCILE == 0 else pair.partner_status(config)
        except (OSError, ValueError, KeyError, RuntimeError):
            record = None  # its record is being replaced: read again
        looks += 1
        status = (record or {}).get("status")
        if status == pair.READY or (status in ex.TERMINAL and _sealed_ready(config)):
            return None
        if status in GONE:
            return GONE[status]
        if status in ex.ENDED:
            return "mismatch"  # a draft job never ends any other way
        if time.monotonic() >= until:
            return "timed_out"
        if not said:
            said = True
            ex._event(ctx.job_dir, "restoring", "The contract is sealed. Waiting for the draft job ("
                      + other["job_id"] + ") to finish the first implementation.", event_codes=["draft_awaited"])
        # The wait can be long, and the job's worker is in it: the owner's queries are answered meanwhile,
        # as while a controller round asks its agent (a call that changes the job waits for the import).
        job_runner.serve(config, beside=True)
        time.sleep(POLL)


def _usage(job_dir):
    """What a job's author calls reported they used, as a ledger record keeps it."""
    calls = ex.author_usage(job_dir)
    return {"calls": len(calls), "tokens": sum(item["tokens"] for item in calls if type(item.get("tokens")) is int)}


def _sealed(ctx, outcome, **fields):
    """Seal how the import ended in the job's progress (pair.IMPORT) and return the tool's result."""
    progress = ex._progress(ctx.config)
    progress[pair.IMPORT] = {**(progress.get(pair.IMPORT) or {}), "outcome": outcome, "operation": ctx.operation,
                             **fields}
    reseal(ctx, progress)
    return {"outcome": outcome, **fields}


def _unavailable(ctx, why):
    """End an import that takes no draft (``why``): the draft job stops for good where it has not
    ended (what it wrote stays; a paused one would wait for an owner who has no use for it), the
    job says so and seals the outcome, which is final."""
    config, job_dir, other = ctx.config, ctx.job_dir, pair.partner(ctx.config)
    # No author of this job has written (_importable), so whatever its workspace holds was copied there by
    # an import that did not get as far as its save: this job's own author does not start on it.
    if (job_dir / "authoring").is_dir():
        try:
            stages.clear_drafts(job_dir / "authoring")
        except OSError:
            pass  # what cannot be removed is refused in words where the job's own author call starts
    status = (pair.partner_status(config) or {}).get("status")
    if status not in ex.ENDED and not config.get("fork_of"):  # a fork ends nothing of its source job's pair
        try:  # a draft job this one no longer waits for stops spending
            pair.controller(config).cancel(other["job_id"], with_main=True)
        except (OSError, ValueError, KeyError, RuntimeError, ex.JobStopped) as error:
            # One that was not reached writes on for nobody: this job's record names it.
            ex._event(job_dir, "restoring", "The draft job of this pair (" + other["job_id"] + ") did not take the "
                      "cancel (" + type(error).__name__ + "); cancel it by its id.", event_codes=["draft_not_reached"])
    ex._event(job_dir, "restoring", "No draft is imported (" + why + "): this job writes the first implementation "
              "itself.", event_codes=["draft_unavailable"])
    return _sealed(ctx, "unavailable", why=why, draft={"job_id": other["job_id"], "status": status})


@tool("import_draft", "rewrite", "In the main job of a pair, once its contract is sealed: wait for the draft job's "
      "first implementation and take it as this job's first candidate. The draft's files are checked against what "
      "the draft job sealed, put into this job's own workspace, measured against the original and integrated as a "
      "save of an author's drafts is; this job verifies them itself, and nothing the draft job observed is "
      "evidence. Outcomes: imported (the job has its first candidate), rejected (the save refused the files: "
      "rejected_paths for what integration refused, original_overlap for drafts over the owner's limits; the "
      "drafts stay for an implement call), unavailable (the draft job failed, was cancelled, is paused, took too "
      "long or does not match: this job writes the first implementation itself). Made once. By hand it is "
      "refused while the draft job has not ended; a fork takes a draft that is ready and ends nothing.",
      requires=_importable, effects="write_state")
def import_draft(ctx):
    config, job_dir, other = ctx.config, ctx.job_dir, pair.partner(ctx.config)
    started = time.monotonic()
    list_beside_draft(ctx)  # a local pair: what its gates lost while the draft job worked, before the wait for it
    why = _await(ctx)
    found = _draft(config) if why is None else (None, why)
    if found[0] is None:
        return _unavailable(ctx, found[1])
    ready, record, archive = found
    from .. import source_reference
    draft = {"job_id": other["job_id"], "candidate_id": ready["candidate_id"], "scopes": ready["scopes"],
             "files": ready["files"], "generated_sha256": ready["generated_sha256"]}
    reason = "The first implementation written by the draft job " + other["job_id"]
    authoring = job_dir / "authoring"
    # The job's own workspace holds its own contract, knowledge and verifier paths, and no draft: no author
    # of this job has written (what an interrupted import left there is replaced). Into it go the draft's
    # generated files and nothing else of the draft job.
    _drafts(authoring, "The job's authoring workspace")
    keep_drafts(ctx, False)
    unchanged_worktree(ctx, ctx.checkpoint)
    stages.clear_drafts(authoring)
    for name in sorted(record["archive"]["files"]):
        (authoring / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive / name, authoring / name, follow_symlinks=False)
    if stages.generated_files(authoring) != record["archive"]["files"]:
        # Changed while they were copied: a draft that is not what its job sealed, as any other mismatch.
        # Nothing of this job's own evidence is wrong, so it goes on and writes by itself.
        return _unavailable(ctx, "mismatch")
    # What the report says of the code's making: the draft job's author calls and what they were lent.
    reference = ctx.save("draft_import", {
        "draft_job_id": other["job_id"], "candidate_id": ready["candidate_id"], "scopes": ready["scopes"],
        "files": record["archive"]["files"], "generated_sha256": ready["generated_sha256"],
        "author_usage": _usage(other["job_dir"]), "lending": source_reference.granted(other["job_dir"]),
        "imported_at": ex._now()})
    ctx.name()
    # Saved as an author's drafts are: measured against the original under the owner's setting, integrated,
    # committed and archived as the job's first candidate. It counts as the job's first implementation:
    # one author attempt of mode initial. The import is sealed in the same checkpoint, whichever way the
    # save ends, with its outcome still open: a worker that dies before the outcome is sealed below
    # leaves an import that is made (pair.import_state reads the outcome from the job).
    progress = ex._progress(config)
    progress["author_attempts"] += 1
    attempt = number(ctx)
    # It names the operation from here on, as the sealed outcome does (_sealed): a reader of the journal
    # tells this call's line from an earlier one that waited and was stopped (strategies.advice._imported).
    progress[pair.IMPORT] = {"outcome": "pending", "operation": ctx.operation, "draft": draft, "attempt": attempt,
                             "artifact": reference["id"]}
    ex._event(job_dir, "restoring", "Importing the draft job's first implementation (" + str(ready["files"])
              + " files), without invoking an author.", attempt=attempt)
    result = save(ctx, "author", reason, progress, mode="initial", draft=draft)
    waited = round(time.monotonic() - started, 1)
    attempt_dir = job_dir / "attempts" / str(result["attempt"])
    if result["outcome"] == "rejected":
        rejection = ex._read(attempt_dir / "rejection.json")
        paths = sorted({path for paths in (rejection.get("categories") or {}).values() for path in paths})
        ex._event(job_dir, "restoring", "The imported draft was refused (" + ", ".join(result["codes"]) + ", "
                  + str(len(paths)) + " paths named): an implement call follows on these drafts.",
                  event_codes=["draft_rejected"])
        return _sealed(ctx, "rejected", attempt=result["attempt"], reason=result["reason"], codes=result["codes"],
                       rejected_paths=paths, draft=draft, waited_seconds=waited,
                       **({"original_overlap": result["original_overlap"]} if "original_overlap" in result else {}))
    integration = ex._read(attempt_dir / "rewrite-integration.json")
    protected = sorted(integration.get("ignored_generated_files") or [])
    # Known without running a check, as after any save: what this job's checks import and the draft does not
    # provide (the draft job's authors were not told of the main job's designed tests).
    missing = {"missing_imports": result["missing_imports"]} if result.get("missing_imports") else {}
    ex._event(job_dir, "restoring", "The draft job's first implementation is this job's " + result["candidate_id"]
              + " (" + str(ready["files"]) + " files, " + str(len(protected)) + " left out where the verifier provides "
              "its own" + (", " + str(missing["missing_imports"]["modules"]) + " modules its checks import are missing"
                           if missing else "") + "). It is compared next.", event_codes=["draft_imported"])
    return _sealed(ctx, "imported", candidate_id=result["candidate_id"], attempt=result["attempt"], draft=draft,
                   protected=protected, **missing, waited_seconds=waited,
                   # The draft's files for what this job kept or left out at the end of its freeze (authoring.save).
                   **({"left_out_settled": result["left_out_settled"]} if result.get("left_out_settled") else {}))


# What a trial says of a benchmark function that time or instability kept from being a criterion
# (performance._criterion's reasons and a trial's own): two runs of the original differed too much, a call or
# the file's run took too long, the slowed arm's run did not end in its time, the batch's time was over. No
# judgement of the code is in any of them: on a machine that two jobs share they are what load decides.
# (Not among them: a workload that does not notice its leaf slowed, a function that raises.)
_LOST_BENCHMARK = ("too_noisy", "too_slow", "slowed_run_stopped", "budget_exhausted")
# A line by which a refused benchmark file says why one of its functions is no criterion
# (performance.explained): "<function>: <code>: <sentence>".
_FUNCTION_LINE = re.compile(r"[^\s:]+: (\w+): ")


def _lost(config):
    """The decisions the gates of ``config``'s freeze lost to time or to instability, as
    ``(tool of the freeze, {"gate", "item", "reason"})``, read from the records the job writes:

    - ``baseline``: a check of the original that ran into its time limit or did not show the same
      in every run, by its number in the job's record (the sealed baseline's rows).
    - ``design``: a designed test file that passed on the original and was dropped all the same,
      because it was not light (``not_light``) or its repeated runs differed
      (``not_repeated_identically``), by its capability and the round (designed-tests.json's
      ``rejected``). A file that did not pass on the original is none of these, whatever else its
      reasons say: such a file is not run twice, so it always carries ``not_repeated_identically``
      beside ``not_passing_on_original`` (leaf_test_validity.test_problems), and a file that is
      not light is not run twice either. That one failed, which is a judgement.
    - ``baseline`` also: a designed test file that the capture after its design took out again
      because its check ran out of its time there or did not show the same in every run
      (execution._drop_failing: a rejection of round "baseline" that says how the file ended).
      While such a file stayed in the baseline it was listed as a row of it, above; the row went
      with the file, and the decision is the same one. By its capability and the round.
    - ``performance``: a benchmark function whose trial said one of _LOST_BENCHMARK: in a refused
      file by the line that says so (``rejected`` entries of a performance file; the capability and
      the round), in a kept file by its case of the performance contract (``criterion`` false
      with that ``reason``; the case's id).

    What cannot be read lists nothing."""
    from ..repair_policy import unstable_checks
    job_dir, found = Path(config["job_dir"]), []
    try:
        baseline = ex._read(job_dir / "baseline-result.json")
        results = ex.checks_api._load_baseline(Path(baseline["original_baseline_path"])).get("results", [])
    except Exception:  # no baseline that can be read: nothing of it is listed
        results = []
    unstable, flaky = unstable_checks(results, [])
    for row in results:
        name = row.get("name") if isinstance(row, dict) else None
        reason = ("timed_out" if isinstance(row, dict) and row.get("status") == "timed_out" else
                  "unstable_output" if name in unstable else "flaky" if name in flaky else None)
        if reason:
            found.append(("capture_baseline", {"gate": "baseline", "item": ex._check_number(name, config) or ex.UNNUMBERED,
                                               "reason": reason}))
    try:
        rejected = ex._read(job_dir / "designed-tests.json").get("rejected")
    except (OSError, ValueError):
        rejected = None
    for test in rejected if isinstance(rejected, list) else []:
        if not isinstance(test, dict):
            continue
        reasons = [code for code in test.get("reasons") or [] if isinstance(code, str)]
        item = str(test.get("capability")) + ", round " + str(test.get("round"))
        if test.get("round") == "baseline" and test.get("ended") in ("timed_out", "varied"):
            found.append(("capture_baseline", {"gate": "baseline", "item": item, "reason": (
                "timed_out" if test["ended"] == "timed_out" else "unstable_output" if test.get("printed") else "flaky")}))
            continue
        if test.get("performance"):
            # Only where the trial refused the file (the two codes it gives one): a reviewer's sentences are free text.
            for line in reasons[1:] if reasons[:1] in (["no_performance_criterion"], ["benchmark_not_a_criterion"]) else ():
                said = _FUNCTION_LINE.match(line)
                if said and said.group(1) in _LOST_BENCHMARK:
                    found.append(("design_leaf_tests", {"gate": "performance", "item": item, "reason": said.group(1)}))
        elif "not_passing_on_original" not in reasons:
            lost = "not_light" if "not_light" in reasons else (
                "not_repeated_identically" if "not_repeated_identically" in reasons else None)
            if lost:
                found.append(("design_leaf_tests", {"gate": "design", "item": item, "reason": lost}))
    try:
        from ..performance import CONTRACT
        files = ex._read(job_dir / CONTRACT).get("files")
    except (OSError, ValueError):
        files = None
    for kept in files if isinstance(files, list) else []:
        for case in kept.get("cases") or [] if isinstance(kept, dict) else []:
            if isinstance(case, dict) and case.get("criterion") is False and case.get("reason") in _LOST_BENCHMARK:
                found.append(("design_leaf_tests", {
                    "gate": "performance", "item": str(case.get("id")) + " (" + str(kept.get("capability")) + ")",
                    "reason": case["reason"]}))
    # A run on the original that ended twice as a stopping signal ends one (check_executor.twice_if_stopped):
    # whatever its gate then made of it (a check that failed, a benchmark that raised), it was stopped.
    from .. import check_executor
    for row in check_executor.reruns(config):
        if row.get("second") == "stopped" and row.get("side") == "original":
            # By what is known of the run: a measurement's, or a check's (the capture of the baseline, a knockout
            # or the trial of a designed test: the record does not keep which step ran it, so none is named).
            found.append((None, {"gate": "performance" if row.get("gate") == "performance" else "check",
                                 "item": str(row.get("item")), "reason": "stopped_twice"}))
    return found


def _made(config):
    """Whether the draft job of ``config``'s pair exists. A submission that could not make it says
    so (``pair_not_made``) and leaves no directory of it, while the main job's own record still
    names the job it was to be."""
    return pair.partner(config)["job_dir"].is_dir()


def list_beside_draft(ctx):
    """Once, when the main job of a local pair has sealed and takes its draft: write the decisions
    its gates lost to time or to instability while the draft job was still working (pair.BESIDE,
    read by beside_draft for the delivery's result) and say them in an event
    (``beside_draft_job``). Load makes no gate accept something wrong; it removes criteria (a
    check that timed out, a test that did not repeat, a noisy benchmark is no criterion), and
    this list is what lets a reader tell such a gap from a real one.

    A decision counts where the step of the freeze that made it began before the draft job
    stopped working: the start of the step's first call that ran, in the job's journal (a
    refused call started nothing, and a later call of a step adds to what the first began),
    against the time of the draft job's last event, where its record says that it has ended or
    is paused (a paused job works no more than an ended one). Nothing is listed, and no record
    is written, where no draft job was made (_made): nothing worked beside this job. A report:
    nothing that goes wrong here stops the import."""
    config, job_dir = ctx.config, ctx.job_dir
    if (pair.role(config) != "main" or not pair.here(config) or (job_dir / pair.BESIDE).exists()
            or not _made(config)):
        return
    try:
        from . import read_journal
        started = {}
        for entry in read_journal(job_dir):
            if (entry.get("kind") == "op" and entry.get("status") != "blocked"
                    and isinstance(entry.get("started_at"), str)):
                started.setdefault(entry.get("tool"), entry["started_at"])
        theirs = pair.partner_status(config) or {}
        events = [event.get("time") for event in theirs.get("events") or [] if isinstance(event, dict)]
        ended = events[-1] if theirs.get("status") in ex.TERMINAL and events and isinstance(events[-1], str) else None
        decisions = [item for tool, item in _lost(config)
                     if ended is None or tool not in started or started[tool] < ended]
        records.write_json(job_dir / pair.BESIDE, {"schema_version": 1, "draft_ended": ended, "decisions": decisions})
    except Exception:  # a report: the import goes on
        return
    if decisions:
        counts = {}
        for item in decisions:
            counts[item["gate"]] = counts.get(item["gate"], 0) + 1
        # In the phase of the import's own events, which follow it: the job's public phase does not go back and forth.
        ex._event(job_dir, "restoring", "While the draft job of this local pair was working on the same machine, the "
                  "gates of this job's freeze lost " + str(len(decisions)) + (" decision" if len(decisions) == 1 else
                  " decisions") + " to time or to instability (" + ", ".join(
                      str(count) + " of the " + gate for gate, count in sorted(counts.items())) + "): each is listed "
                  "in the result (pair.beside_draft), and none is a judgement of the code.",
                  event_codes=["beside_draft_job"])


def beside_draft(config):
    """The decisions the gates of a local pair's main job lost to time or to instability while its
    draft job was still working (pair.BESIDE in the job's directory: ``{"decisions": [...]}``), as
    the job listed them: ``[{"gate", "item", "reason"}]``, in the order they were found; [] where
    none was, and for a record that cannot be read (a list that is only a report never fails a
    delivery)."""
    try:
        found = ex._read(Path(config["job_dir"]) / pair.BESIDE).get("decisions")
    except (OSError, ValueError):
        return []
    return [item for item in found if isinstance(item, dict)] if isinstance(found, list) else []


def session_commands(config):
    """What the sessions of a local pair's two jobs did with processes, read once when its main job
    (``config``'s) delivers (nanolize.session_commands.read): how many sessions and shell commands
    were read and which of them list or inspect processes, stop processes by name or pattern, or
    signal a process id, in which session of which role. The command texts stay in the job's own
    directory (session_commands.RECORD); the job says the counts in an event
    (``session_commands_read``). A report, never a gate: whatever keeps the records from being
    read is said in ``not_read``, and the delivery goes on."""
    from .. import session_commands as reading
    job_dir = Path(config["job_dir"])
    counts = dict.fromkeys(reading.CLASSES, 0)
    try:
        jobs = {"main": config}
        if _made(config):  # a draft job that was never made has no sessions
            jobs["draft"] = ex._read(pair.partner(config)["job_dir"] / "config.json")
        found, record = reading.read(jobs)
        records.write_json(job_dir / reading.RECORD, record)
        for hit in record["hits"]:  # every hit, also those of rows the result only counts as omitted
            counts[hit["class"]] += 1
    except Exception as error:  # a report: nothing that goes wrong in it ends a delivery
        found = {"sessions": 0, "commands": 0, **{kind: [] for kind in reading.CLASSES},
                 "not_read": ["the sessions' commands could not be read (" + type(error).__name__ + ")"]}
    ex._event(job_dir, "verifying", "The shell commands the sessions of both jobs of this local pair ran were read "
              "once: " + str(found["sessions"]) + " sessions, " + str(found["commands"]) + " commands; "
              + str(counts["list"]) + " list or inspect processes, " + str(counts["signal_by_name"])
              + " stop processes by name or pattern, " + str(counts["signal_by_id"]) + " signal a process id "
              "(result: pair.session_commands)." + (" Not everything could be read." if found.get("not_read") else ""),
              event_codes=["session_commands_read"])
    return found


MAX_RERUNS_LISTED = 50  # second runs the result lists one by one; the rest is counted


def second_runs(config):
    """What the delivery of a local pair says of the runs that were started a second time because the
    first ended as a stopping signal ends one (check_executor.twice_if_stopped), of both jobs:
    ``main`` and ``draft``, each ``{"original": n, "candidate": n}`` (how many such runs on which
    side), and ``runs``, each with its job, side, gate, the check by its number, the signal and
    how the second run ended (at most MAX_RERUNS_LISTED; ``omitted`` counts the rest). Read from
    what each job kept itself, so it holds whether or not an event could be written. A candidate
    that passed a check only on its second run is in plain sight here."""
    from .. import check_executor
    found, listed = {}, []
    for name, job in (("main", config), ("draft", {"job_dir": str(pair.partner(config)["job_dir"])})):
        rows = check_executor.reruns(job)
        found[name] = {side: sum(row.get("side") == side for row in rows) for side in ("original", "candidate")}
        listed += [{"job": name, **{key: row.get(key) for key in ("side", "gate", "item", "signal", "second")}} for row in rows]
    return {**found, "runs": listed[:MAX_RERUNS_LISTED],
            **({"omitted": len(listed) - MAX_RERUNS_LISTED} if len(listed) > MAX_RERUNS_LISTED else {})}


def local_result(config):
    """What the delivery result of a local pair's main job says of the pair (``result["pair"]``):
    ``place`` ("here": both jobs ran, and checked, on this machine), ``processes`` (how their
    sessions were kept from each other's processes: "isolated" or "by_instruction"),
    ``draft_job_id`` (None where the submission could not make the draft job: this job then wrote
    the first implementation itself, and nothing ran beside it), ``beside_draft`` (beside_draft),
    ``second_runs`` (second_runs), ``session_commands`` (session_commands) and ``warnings`` (what
    the submission found of the machine, sentences). So that nobody reads the evidence of such a
    run as a cluster pair's: its gates ran on the machine the draft job's sessions and checks used.

    None for every other job: a single job, a draft job, and the main job of a pair that checked
    on a compute node, whose result is what it always was."""
    if pair.role(config) != "main" or not pair.here(config):
        return None
    record = config[pair.KEY]
    return {"place": pair.HERE, "processes": record.get(pair.PROCESSES),
            "draft_job_id": record["partner_job_id"] if _made(config) else None,
            "beside_draft": beside_draft(config), "second_runs": second_runs(config),
            "session_commands": session_commands(config),
            "warnings": [said for said in record.get(pair.WARNINGS) or [] if isinstance(said, str)]}


def ledger_record(state):
    """The ledger's record of the draft a main job took (the artifact draft_import): the draft job,
    its candidate, scopes and files, what its authors used and what they were lent. Only for an
    import that is sealed (imported, or refused with its drafts kept for the call that follows):
    an artifact that an interrupted import left, or one of a draft that was not taken, is no
    record of the delivered code's making. None otherwise."""
    found = pair.import_state(state)
    if not found or found.get("outcome") not in ("imported", "rejected") or not found.get("artifact"):
        return None
    return ledger.get(state.job_dir, state.history, found["artifact"])
