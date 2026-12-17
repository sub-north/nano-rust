# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job does with a finished performance comparison.

performance.py measures: its record of one comparison (performance.compare) names every benchmark
with its file, its function and its designer's sentence, and keeps every sample. That record is the
owner's. This module is everything a job makes of it, and it decides who reads what:

- the tool's answer, the journal and the controller read ids, capabilities, counts and
  percentages (``result``), never a file, a function or a sentence;
- the author of a performance repair, and of an optimization of code whose comparison failed,
  reads, for each benchmark its implementation failed, the id,
  the capability, the designer's one sentence and how much slower its code ran (``author_feedback``),
  never the file, the function, an input, a count's asserted number or a time of the original. The
  sentence may go to an author because it was held, when its file was accepted, to what such a sentence
  may say: bounded plain text that names no test and no place (leaf_test_design._sentence_reasons);
- the author of a behavior repair reads the same of the count criteria its code failed, and of
  those alone (``counted_feedback``): a count file runs with the behavior checks (performance.py),
  so what it showed is known while the behavior is still repaired, before anything is timed;
- the delivered result, the report and the run page read numbers and enums (``public``,
  ``public_view``, ``attempt_summary``), among them for how many timed criteria the processor time
  decided and not the seconds that passed: there a candidate is not held to the time it waits;
- acceptance reads which gap the record leaves (``gap``, ``gap_detail``), and neither is ever a
  failure of the job. A record that passed leaves none. GAP: criteria failed, the candidate is
  slower than allowed. The owner decided that a candidate that keeps the behavior and is slower
  is delivered with that said, not withheld. UNMEASURED: no criterion passed or failed, and
  something should have been measured against the candidate. There a job of scope "declared" is
  judged claim by claim (``unsettled``): a claim nothing of which is to be measured in this job
  (its capability is not in the edition, or is kept as the original's) leaves no gap, nor does
  one the job has no way to measure where the plan showed that before the job was submitted. So
  a project that lists such claims is not worse off than one that lists none.

A job of scope "declared" (performance.py) measures what the project itself declares, and its
records speak by claim. A claim is the owner's: the words of the project's own documents and one
sentence about the work. So the same rule holds for it as for a benchmark: the tool's answer and
the controller read a claim's id, capability, device and how it ended (``claim_outcomes``), the
delivered result, the report and the run page, which are the owner's, also its source and its
sentence (``claim_rows``), and an author reads nothing of a claim at all. A project that declares
no performance has nothing to be held to: such a job is ``not_declared`` (``established``), which
is no gap (``missed``), and no comparison is asked of it.

A job's manifest may also declare the project's own benchmark commands (command claims,
performance_commands). Their numbers are benchmarks of a record like the designed ones (kind
``command``), so every count and the gap include them, and a record lists the claims with the
figures of both sides (``commands``). The same rule holds: a tool's answer reads ids, names, enums
and numbers, the owner's views also the claim's sentence (``command_rows``), and an author reads of
a failed number its name, its direction and how much worse it came out. A record of the command
claims alone, made for a candidate whose behavior comparison left gaps, is information: it says so
in every view (``behavior``: UNVERIFIED), its status is ``inconclusive`` (performance.compare), so
it is never an acceptance and asks for no repair, its gap is one no tool closes while the behavior
has gaps (job_tools.acceptance.closable), and it is no comparison of that candidate once it is
accepted (``waiting``).

A record counts for a candidate only while it is evidence of its code (job_tools.ledger.current: the
record bound to it, and in a controller job that of another candidate with the same files), so there
is no rule here about candidates: a candidate with new code simply has no record yet. A job whose owner did not
turn performance acceptance on has no record of this kind, and every function that takes the job's
configuration answers None for it, so that such a job writes and says nothing about performance.
"""
from __future__ import annotations

import math
import re

from . import languages, performance, performance_claims, performance_commands, prompts

GAP = "performance_not_preserved"  # the delivery gap of criteria that failed; never a failure (job_tools.acceptance)
UNMEASURED = "performance_not_measured"  # ... of what should have been measured and was not, or decided nothing
GAPS = (GAP, UNMEASURED)  # a delivery has at most one of them (gap)
FAILED = ("slower", "error", "timed_out")  # the statuses of a criterion that fail its record
MEASURED = ("passed", "failed", "inconclusive")  # the statuses of a record whose benchmarks ran
NOT_DECLARED = performance.NOT_DECLARED  # the project declares no performance: nothing was held, and that is no gap
UNVERIFIED = performance.UNVERIFIED  # a record's ``behavior``: it measured the command claims of code whose behavior has gaps
MEASURED_KINDS = ("time", "command")  # the kinds of benchmark whose failed criterion has a measured difference
STATUSES = (*MEASURED, "no_criteria", "not_measured", NOT_DECLARED)  # what a public view says of a job's performance
# rewrite_progress.performance_acceptance. NOT_OWED: the project declares performance and nothing of it was owed a
# measurement in this job (every claim not applicable, or one the job had no way to measure and said so before it
# was submitted): nothing was held, and that is no gap (``gap``).
NOT_OWED = "not_applicable"
ACCEPTANCE = ("passed", "not_preserved", "not_established", NOT_DECLARED, NOT_OWED)
_ACCEPTED = {"passed": "passed", "failed": "not_preserved", NOT_DECLARED: NOT_DECLARED}  # a status as its word of ACCEPTANCE
CLAIM_STATUSES = ("measured", "not_measured")
CLAIM_OUTCOMES = ("passed", "slower", "error", "timed_out", "inconclusive")  # the worst of a claim's criteria
MAX_CLAIMS = 200  # the claims one view lists
MAX_QUOTE = 500   # characters of a claim's quoted words a page shows
PLACES = ("slurm", "local", "worker")
# The clock that decided a timed benchmark: the seconds that passed, or the processor time the
# workload used, which the kernel takes where the machine held processes up so much that the
# seconds of equal code differed by more than the tolerance (performance.py).
CLOCKS = ("wall", "processor")
LISTED = 20  # the failed benchmarks one feedback or one result lists, the slowest first
MAX_SENTENCE = 300  # characters of a designer's sentence an author is told
_ENUM = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_ERROR_TYPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,99}\Z")
_FILE = re.compile(r"[^\x00-\x1f\x7f\\]{1,300}\Z")  # a path a finding may name: one line, no backslash
_BENCHMARK = re.compile(r"perf-[1-9][0-9]{0,5}\Z")
_CLAIM = re.compile(r"[a-z0-9][a-z0-9-]{0,39}\Z")  # a claim's id, as the owner's setting and the manifest take one
_NUMBER = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")    # the name of a number of a command claim
# Why a command claim's criterion ended ``error``. ``build_failed``: its benchmark program did not build on the
# candidate (performance_commands: a claim with a build), which is no run of the command. ``over_limit``: the
# candidate's run was ended for a limit of processes, of memory or of time.
COMMAND_ERRORS = ("command_failed", "number_not_found", "output_truncated", "not_positive", "build_failed", "over_limit")
NUMBER_STATUSES = ("passed", "slower", "error", "timed_out", "inconclusive", "measured", "not_measured")
MAX_COMMANDS = performance_commands.MAX_COMMANDS


def status(record):
    """What ``record`` (a comparison's, or None for none) establishes, as every view names it: the
    record's own status when its benchmarks ran, the contract has no criterion or the project
    declares no performance, and "not_measured" for no record and for one that says why nothing ran.

    A record of the command claims alone (``unverified``) establishes nothing either way,
    whatever status it gives itself: "inconclusive". performance.compare writes it so; a record
    that a job of the first version with command claims left in its ledger says "passed" or
    "failed", and no reader of this function takes that for an acceptance or a failure."""
    found = (record or {}).get("status")
    if found in ("passed", "failed") and unverified(record):
        return "inconclusive"
    return found if found in MEASURED or found in ("no_criteria", NOT_DECLARED) else "not_measured"


def established(config, record):
    """``status(record)`` for the job with ``config``: "not_declared" for a job whose project
    declares no performance (performance.undeclared), whatever record it has or lacks. Such a job
    is never asked for a comparison, so most of its candidates have none. And the other way round:
    a record that says "not_declared" is no comparison of a job whose project declares performance
    (no step of such a job makes one), so it establishes nothing there: "not_measured"."""
    if performance.undeclared(config):
        return NOT_DECLARED
    found = status(record)
    return "not_measured" if found == NOT_DECLARED else found


def missed(config, record):
    """Whether the comparison bound to a candidate (``record``, None for none) leaves a gap of
    performance (``gap``: GAP or UNMEASURED)."""
    return gap(config, record) is not None


def gap(config, record):
    """The gap that the comparison bound to a candidate (``record``, None for none) leaves, or None.

    None for a job without performance acceptance, for one whose project declares no performance
    (nothing was to be held) and for the draft job of a pair, which measures nothing: its main job
    holds the candidate (performance.measures).

    None where the record passed: every criterion that the contract has passed. That holds also
    where a claim beside those that passed should have been measured and was not (the design
    left it, its benchmark was too slow): the result lists that claim with its reason, and the
    job ends as it always did.

    GAP where the record failed: criteria ran slower than allowed, raised or were stopped.

    Every other record (no criterion, inconclusive, nothing measured) decided nothing, and the
    job's claims say, one by one, whether anything was owed (``unsettled``): UNMEASURED where a
    claim should have been measured against this candidate and was not, or was and decided
    nothing; None where every claim is not applicable, or cannot be measured as the plan showed
    before the job was submitted. A job that has no list to go by (it measures its leaves, scope
    "leaves"; its contract is not there or cannot be read) is held as it always was: UNMEASURED.
    So is a record of the command claims alone, of code whose behavior has gaps (``unverified``):
    it establishes nothing whatever it shows."""
    if not performance.measures(config):
        return None
    found = established(config, record)
    if found == "passed":
        return None
    if found == "failed":
        return GAP
    if unverified(record):
        return UNMEASURED
    owed = unsettled(config, record)
    return UNMEASURED if owed is None or owed["unmeasured"] or owed["undecided"] else None


def excused(row):
    """Whether ``row`` (a claim's row of a contract or a record) is of a claim that was owed no measurement:
    it is not measured, its ``way`` is "none" (the plan's answer when the job was submitted, kept with the job)
    and its reason is of the class ``not_applicable`` or ``cannot_measure``. The one rule that ``unsettled``
    judges by and that every view shows (``excused`` in a claim's public row)."""
    return (isinstance(row, dict) and row.get("status") == "not_measured" and row.get("way") == performance.WAYS[2]
            and performance.reason_class(row.get("reason")) in performance.REASON_CLASSES[:2])


def _listed(config, record):
    """(claims, commands) as the comparison ``record`` lists them where it ran or found no criterion,
    else as the job's contract does (compared with nothing: performance.claim_results,
    performance_commands.results), or None: the job is not of scope "declared", or it has no record
    that lists them and no contract that can be read."""
    if performance.scope(config) != "declared":
        return None
    if isinstance(record, dict) and status(record) in (*MEASURED, "no_criteria") and isinstance(record.get("claims"), list):
        return record["claims"], record.get("commands") if isinstance(record.get("commands"), list) else []
    try:
        contract = performance.contract(config["job_dir"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance((contract or {}).get("claims"), list):
        return None
    return performance.claim_results(contract, []), performance_commands.results(contract, [])


def unsettled(config, record):
    """The claims and the command claims (their ids, in the order they are listed) that should have
    been measured against the candidate of ``record`` and were not, or were and decided nothing:
    {"unmeasured": the ones the frozen contract has no criterion for, "undecided": the ones it has
    a criterion for that this comparison did not run or could not decide}. None for a job that
    has no list to go by (_listed).

    A claim is settled where it was compared and its criteria all passed or failed (a failure is
    the record's, and the gap GAP), and where the job said before it was submitted that it would
    not be measured and nothing was owed: its ``way`` is "none" (the plan's answer, kept with the
    job in its contract: what the review's receipt said of the claim) with a reason of the class
    ``not_applicable`` (nothing of it is to be measured in this job) or ``cannot_measure`` (the
    job has no way to). It is that answer which decides, never the class of a reason the
    contract ends with: a reason that a trial found from the tree, and one a claim got when its
    capability left the edition after the contract was written, are of a claim the job set out
    to measure. Everything else is owed. ``unmeasured``: a claim the design or a trial left
    without a benchmark, one that is measured and has no criterion; no comparison changes those, since nothing
    changes a contract once it is sealed. ``undecided``: a claim with a criterion that the
    comparison did not run or left inconclusive, which another comparison may decide. (Whether a
    tool can still close the gap is read from the record's status, as it always was:
    job_tools.acceptance.closable.) A claim
    that names a command claim is judged by its own row, which follows the command's; a command
    claim no claim names is judged by its own."""
    listed = _listed(config, record)
    if listed is None:
        return None
    claims, commands = listed
    found, named = {"unmeasured": [], "undecided": []}, set()
    for row, state in zip(_stated(claims), claim_outcomes(_stated(claims))):
        if isinstance(row.get("command"), str):
            named.add(row["command"])
        if state["status"] == "not_measured":
            if not excused(row):
                found["unmeasured"].append(state["id"])
        elif not row.get("criteria"):
            found["unmeasured"].append(state["id"])
        elif not (state.get("compared") and state.get("outcome") in ("passed", *FAILED)):
            found["undecided"].append(state["id"])
    for row in command_rows(commands, sentences=False):
        if row["id"] in named:
            continue
        if row["status"] != "measured" or not row["criteria"]:
            found["unmeasured"].append(row["id"])
        elif not (row.get("compared") and row.get("outcome") in ("passed", *FAILED)):
            found["undecided"].append(row["id"])
    return found


# Why a comparison ran nothing although it was asked for: reasons that end once the candidate's
# other evidence is there, so such a record is no comparison of the candidate (see waiting).
NOT_YET = ("behavior_acceptance_pending", "size_not_measured")


def unverified(record):
    """Whether ``record`` is a comparison of the command claims alone, made for a candidate whose
    behavior comparison showed no failure and left gaps (performance.compare with ``verified``
    false): it says what the project's own command showed of code whose behavior was not fully
    verified, and nothing of a designed benchmark."""
    return isinstance(record, dict) and record.get("behavior") == UNVERIFIED


def waiting(record):
    """Whether the candidate still has no comparison of its own: no record is bound to it, or the one
    that is says only that nothing ran because the evidence it needs was not there yet (the tool was
    called before the candidate's behavior was accepted, or before its size was measured). Such a
    record must not stand for the measurement once the evidence is there; a record that says why
    nothing can be measured at all (no contract, a contract that cannot be read) does. Nor does a
    record of the command claims alone (``unverified``) stand for a candidate that is accepted now:
    its designed benchmarks were never measured."""
    return record is None or (status(record) == "not_measured" and record.get("reason") in NOT_YET) or unverified(record)


def gaps_alone(plan, report, passed, installation):
    """Whether what keeps a candidate from behavior acceptance are gaps alone: its full behavior
    comparison ``report`` shows no failure a repair would work on and no changed evidence, the
    owner's delivery checks passed (``passed``) and the ``installation`` did not fail, and still
    it is not accepted (rewrite_stages.checks_accepted: a retained check is unverified, a
    capability has no valid test). No repair replaces such a candidate for that, so it may be the
    one that is delivered, with those gaps."""
    from . import rewrite_stages as stages
    from .repair_policy import classify_verification_failures
    if not isinstance(report, dict) or report.get("verification_scope", "full") != "full" or not isinstance(installation, dict):
        return False
    decision = classify_verification_failures(plan, report)
    return (bool(passed) and not decision["repairable"] and not decision["unsafe"] and not decision["failed_checks"]
            and installation.get("status") in {"passed", "not_configured", "not_run"}
            and not stages.checks_accepted(plan, report, passed, installation))


def commands_owed(config, record, plan, report, passed, installation):
    """Whether a candidate that is not behavior-accepted is owed a measurement of the job's command
    claims: the job's manifest declares some, the candidate has no comparison yet (``record``: none,
    or one that only says the evidence was not there), its behavior comparison left gaps alone
    (``gaps_alone``), and the job's contract holds a number of a command claim that is a criterion.
    What job_tools.verify.observe_performance measures for such a candidate, so that what a
    policy asks for is measured."""
    if not performance.measures(config) or not performance.commands(config):
        return False
    if record is not None and not (status(record) == "not_measured" and record.get("reason") in NOT_YET):
        return False
    if not gaps_alone(plan, report, passed, installation):
        return False
    try:
        return bool(performance_commands.criteria(performance.contract(config["job_dir"])))
    except (OSError, ValueError, KeyError):
        return False


def _reason(record):
    """Why nothing was measured: the record's reason, as an enum."""
    reason = (record or {}).get("reason")
    return reason if isinstance(reason, str) and _ENUM.match(reason) else "not_measured"


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _percent(value):
    """A percentage as views show it (one decimal), None for anything that is no finite number."""
    return round(float(value), 1) if type(value) in (int, float) and math.isfinite(value) else None


def failed(record):
    """The criteria ``record`` failed (slower than allowed, a bound exceeded, raised or stopped at its
    time limit), the slowest first; the ones without a measured difference follow in the record's order."""
    found = [item for item in (record or {}).get("benchmarks") or []
             if isinstance(item, dict) and item.get("criterion") is True and item.get("status") in FAILED]
    return sorted(found, key=lambda item: -(_percent(item.get("slower_percent")) or float("-inf")))


def _ids(benchmarks):
    return [item["id"] for item in benchmarks if isinstance(item.get("id"), str) and _BENCHMARK.match(item["id"])]


def verdict(config, report):
    """What the repair policy reads of the comparison folded into ``report`` (its ``performance``):
    {"status", "failed"}, the status as status() names it and the ids of the failed criteria. None
    for a job that has performance acceptance off, whatever the report holds."""
    if not performance.enabled(config):
        return None
    record = report.get("performance") if isinstance(report, dict) else None
    return {"status": established(config, record), "failed": _ids(failed(record))}


def remembered(config, report):
    """The class by which accepted candidates are ranked before their size (rewrite_stages.remember):
    "passed", "failed" or "not_measured" (also an inconclusive measurement and a contract without a
    criterion: neither shows the candidate holding the original's performance). None when off."""
    found = verdict(config, report)
    return found and (found["status"] if found["status"] in {"passed", "failed"} else "not_measured")


def slower_by(record):
    """What a remembered candidate keeps of its comparison beside the class (rewrite_stages.remember):
    the criteria it failed, each with how much slower it ran ({id: percent}; None for one that has
    no such number: a count, an error, a time limit), and the criteria its comparison left
    inconclusive, with None too: nothing shows that the candidate held those, so their first
    decided reading on a later candidate is not that candidate's doing. A later candidate is told
    from it by this (worse)."""
    undecided = [item for item in (record or {}).get("benchmarks") or []
                 if isinstance(item, dict) and item.get("criterion") is True and item.get("status") == "inconclusive"]
    return {item["id"]: _percent(item.get("slower_percent"))
            if item["status"] == "slower" and item.get("kind") in MEASURED_KINDS else None
            for item in [*failed(record), *undecided] if _ids([item])}


def worse(config, report, remembered):
    """The criteria (ids) on which the candidate of ``report`` does worse than the remembered
    candidate ``remembered``: those it fails that the remembered one did not fail, and those both
    fail on which it is slower still by more than the benchmark's allowed difference, or cannot run
    at all where the remembered one only ran slower. An optimization that leaves such a criterion is
    undone, whether or not the remembered candidate held the original's performance: "it failed
    already" does not make a candidate that is slower again acceptable. A criterion the remembered
    candidate's comparison left without a number (a count, an error, one it could not decide) is
    not compared: failing it is then no worse, also where the code really got slower on it. Empty
    when the job does not judge performance, when there is no remembered candidate, and when the
    remembered one was never measured (nothing to tell it from)."""
    if not performance.enabled(config) or not remembered:
        return []
    now = failed(report.get("performance") if isinstance(report, dict) else None)
    if remembered.get("performance") == "passed":
        return _ids(now)
    before = remembered.get("slower")
    if remembered.get("performance") != "failed" or not isinstance(before, dict):
        return []
    tolerance, found = performance.settings(config)["tolerance_percent"], []
    for item in now:
        if item.get("id") not in before:
            found.append(item)
            continue
        was, new, allowed = before[item["id"]], _percent(item.get("slower_percent")), _percent(item.get("allowed_percent"))
        if was is None:
            continue  # it had no measured difference then (a count, an error, undecided): no worse
        if item["status"] != "slower" or new is None or (
                100 + new > (100 + was) * (1 + (tolerance if allowed is None else allowed) / 100)):
            found.append(item)
    return _ids(found)


def acceptance(record):
    """rewrite_progress.performance_acceptance for the comparison bound to the candidate."""
    return _ACCEPTED.get(status(record), "not_established")


def _finding(item):
    """One failed criterion as a result and an author's feedback both name it: how much slower for a
    timed one, else what happened (a count's bound, an error with its type, a time limit)."""
    slower = _percent(item.get("slower_percent"))
    # Of a command claim's number (performance_commands): which number of which claim, and which way is better.
    named = ({"command": item["command"], "number": item["name"], "direction": item["direction"]}
             if item.get("kind") == "command" and isinstance(item.get("command"), str) and _CLAIM.match(item["command"])
             and isinstance(item.get("name"), str) and _NUMBER.match(item["name"])
             and item.get("direction") in performance_commands.DIRECTIONS else {})
    if item["status"] == "slower" and item.get("kind") in MEASURED_KINDS and slower is not None:
        return {**named, "slower_percent": slower, "allowed_percent": _percent(item.get("allowed_percent")),
                **({"clock": item["clock"]} if item.get("clock") in CLOCKS else {})}
    if item["status"] == "slower":  # a count test: its reason says which way it failed
        reason = item.get("reason")
        return {"result": reason if reason in {"bound_exceeded", "cases_not_executed"} else "bound_exceeded"}
    if item.get("kind") == "command":  # the command failed, did not end, or its output lacks the number
        reason = item.get("reason")
        return {**named, "result": reason if item["status"] == "error" and reason in COMMAND_ERRORS else item["status"]}
    kind = item.get("error_type")
    return {"result": item["status"],
            **({"error_type": kind} if item["status"] == "error" and isinstance(kind, str) and _ERROR_TYPE.match(kind)
               else {})}


def _missing_file(item):
    """{"missing_file": path} for a count criterion that could not run because its test could not
    open a file of the project (performance._counted keeps what repair_policy.count_error lets an
    author see): a path from the top of the repository, for an author alone. {} otherwise."""
    path = item.get("missing_file")
    named = (item.get("status") == "error" and item.get("kind") == "count" and isinstance(path, str)
             and _FILE.match(path) and not path.startswith("/")
             and not any(part in {"", ".", ".."} for part in path.split("/")))
    return {"missing_file": path} if named else {}


def _build_told(item):
    """{"build": {"step", "places", "benchmark_places", "undefined_references"}} for a criterion of a command claim whose
    benchmark program did not build on the candidate, for an author alone: which step of the build
    did not pass, where the compiler placed its errors in files the author wrote (``places``: at
    most performance_commands.MAX_PLACES of {"where": file:line, "type": the compiler's word) and
    how many more it placed in the benchmark's own files (``benchmark_places``), which an author
    is not shown. It is what the comparison's tool put on the benchmark (``build_told``:
    job_tools.verify._built_told, by performance_commands.author_places), each field checked for
    its form here: another process may have written the record. {} for every other finding, and
    for a record that does not say."""
    told = item.get("build_told")
    # (A designed benchmark file of a compiled language that did not build on the candidate says the same of
    # itself, in the same form: its error's type is the word, and the kernel put the places on it.)
    if item.get("status") != "error" or "build_failed" not in (item.get("reason"), item.get("error_type")) \
            or not isinstance(told, dict):
        return {}
    places = []
    for place in told["places"] if isinstance(told.get("places"), list) else []:
        where = place.get("where") if isinstance(place, dict) else None
        name, _, line = where.rpartition(":") if isinstance(where, str) else ("", "", "")
        if _FILE.match(name) and not name.startswith("/") and not any(part in {"", ".", ".."} for part in name.split("/")) \
                and re.fullmatch(r"[1-9][0-9]{0,6}", line) and place.get("type") in ("error", "fatal error"):
            places.append({"where": where, "type": place["type"]})
    step, more, undefined = told.get("step"), told.get("benchmark_places"), told.get("undefined_references")
    return {"build": {**({"step": step} if type(step) is int and 1 <= step <= 1000 else {}),
                      "places": places[:performance_commands.MAX_PLACES],
                      "benchmark_places": more if type(more) is int and 0 <= more <= 10 ** 6 else 0,
                      # A linker names no line: how many of its lines said that a name is not defined, and no name.
                      **({"undefined_references": undefined} if type(undefined) is int and 1 <= undefined <= 10 ** 6 else {})}}


def _removed_told(item):
    """{"removed_before_build": [{"file", "reason"}], "removed_more": N} for a criterion of a command
    claim that did not pass, before whose build files were taken out of the candidate's tree, for
    an author alone: the author's own files among them (at most
    performance_commands.MAX_REMOVED_TOLD), each with why it went (one of
    performance_commands.REMOVED_REASONS: it lay at a path the original's build creates, or it is
    a compiled file the original does not hold with the same bytes at that path), and how many
    more went that are not named. A candidate's build or run that fails for a missing file fails
    in no workspace of its author, where the file is there: this says which files the measurement
    was made without. It is what the comparison's tool put on the benchmark (``removed_told``:
    job_tools.verify._built_told, by performance_commands.author_removed), each field checked for
    its form here: another process may have written the record. {} for every other finding, and
    for a record that does not say."""
    told = item.get("removed_told")
    if item.get("kind") != "command" or not isinstance(told, dict):
        return {}
    files = []
    for entry in told["files"] if isinstance(told.get("files"), list) else []:
        name, reason = (entry.get("file"), entry.get("reason")) if isinstance(entry, dict) else (None, None)
        if isinstance(name, str) and _FILE.match(name) and not name.startswith("/") \
                and not any(part in {"", ".", ".."} for part in name.split("/")) \
                and reason in performance_commands.REMOVED_REASONS and {"file": name, "reason": reason} not in files:
            files.append({"file": name, "reason": reason})
    files, more = files[:performance_commands.MAX_REMOVED_TOLD], told.get("more")
    more = more if type(more) is int and 0 < more <= 10 ** 9 else 0
    if not files and not more:
        return {}
    return {"removed_before_build": files, **({"removed_more": more} if more else {})}


def result(record, artifact):
    """compare_performance's answer for ``record``, saved as ``artifact``: the outcome, the counts and
    the failed criteria by id with their capability and how much slower they ran. No file, function
    or sentence: the journal and the controller read this."""
    if status(record) == "not_measured":
        return {"outcome": "not_evaluated", "reason": _reason(record), "artifact": artifact}
    if status(record) == NOT_DECLARED:  # nothing ran and nothing was to be held: no count says more
        return {"outcome": NOT_DECLARED, "artifact": artifact}
    summary, missed = record.get("summary") or {}, failed(record)
    place = (record.get("place") or {}).get("kind")
    return {"outcome": status(record), "artifact": artifact,
            **{key: _count(summary.get(key)) for key in ("criteria", "passed", "slower", "error", "timed_out",
                                                         "inconclusive", "widened", "not_criteria")},
            "failed": [{"id": item["id"], "capability": item.get("capability"), "kind": item.get("kind"),
                        **({"language": item["language"]} if _language(item.get("language")) else {}),
                        **_finding(item)} for item in missed[:LISTED]],
            "failed_total": len(missed), "place": place if place in PLACES else None,
            # The benchmarks whose file is of another language than Python, by that language.
            **({"languages": _languages(record)} if _languages(record) else {}),
            # Of a contract of scope "declared": how each claim ended, by id and enums.
            **({"claims": claim_outcomes(record["claims"])} if isinstance(record.get("claims"), list) else {}),
            # Of a contract with command claims: each claim's numbers with how they ended, in enums and percentages.
            **({"commands": command_rows(record["commands"], sentences=False, figures=False)}
               if isinstance(record.get("commands"), list) else {}),
            # The command claims alone were measured, of a candidate whose behavior comparison left gaps.
            **({"behavior": UNVERIFIED} if unverified(record) else {})}


_SOURCE = re.compile(r"[^\x00-\x1f\x7f\\]{1,%d}\Z" % performance_claims.MAX_FILE)  # the file a claim quotes: one line


def _claim_state(claim):
    """What every view says of how ``claim`` (a row of a record's or a contract's ``claims``) ended:
    its id, device and status and, where it has it, the reason; its ``way`` (performance.WAYS) and
    the ``command`` it names, where the row says them. The status ``measured`` says that a
    benchmark of the claim was frozen (timed on the original when the contract was frozen). Whether
    the candidate was measured against it is ``compared``, which only a comparison's row can say:
    a row of the contract is not compared, and a row written before there was the key is compared
    exactly when it has an outcome (only a comparison that ran gave one). ``gpus``
    is how many GPUs that measurement of the candidate used (1 for a compared claim of device
    "gpu", else 0), ``outcome`` what a compared claim's criteria showed, and ``uncompared`` why a
    comparison that ran left this claim's benchmark out. ``excused``: the claim was owed no
    measurement. None for a row that has no id or no status of a claim."""
    if not isinstance(claim, dict) or not isinstance(claim.get("id"), str) or not _CLAIM.match(claim["id"]) \
            or claim.get("status") not in CLAIM_STATUSES:
        return None
    device = claim.get("device") if claim.get("device") in performance.DEVICES else "cpu"
    measured = claim["status"] == "measured"
    compared = measured and (claim.get("compared") is True
                             or "compared" not in claim and claim.get("outcome") in CLAIM_OUTCOMES)
    reason, left = claim.get("reason"), claim.get("uncompared")
    way, command = claim.get("way"), claim.get("command")
    return {"id": claim["id"], "device": device, "status": claim["status"],
            # How the job measures it (performance.WAYS), and the command claim that does where it names one.
            **({"way": way} if way in performance.WAYS else {}),
            **({"command": command} if isinstance(command, str) and _CLAIM.match(command) else {}),
            # Owed no measurement: the plan said before the job was submitted that it would not be measured, for
            # a reason that excuses it (excused). A page tells such a claim from one the delivery owes.
            **({"excused": True} if excused(claim) else {}),
            **({"compared": compared} if measured else {}),
            "gpus": _claim_gpus(claim, compared, device),
            **({"reason": reason} if isinstance(reason, str) and _ENUM.match(reason) else {}),
            **({"outcome": claim["outcome"]} if compared and claim.get("outcome") in CLAIM_OUTCOMES else {}),
            **({"uncompared": left} if measured and not compared and isinstance(left, str) and _ENUM.match(left) else {}),
            # The language its benchmark files are written in, where they are of another than Python (a name of
            # the table of languages; put on the row by public, from the contract's files).
            **({"language": claim["language"]} if measured and _language(claim.get("language")) else {})}


def _claim_gpus(claim, compared, device):
    """How many GPUs the measurement of the candidate used for ``claim``: none where it was not compared; for a
    claim that a command claim measures, the GPUs that command declares (the record's row has them: an integer
    from 0 to 64, as a command's own row is read), whatever the claim's own ``device`` says; else 1 for a claim
    of device "gpu"."""
    if not compared:
        return 0
    own = claim.get("gpus")
    if isinstance(claim.get("command"), str) and type(own) is int and 0 <= own <= 64:
        return own
    return 1 if device == "gpu" else 0


def claim_outcomes(claims):
    """``claims`` (a record's, or a contract's) as a tool's answer and a controller read them: each
    claim's id, capability, device, status, whether the candidate was compared, GPUs used, reason
    and outcome (_claim_state). Ids, counts and enums: no source, no quoted words, no sentence."""
    found = []
    for claim in (claims if isinstance(claims, list) else [])[:MAX_CLAIMS]:
        state = _claim_state(claim)
        if state is not None:
            capability = claim.get("capability")
            found.append({**state, **({"capability": capability} if isinstance(capability, str) and len(capability) <= 200
                                      else {})})
    return found


def _text(value, limit):
    """``value`` on one line, at most ``limit`` characters; None for anything that is no text."""
    return " ".join(value.split())[:limit] if isinstance(value, str) and value.strip() else None


def _figure(value):
    """Whether ``value`` is a figure a view may show: a finite number of a size a page can write."""
    return type(value) in (int, float) and math.isfinite(value) and abs(value) <= 10 ** 18


def command_rows(commands, sentences=True, figures=True):
    """``commands`` (a record's, performance_commands.results; another process may have written
    them) as views show the command claims: for each claim its id, the ``status`` it was frozen
    with (``measured``: the command ran on the original when the contract was frozen) and the
    reason where it has one, the GPUs and repeats it declares, how many of its numbers are
    criteria, whether the comparison ran it (``compared``), the worst its criteria showed
    (``outcome``) or why it was not run (``uncompared``), and its ``numbers``: each with its
    name, its direction, whether it is a criterion (and its perf-N id), its outcome, the medians of
    the original and of the candidate, how much worse the candidate is (``slower_percent``:
    negative where it is better), the tolerance it was held to, and the spread of the original's
    repeats beside the spread it was allowed. A number of a claim that was not compared has the
    original's median and spread of the freeze. With ``sentences`` (the owner's views) also what
    the claim measures, in the owner's words. A tool's answer has neither the sentence nor
    (``figures`` false) the two medians: its reader, the controller, writes to authors, and no
    figure of the original goes there; the percentages say what was found. Every field is checked
    for its form and one that has it not is left out; a row that names no claim is not shown.

    Of a claim that is built (performance_commands: ``build``) a row also says what each side's
    build showed in the comparison (``builds``: for the original, its second tree and the
    candidate the status, ``built``, ``failed``, ``timed_out``, ``not_started`` or ``over_limit``,
    what the steps took, and for the candidate how many files were taken out of its tree before
    its build, ``products_removed``, and of which kinds, ``products_removed_kinds``: compiled
    products by their first bytes and what lay at a path the original's build created), whether
    the original's build created nothing the claim runs in its tree (``build_left_nothing``),
    and a number of it what the original's two
    builds differed by (``noise_percent``), what the candidate was allowed with it
    (``allowed_percent``), whether that is wider than the number's tolerance (``widened``) and
    which of the two builds the candidate was held against (``held_against``: the better one;
    ``original`` is then that build's figure, so that the percentage is of the figure shown). A
    row also has the capabilities the claim names (``capabilities``) and the processors its runs
    were confined to (``cpus``), where it names any. None of it is a path, a command or a word of
    the project: a build's steps, the places the compiler named and the output stay in the record."""
    shown = ("slower_percent", "tolerance_percent", "spread_percent", "candidate_spread_percent", "max_spread_percent",
             *(("original", "candidate") if figures else ()))
    rows = []
    for row in (commands if isinstance(commands, list) else [])[:MAX_COMMANDS]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not _CLAIM.match(row["id"]) \
                or row.get("status") not in CLAIM_STATUSES:
            continue
        numbers = []
        for number in (row.get("numbers") if isinstance(row.get("numbers"), list) else [])[:performance_commands.MAX_NUMBERS + 1]:
            if not isinstance(number, dict) or not isinstance(number.get("name"), str) or not _NUMBER.match(number["name"]) \
                    or number.get("direction") not in performance_commands.DIRECTIONS:
                continue
            reason = number.get("reason")
            numbers.append({
                "name": number["name"], "direction": number["direction"], "criterion": number.get("criterion") is True,
                **({"id": number["id"]} if isinstance(number.get("id"), str) and _BENCHMARK.match(number["id"]) else {}),
                **({"memory": True} if number.get("memory") is True else {}),
                **({"status": number["status"]} if number.get("status") in NUMBER_STATUSES else {}),
                **({"reason": reason} if isinstance(reason, str) and _ENUM.match(reason) else {}),
                **{key: number[key] for key in shown if _figure(number.get(key))},
                # Of a built claim's number: the noise of the original's two builds, and what it allowed.
                **({key: number[key] for key in ("noise_percent", "allowed_percent") if _figure(number.get(key))}
                   if _figure(number.get("noise_percent")) else {}),
                **({"widened": True} if _figure(number.get("noise_percent")) and number.get("widened") is True else {}),
                # And which of the two builds the candidate was held against: the original's figure a reader
                # is shown is that build's, the one ``slower_percent`` is of.
                **({"held_against": number["held_against"]} if _figure(number.get("noise_percent"))
                   and number.get("held_against") in ("original", "original_again") else {}),
                **({"original": number["original_again"]} if figures and _figure(number.get("noise_percent"))
                   and number.get("held_against") == "original_again" and _figure(number.get("original_again")) else {})})
        measured = row["status"] == "measured"
        compared = measured and row.get("compared") is True
        reason, left, sentence = row.get("reason"), row.get("uncompared"), _text(row.get("measures"), MAX_SENTENCE)
        rows.append({
            "id": row["id"], "status": row["status"], **({"compared": compared} if measured else {}),
            "gpus": row["gpus"] if type(row.get("gpus")) is int and 0 <= row["gpus"] <= 64 else 0,
            **({"repeats": row["repeats"]} if type(row.get("repeats")) is int and 1 <= row["repeats"] <= 100 else {}),
            "criteria": sum(1 for number in numbers if number["criterion"]),
            **({"reason": reason} if isinstance(reason, str) and _ENUM.match(reason) else {}),
            **({"outcome": row["outcome"]} if compared and row.get("outcome") in CLAIM_OUTCOMES else {}),
            **({"uncompared": left} if measured and not compared and isinstance(left, str) and _ENUM.match(left) else {}),
            **_built_shown(row),
            **({"measures": sentence} if sentences and sentence else {}), "numbers": numbers})
    return rows


BUILD_SIDES = ("original", "original_again", "candidate")  # the trees a built claim is built in, in a comparison
BUILD_STATUSES = ("built", "failed", "timed_out", "not_started", "over_limit")
# What a file that was taken out of a candidate's tree before its build was (performance_commands._runs): a
# compiled product by its first bytes, a link, or another file at a path the original's build created.
PRODUCT_KINDS = (*performance_commands.COMPILED_KINDS, "link", "other")
_CAPABILITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")  # a capability's id, as a manifest takes one


def _built_shown(row):
    """What a view shows of a command claim's ``row`` beyond its numbers (command_rows): the
    capabilities it names, the processors it asks for its runs (``cpus``) and, where the runs of a
    comparison had less, how many they were confined to (``cpus_had``) and that the processors
    were not the measurement's own (``cpus_shared``) or that another measurement ran on them too
    (``cpus_contended``), and what each side's build showed, each checked for its form. {} for a
    claim that has none of them."""
    named = [name for name in row["capabilities"] if isinstance(name, str) and _CAPABILITY.match(name)][:64] \
        if isinstance(row.get("capabilities"), list) else []
    builds = {}
    for side in BUILD_SIDES if isinstance(row.get("builds"), dict) else ():
        built = row["builds"].get(side)
        if isinstance(built, dict) and built.get("status") in BUILD_STATUSES:
            removed = built.get("products_removed")
            removed = removed if side == "candidate" and type(removed) is int and 0 < removed <= 10 ** 9 else None
            # Of which kinds they were: words of a fixed list and how many of each, no name of a file.
            kinds = built.get("products_removed_kinds") if removed and isinstance(built.get("products_removed_kinds"), dict) else {}
            kinds = {kind: count for kind, count in kinds.items() if kind in PRODUCT_KINDS and type(count) is int
                     and 0 < count <= 10 ** 9}
            builds[side] = {"status": built["status"], **({"seconds": built["seconds"]} if _figure(built.get("seconds")) else {}),
                            **({"products_removed": removed} if removed else {}),
                            **({"products_removed_kinds": kinds} if kinds else {})}
    asked = row["cpus"] if type(row.get("cpus")) is int and 1 <= row["cpus"] <= 1024 else None
    return {**({"capabilities": named} if named else {}),
            **({"cpus": asked} if asked else {}),
            # What its runs had of them, where that is less than it asked for: fewer processors, or none of its own.
            **({"cpus_had": row["cpus_had"]} if asked and type(row.get("cpus_had")) is int and 1 <= row["cpus_had"] < asked else {}),
            **({"cpus_shared": True} if asked and row.get("cpus_shared") is True else {}),
            **({"cpus_contended": True} if asked and row.get("cpus_contended") is True else {}),
            # The original's build created nothing the claim runs in its tree (performance_commands._left_nothing).
            **({"build_left_nothing": True} if row.get("build_left_nothing") is True else {}),
            **({"builds": builds} if builds else {})}


def claim_rows(claims):
    """``claims`` (a record's, or a contract's) as the owner's pages show them: what claim_outcomes
    gives of each and, beside it, what the owner's setting said: the source (a file of the project,
    the line and the quoted words), what is measured, the kind, how the project itself runs it and
    how many GPUs its own statement names. Every text is bounded and on one line, and a field
    that has not its form is left out: another process may have written the rows (public_view)."""
    rows = []
    for claim, state in zip(_stated(claims), claim_outcomes(_stated(claims))):
        source, shown = claim.get("source") if isinstance(claim.get("source"), dict) else {}, {}
        path, quote = source.get("file"), _text(source.get("quote"), MAX_QUOTE)
        # A path the owner's setting takes (performance_claims: inside the repository, of its length): the
        # view keeps what the setting kept.
        if isinstance(path, str) and _SOURCE.match(path) and not path.startswith("/") \
                and not any(part in {"", ".", ".."} for part in path.split("/")):
            shown["file"] = path
        if type(source.get("line")) is int and 1 <= source["line"] <= 10 ** 9:
            shown["line"] = source["line"]
        if quote:
            shown["quote"] = quote
        measures, run = _text(claim.get("measures"), MAX_SENTENCE), _text(claim.get("run"), MAX_QUOTE)
        named = claim.get("claimed_gpus")
        rows.append({**state, **({"source": shown} if shown else {}),
                     **({"kind": claim["kind"]} if claim.get("kind") in ("statement", "benchmark") else {}),
                     **({"measures": measures} if measures else {}), **({"run": run} if run else {}),
                     **({"claimed_gpus": named} if type(named) is int and 1 <= named <= 10 ** 6 else {}),
                     **({"criteria": claim["criteria"]} if type(claim.get("criteria")) is int and claim["criteria"] >= 0
                        and state["status"] == "measured" else {})})
    return rows


def _stated(claims):
    """The rows of ``claims`` that claim_outcomes keeps, in order: the ones with a claim's id and status."""
    return [claim for claim in (claims if isinstance(claims, list) else [])[:MAX_CLAIMS] if _claim_state(claim) is not None]


def _sentence(text):
    """A designer's sentence on one line, as an author is told it."""
    return " ".join(text.split())[:MAX_SENTENCE] if isinstance(text, str) else ""


def author_feedback(plan, record, repairs_left=None, *, findings=True, capabilities=None):
    """feedback.performance: what an author is told of the comparison bound to the code it starts
    from. With ``findings`` (a performance repair's call, and an optimize call on code whose
    comparison failed) each failed criterion by id, kind and capability with its designer's sentence
    and what was measured, at most LISTED and the slowest first, and how many performance repairs
    remain after this call. Any other call reads the status alone. Nothing here names a file or a
    function, states an input, a count's number or a time of the original; but a file the author
    wrote and a line of it, where the benchmark program of a command claim did not build on the
    candidate and the compiler named that line (_build_told), and the files the author wrote that
    were taken out of the candidate's tree before a command claim's build, on a criterion of that
    claim that did not pass (_removed_told).

    ``capabilities``: what an optimize call names (a request's own, a scope's; None or empty: the
    whole selection). It lists the failed criteria of those capabilities, as it is lent their
    original files and leaves the files of others alone (counted_feedback's rule), and those that
    name no selected capability (a command claim's number whose claim names none), which are no
    single call's. A number of a command claim whose claim names selected capabilities is one of
    the capabilities it names (``attributed``: declared, not verified), and is told to the calls
    that name one of them, as a designed benchmark is told to the calls that name its leaf: its
    finding lists the capabilities its claim names, whose original files head the ones a call is
    lent where the call is lent them (source_reference.asked), and a call that names none of them
    is lent their files only where they are dependencies or ancestors of what it names. The failed
    criteria of other capabilities are another call's and are not told, as counted_feedback tells
    none: ``omitted_findings`` counts one thing for every call, the criteria of its list that
    LISTED left no room for. Where every failed criterion is another capability's the call reads
    the status alone and is for size. Before, such a call was
    told every failed benchmark as what it is for, also one of a capability whose files its rule
    has it leave as they are; and where that capability is none of the call's own, of those they
    depend on or of those above them, the index of the files it is lent said that the failed
    capabilities' files come first while it was lent none of them."""
    told = {"status": status(record)}
    alone = {**told, "scope": prompts.text("author.feedback.performance.scope")}
    if not findings:
        return alone
    missed, named, kept = failed(record), set(capabilities or ()), set(plan["selection"]["kept"])

    def told_here(item):  # one of a capability the call names, or of no selected capability
        owners = attributed(item, kept)[0]
        return not named or not owners or not named.isdisjoint(owners)
    mine = [item for item in missed if told_here(item)]
    if missed and not mine:
        return alone
    listed = _findings(plan, mine)
    return {**told, **listed,
            **({"repairs_left": repairs_left} if repairs_left is not None else {}),
            "guidance": prompts.text("author.feedback.performance.guidance"),
            # What the fields of a build that did not pass say, only where a listed finding is of one: a number
            # of a command claim and a designed benchmark of a compiled language are told it once, in one text.
            **({"build": prompts.text("author.feedback.performance.build")}
               if any(_unbuilt(finding) for finding in listed["findings"]) else {}),
            # How a number of the project's own benchmark command is read, only where a finding is one: a job
            # without command claims gives its authors the texts it always gave, to the byte.
            **({"commands": prompts.text("author.feedback.performance.commands")}
               if any(finding.get("kind") == "command" for finding in listed["findings"]) else {}),
            "scope": prompts.text("author.feedback.performance.scope")}


def _unbuilt(finding):
    """Whether the author's ``finding`` is of a benchmark program that did not build on the candidate: it
    has ``build`` (the places, _build_told), its result is build_failed (a number of a command claim), or
    its error_type is one of a candidate's own build (performance._BUILD_ERRORS: a designed benchmark of a
    compiled language that did not build, or whose build did not end in its time)."""
    return ("build" in finding or finding.get("result") == "build_failed"
            or finding.get("error_type") in performance._BUILD_ERRORS.values())


DECLARED = "declared_not_verified"  # how a number of a command claim is one of a capability: its claim says so


def attributed(item, known):
    """(the capabilities among ``known`` that the benchmark ``item`` of a record is one of, whether that
    is only declared). A designed benchmark is its leaf's: it became a criterion by noticing that leaf
    slowed. A number of a command claim names no capability, since the command runs the project as a
    whole; where its claim names ``capabilities`` (the leaves its owner says do the timed work,
    performance_commands) the number is one of those, by that declaration alone: nothing has shown
    that the command's time is spent in them. A capability field that is no name names none (a
    record's rows are read as they come)."""
    own = item.get("capability")
    if isinstance(own, str) and own in known:
        return [own], False
    if item.get("kind") == "command" and isinstance(item.get("capabilities"), list):
        named = [name for name in dict.fromkeys(name for name in item["capabilities"] if isinstance(name, str)) if name in known]
        return named, bool(named)
    return [], False


def _findings(plan, missed):
    """The failed criteria ``missed`` as an author's feedback lists them: at most LISTED, each by
    id, kind and capability with its designer's sentence and what was found, and how many more.
    A failed number of a command claim that names capabilities is listed for those (``attributed``),
    and says that this is declared and not verified (``attribution``): the repair is then lent their
    original files first, as for a designed benchmark's leaf (source_reference.asked)."""
    known = set(plan["selection"]["kept"])

    def named(item):
        capabilities, declared = attributed(item, known)
        return {"capabilities": capabilities, **({"attribution": DECLARED} if declared else {})}
    return {"findings": [{"benchmark": item["id"], "kind": item.get("kind"), **named(item),
                          "measures": _sentence(item.get("measures")), **_finding(item), **_missing_file(item),
                          **_build_told(item), **_removed_told(item)}
                         for item in missed[:LISTED] if _ids([item])],
            "omitted_findings": max(0, len(missed) - LISTED)}


def counted_feedback(config, plan, contract, report, capabilities=None):
    """feedback.performance for a repair of behavior: the count criteria that the behavior comparison
    ``report`` of the code it starts from shows failing (performance.count_benchmarks), each as a
    performance repair is told a failed benchmark, with a text of its own on how to read them
    (``counted``): a count test also fails where the behavior it exercises is broken, nothing was
    timed, and the call spends no performance repair. So the ``status`` is not_measured, and the
    feedback has neither a performance repair's guidance nor its repairs_left.

    ``capabilities``: what the call is for (a request's own, a scope's; None or empty: the whole
    selection). Such a call is told the findings of exactly the capabilities it names, as it is
    lent their original files and writes theirs: a count file is a leaf's, so a request that
    names a capability above a leaf is told nothing of the leaves below, which another request
    of a split writes. A finding that no request names is left to the performance repair.
    ``not_compared`` counts the criteria (of those capabilities) whose check the comparison did
    not run, as a screen leaves out what it does not name: the list is then no complete one, and
    the feedback says so also where it lists no finding.

    None for a job without performance acceptance, without a readable ``contract`` (the job's
    performance contract, or None) and where no count criterion (of those capabilities) failed
    or was left out: such a call is told nothing."""
    if not performance.enabled(config) or contract is None or not isinstance(report, dict):
        return None
    from .repair_policy import count_error
    named = set(capabilities or ())
    mine = [item for item in performance.count_benchmarks(contract, plan, report, lambda error: count_error(report, error))
            if not named or item.get("capability") in named]
    missed = failed({"benchmarks": mine})
    skipped = sum(1 for item in mine if item.get("criterion") is True and item.get("status") == "inconclusive"
                  and item.get("reason") == performance.NOT_COMPARED)
    if not missed and not skipped:
        return None
    return {"status": "not_measured", **_findings(plan, missed), **({"not_compared": skipped} if skipped else {}),
            "counted": prompts.text("author.feedback.performance.counted"),
            "scope": prompts.text("author.feedback.performance.scope")}


def repairs(config, progress):
    """{"used", "max"}: the performance repairs the job spent and the owner allows."""
    return {"used": _count((progress or {}).get("performance_repair_attempts")),
            "max": performance.settings(config)["max_repairs"]}


def progress_fields(config, record, progress):
    """What rewrite_progress says of performance in a public record (rewrite_stages.public_progress):
    whether the comparison bound to the candidate passed, and the repairs spent and allowed. None
    when off."""
    if not performance.enabled(config):
        return None
    spent = repairs(config, progress)
    # A job whose project declares no performance says that, whatever record its candidate has or lacks.
    found = established(config, record)
    word = _ACCEPTED.get(found, "not_established")
    if word == "not_established" and performance.measures(config) and gap(config, record) is None:
        word = NOT_OWED  # nothing decided, and nothing of what the project declares was owed a measurement
    return {"performance_acceptance": word,
            "performance_repair_attempts": spent["used"], "max_performance_repairs": spent["max"]}


def controller_context(config, progress, contract):
    """job.performance in a controller's context: the tolerance, the repairs allowed, spent and left
    (what a request for performance repairs is held against, authoring.spend) and how many criteria
    the frozen contract has. For a contract of scope "declared" also the scope and how each claim
    ended when the contract was frozen, by id and enums (claim_outcomes), and ``declared``, whether
    the contract has a claim. (A controller reads this only of a job that holds its candidates to
    something, strategies.controller._performance: there ``declared`` is true. What the seal caps
    reads the criteria of any contract, job_tools.acceptance._unmeasurable.) None when off."""
    if not performance.enabled(config):
        return None
    spent = repairs(config, progress)
    by_claim = isinstance((contract or {}).get("claims"), list)
    return {"tolerance_percent": performance.settings(config)["tolerance_percent"], "max_repairs": spent["max"],
            "repairs_used": spent["used"], "repairs_left": max(0, spent["max"] - spent["used"]),
            "criteria": _count(((contract or {}).get("summary") or {}).get("criteria")),
            # The contract's rows say how each claim ended when the contract was frozen. Whether a candidate
            # was measured against a claim, and with how many GPUs, is said by a comparison's rows alone
            # (compare_performance's result): here both would read "no" in every round, also after one passed.
            **({"scope": "declared", "declared": bool(contract["claims"]),
                "claims": [{key: value for key, value in row.items() if key not in ("compared", "gpus")}
                           for row in claim_outcomes(contract["claims"])]} if by_claim else {})}


def _slowest(record):
    """The slowest failed timed criterion's difference and the difference it was allowed, or (None, None)."""
    first = next((item for item in failed(record) if _percent(item.get("slower_percent")) is not None
                  and item.get("status") == "slower"), None)
    return (None, None) if first is None else (_percent(first["slower_percent"]), _percent(first.get("allowed_percent")))


def gap_detail(config, record, used=0):
    """The detail of the gap (``gap``: GAP or UNMEASURED) for the comparison bound to the delivered
    candidate (None: none is): the status (failed: slower benchmarks were observed; inconclusive;
    no_criteria: the design produced none; not_measured, with why), the failed criteria by id and the
    repairs spent. For a job that is judged claim by claim (``unsettled``) also the claims and
    command claims that leave the gap UNMEASURED, by id: ``unmeasured`` (the contract has no
    criterion for them) and ``undecided`` (this comparison did not run or decide them), at most
    LISTED of each with the number of all."""
    summary, missed = (record or {}).get("summary") or {}, failed(record)
    slowest, allowed = _slowest(record)
    found = status(record)
    owed = unsettled(config, record) if performance.enabled(config) else None
    return {"status": found, **({"reason": _reason(record)} if found == "not_measured" else {}),
            **({key: owed[key][:LISTED] for key in ("unmeasured", "undecided")} if owed is not None else {}),
            **({"owed_total": len(owed["unmeasured"]) + len(owed["undecided"])} if owed is not None else {}),
            # The command claims alone were measured, of a candidate whose behavior comparison left gaps.
            **({"behavior": UNVERIFIED} if unverified(record) and found in MEASURED else {}),
            "slower": _ids(missed)[:LISTED], "slower_total": len(missed), "criteria": _count(summary.get("criteria")),
            "widened": _count(summary.get("widened")),
            **({"largest_slower_percent": slowest, "allowed_percent": allowed} if slowest is not None else {}),
            "repairs": {"used": _count(used), "max": performance.settings(config)["max_repairs"]}}


def gap_words(detail):
    """The gap in the words of a delivery's summary. A record of the command claims alone
    (``behavior``: UNVERIFIED) establishes nothing, and its words say what was measured and what it
    showed, as information."""
    if detail.get("behavior") == UNVERIFIED:
        worse = detail.get("slower_total") or 0
        return ("performance not established: only the project's own benchmark commands were measured, on code whose "
                "behavior was not fully verified (" + ("none of their numbers" if not worse else "%d of their numbers" % worse)
                + " came out worse than allowed)")
    if detail["status"] == "failed":
        used = detail["repairs"]["used"]
        return ("performance not preserved: %d of %d benchmarks did not hold the original's performance after %d "
                "performance repair%s" % (detail["slower_total"], detail["criteria"], used, "" if used == 1 else "s")
                + (" (the slowest ran %s%% slower, allowed %s%%)" % (_plain(detail["largest_slower_percent"]),
                                                                    _plain(detail.get("allowed_percent")))
                   if detail.get("largest_slower_percent") is not None else ""))
    if detail["status"] == "inconclusive":
        why = "performance not established: the measurement was inconclusive"
    elif detail["status"] == "no_criteria":
        why = "performance not measured: no designed benchmark could be made a criterion"
    else:
        why = "performance not measured: " + {
            "no_contract": "the job froze no performance benchmarks",
            "design_not_run": "the design of the job's benchmarks did not run to its end",
            "contract_not_readable": "the job's performance contract cannot be read",
            "contract_files_changed": "the frozen benchmark files are not the ones the contract names",
            "behavior_acceptance_pending": "the candidate's behavior was not accepted when the comparison was asked for",
            "size_not_measured": "the candidate's size could not be measured, and nothing is timed before it is",
        }.get(detail.get("reason"), "no comparison with the original is bound to the delivered candidate")
    # A job that is judged claim by claim also names the claims that were owed a measurement, after the reason
    # (which stays what it always was: why nothing was measured is the record's to say; the list says of what).
    # Where a comparison ran and decided nothing of some of them, those are named again: the others have nothing
    # in the contract to be measured by.
    owed, undecided = [*(detail.get("unmeasured") or ()), *(detail.get("undecided") or ())], list(detail.get("undecided") or ())
    if not owed:
        return why
    more = (detail.get("owed_total") or len(owed)) - len(owed)
    split = detail["status"] == "inconclusive" and undecided and detail.get("unmeasured")
    return (why + "; owed a measurement against the delivered code: " + ", ".join(owed)
            + (" and %d more" % more if more > 0 else "")
            + (" (the comparison did not decide " + ", ".join(undecided) + ")" if split else ""))


def _plain(number):
    """A percentage in a sentence: without the decimal when it has none."""
    return "?" if number is None else str(int(number)) if float(number).is_integer() else str(number)


def _language(value):
    """Whether ``value`` is a language a benchmark file may name: one of the table of languages (languages.py)."""
    return isinstance(value, str) and value in languages.LANGUAGES


def _languages(record):
    """{language: how many benchmarks of ``record`` are of a file of that language}, for the benchmarks that
    name one (performance._benchmark: a file of another language than Python); {} where none does, which is
    every record of a job on Python source."""
    found = {}
    for item in (record or {}).get("benchmarks") or []:
        if isinstance(item, dict) and _language(item.get("language")):
            found[item["language"]] = found.get(item["language"], 0) + 1
    return {name: found[name] for name in sorted(found)}


def _claim_languages(contract):
    """{claim id: the language of the benchmark files that measure it}, from the files of ``contract`` that
    name a language and the claims their cases name. A claim whose files are of two languages has none."""
    found = {}
    for item in (contract or {}).get("files") or []:
        if isinstance(item, dict) and _language(item.get("language")):
            for case in item.get("cases") or []:
                if isinstance(case, dict) and isinstance(case.get("claim"), str):
                    found.setdefault(case["claim"], set()).add(item["language"])
    return {claim: next(iter(names)) for claim, names in found.items() if len(names) == 1}


def _by_processor_time(record):
    """How many timed criteria of ``record`` the processor time decided, and not the seconds that passed."""
    return sum(1 for item in record.get("benchmarks") or [] if isinstance(item, dict) and item.get("criterion") is True
               and item.get("kind") == "time" and item.get("clock") == "processor")


def _by_capability(plan, record):
    """Each selected capability's criteria by how they ended: the counts the report shows on a capability.
    A number of a command claim that names capabilities is counted for each of them (``attributed``), and
    ``unverified`` says how many of a capability's criteria are its by such a declaration alone; a
    capability none of whose criteria is has no such key."""
    known, found = set(plan["selection"]["kept"]), {}
    for item in record.get("benchmarks") or []:
        if not isinstance(item, dict) or item.get("criterion") is not True:
            continue
        capabilities, declared = attributed(item, known)
        for name in capabilities:
            row = found.setdefault(name, {"criteria": 0, "passed": 0, "slower": 0, "inconclusive": 0})
            row["criteria"] += 1
            key = "slower" if item.get("status") in FAILED else item.get("status")
            if key in row:
                row[key] += 1
            if declared:
                row["unverified"] = row.get("unverified", 0) + 1
    return {name: found[name] for name in sorted(found)}


def public(config, plan, record, contract, progress=None):
    """result.performance of a delivered job: numbers and enums of the frozen contract, of the
    comparison bound to the delivered candidate (``record``, None for none) and of the job's
    progress (the repairs spent, the optimizations undone because they made the candidate slower).
    No benchmark's file, function or sentence. None when off.

    For a job of scope "declared" also the ``scope`` and the ``claims`` (claim_rows: each claim
    with its source and sentence, which are the owner's, as the delivered result is; measured on
    which device with how many GPUs against how many the project named, with the worst of its
    criteria in the comparison bound to the candidate, or why not), from that comparison where one
    ran and from the contract otherwise, and the models of the GPUs a measurement of that
    comparison ran on (``gpu_models``). A job whose project declares no performance says
    ``not_declared``, whatever record it has: nothing was to be held."""
    if not performance.enabled(config):
        return None
    settings, frozen = performance.settings(config), (contract or {}).get("summary") or {}
    aside = {reason: _count(count) for reason, count in (frozen.get("not_criteria") or {}).items()
             if isinstance(reason, str) and _ENUM.match(reason) and _count(count)}
    leaves, without = _count(frozen.get("leaves")), _count(frozen.get("leaves_without_criteria"))
    found, shown = established(config, record), {}
    scope = performance.scope(config)
    if scope == "declared":
        measured = record.get("claims") if found in MEASURED or found == "no_criteria" else None
        claims = measured if isinstance(measured, list) else performance.claim_results(contract, []) \
            if isinstance((contract or {}).get("claims"), list) else \
            [{**claim, "status": "not_measured", "reason": "design_not_run"} for claim in performance.claims(config)]
        spoken = _claim_languages(contract)  # of a claim whose benchmark files are not Python's: their language
        rows = claim_rows([{**claim, "language": spoken[claim["id"]]} if isinstance(claim, dict) and claim.get("id") in spoken
                           else claim for claim in claims])
        # The models of the GPUs a claim was measured on: none where the batch of the GPU files had its node
        # and measured no claim (its time ended before the first file, an export failed there).
        models = (((record or {}).get("gpu_place") or {}).get("node") or {}).get("gpu") \
            if found in MEASURED and any(row.get("gpus") for row in rows) else None
        shown = {"scope": scope, "claims": rows,
                 **({"gpu_models": [name[:200] for name in models if isinstance(name, str)][:16]}
                    if isinstance(models, list) and models else {})}
    elif scope == "leaves" and "scope" in settings:
        shown = {"scope": scope}  # said by a job whose owner chose it; a job from before there were scopes says none
    # The command claims of the job's manifest (performance_commands), under either scope: from the comparison
    # where one ran and from the contract otherwise, and the models of the GPUs that ran them.
    listed = record.get("commands") if found in MEASURED or found == "no_criteria" else None
    if not isinstance(listed, list) and isinstance((contract or {}).get("commands"), list):
        listed = performance_commands.results(contract, [])
    if isinstance(listed, list):
        rows = command_rows(listed)
        models = (((record or {}).get("commands_place") or {}).get("node") or {}).get("gpu") \
            if found in MEASURED and any(row.get("compared") and row["gpus"] for row in rows) else None
        named = [*shown.get("gpu_models", []), *([name[:200] for name in models if isinstance(name, str)]
                                                 if isinstance(models, list) else [])]
        shown = {**shown, "commands": rows, **({"gpu_models": list(dict.fromkeys(named))[:16]} if named else {})}
    if unverified(record) and found in MEASURED:
        shown["behavior"] = UNVERIFIED  # what was measured is the performance of code whose behavior has gaps
    if found in MEASURED:
        summary, place = record.get("summary") or {}, (record.get("place") or {}).get("kind")
        shown = {**shown,
                 **{key: _count(summary.get(key)) for key in ("passed", "slower", "error", "timed_out", "inconclusive",
                                                             "widened")},
                 "largest_slower_percent": _percent(summary.get("largest_slower_percent")),
                 "place": place if place in PLACES else None, "by_processor_time": _by_processor_time(record),
                 **({"languages": _languages(record)} if _languages(record) else {}),
                 "capabilities": _by_capability(plan, record)}
    undone = sum(item.get("reason") == GAP for item in (progress or {}).get("failed_optimizations") or []
                 if isinstance(item, dict))
    # What the contract no longer holds because its capabilities are not in this edition (performance.for_edition):
    # ids and counts, only where there is something.
    out = (contract or {}).get("not_in_edition")
    if isinstance(out, dict):
        shown = {**shown, "not_in_edition": {
            "capabilities": [name for name in out.get("capabilities") or [] if isinstance(name, str)][:200],
            **{key: _count(out.get(key)) for key in ("files", "benchmarks", "criteria")}}}
    return {"status": found, **({"reason": _reason(record)} if found == "not_measured" else {}),
            # Which gap of performance the delivery has (``gap``), None for none: said by a job that measures, so
            # that a page tells "nothing was owed a measurement" from "nothing was measured".
            **({"gap": gap(config, record)} if performance.measures(config) else {}),
            "tolerance_percent": settings["tolerance_percent"], "repetitions": settings["repetitions"],
            "benchmarks": _count(frozen.get("benchmarks")), "criteria": _count(frozen.get("criteria")), **shown,
            "not_criteria": {"total": sum(aside.values()), "by_reason": aside},
            "leaves": {"measured": max(0, leaves - without), "without_criteria": without},
            "repairs": repairs(config, progress), "rolled_back_optimizations": undone}


def _number(value, low=0, high=10 ** 9):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def public_view(raw):
    """``raw`` (a public record's ``performance``, which another process wrote) as a page may show it:
    the fields of public() that have their form, and None for anything that is no such object. A
    page shows nothing about performance for None, which is what a job without the switch has."""
    if not isinstance(raw, dict) or raw.get("status") not in STATUSES:
        return None
    shown = {"status": raw["status"]}
    if isinstance(raw.get("reason"), str) and _ENUM.match(raw["reason"]):
        shown["reason"] = raw["reason"]
    if "gap" in raw and (raw["gap"] is None or raw["gap"] in GAPS):
        shown["gap"] = raw["gap"]
    for key in ("tolerance_percent", "largest_slower_percent"):
        if _number(raw.get(key), 0, 10 ** 6):
            shown[key] = raw[key]
    for key in ("repetitions", "benchmarks", "criteria", "passed", "slower", "error", "timed_out", "inconclusive",
                "widened", "by_processor_time", "rolled_back_optimizations"):
        if type(raw.get(key)) is int and raw[key] >= 0:
            shown[key] = raw[key]
    if "largest_slower_percent" in raw and raw["largest_slower_percent"] is None:
        shown["largest_slower_percent"] = None
    if raw.get("scope") in performance.SCOPES:
        shown["scope"] = raw["scope"]
    if isinstance(raw.get("claims"), list):  # of a job of scope "declared": every claim, as the owner's pages show it
        shown["claims"] = claim_rows(raw["claims"])
    if isinstance(raw.get("commands"), list):  # of a job whose manifest declares command claims
        shown["commands"] = command_rows(raw["commands"])
    if raw.get("behavior") == UNVERIFIED:
        shown["behavior"] = UNVERIFIED
    if isinstance(raw.get("gpu_models"), list):
        shown["gpu_models"] = [name[:200] for name in raw["gpu_models"] if isinstance(name, str)][:16]
    if isinstance(raw.get("languages"), dict):  # the benchmarks of files of another language than Python, by language
        spoken = {name: count for name, count in sorted(raw["languages"].items())
                  if _language(name) and type(count) is int and count > 0}
        if spoken:
            shown["languages"] = spoken
    if raw.get("place") in PLACES:
        shown["place"] = raw["place"]
    elif "place" in raw and raw["place"] is None:  # no batch measured anything: the criteria were count tests alone
        shown["place"] = None

    def counts(value, keys):
        return isinstance(value, dict) and all(type(value.get(key)) is int and value[key] >= 0 for key in keys)

    aside = raw.get("not_criteria")
    if counts(aside, ("total",)) and isinstance(aside.get("by_reason"), dict):
        shown["not_criteria"] = {"total": aside["total"], "by_reason": {
            reason: count for reason, count in sorted(aside["by_reason"].items())
            if isinstance(reason, str) and _ENUM.match(reason) and type(count) is int and count >= 0}}
    for key, keys in (("leaves", ("measured", "without_criteria")), ("repairs", ("used", "max"))):
        if counts(raw.get(key), keys):
            shown[key] = {name: raw[key][name] for name in keys}
    rows = raw.get("capabilities")
    if isinstance(rows, dict):
        keys = ("criteria", "passed", "slower", "inconclusive")
        shown["capabilities"] = {name: {**{key: row[key] for key in keys},
                                        # How many of them are numbers of a command claim that its owner says this
                                        # capability does the work of: declared, not verified (_by_capability).
                                        **({"unverified": row["unverified"]} if type(row.get("unverified")) is int
                                           and 0 < row["unverified"] <= row["criteria"] else {})}
                                 for name, row in sorted(rows.items())
                                 if isinstance(name, str) and len(name) <= 200 and counts(row, keys)}
    return shown


def attempt_summary(record):
    """One candidate's comparison (attempts/<n>/performance.json, the owner's record) as the run page
    shows it beside the attempt: the status and the counts. None for anything that is no record."""
    if not isinstance(record, dict) or not isinstance(record.get("status"), str):
        return None
    found = status(record)
    if found not in MEASURED:
        return {"status": found, **({"reason": _reason(record)} if found == "not_measured" else {})}
    summary, place = record.get("summary") or {}, (record.get("place") or {}).get("kind")
    return {"status": found,
            # Of a contract of scope "declared": how each claim ended in this comparison, by id and enums.
            **({"claims": claim_outcomes(record["claims"])} if isinstance(record.get("claims"), list) else {}),
            # Of a contract with command claims: each claim with the figures of both sides.
            **({"commands": command_rows(record["commands"], sentences=False)}
               if isinstance(record.get("commands"), list) else {}),
            **({"behavior": UNVERIFIED} if unverified(record) else {}),
            **{key: _count(summary.get(key)) for key in ("criteria", "passed", "slower", "error", "timed_out",
                                                         "inconclusive", "widened")},
            "largest_slower_percent": _percent(summary.get("largest_slower_percent")),
            "place": place if place in PLACES else None, "by_processor_time": _by_processor_time(record),
            **({"languages": _languages(record)} if _languages(record) else {})}
