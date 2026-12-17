# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario checks: inputs a designer wrote, with what the original showed for them as the oracle.

A designed test asserts values its designer wrote down. A scenario asserts nothing: its file
holds functions that only give inputs (``scenario_<name>()``), and what each call shows is
recorded when the check first runs on the original and compared, case by case, on every
candidate. No expected output is written by a model, and behavior nobody thought to assert is
pinned with the rest.

A scenario check is an output check with ``scenario: true`` whose command ends with the scenario
file. Here is what the verifier does with it:

- ``run`` starts the command with nanolize's own runner between the interpreter and the file
  (scenario_runner, passed as ``-c`` text: no file of the tree) and reads the runner's private
  report. One function is one **case**, named ``<file>::<function>``.
- The result carries the cases like a case report (``case_status``, ``cases``), a digest of every
  case's observation (``scenario``) and, as the output that an output check compares, the digest
  of all of them. What the process printed outside the calls stays in the result for diagnosis
  and is not compared.
- On the original a recorded case is ``passed`` and its observation is kept with its digest: the
  baseline's result of the check is the recording. The recording itself stays in the job's
  private state: it is never in the tree, never given to the process that runs a scenario, and
  no author is given it as a whole. One thing made from it reaches an author: for a case that
  fails on a candidate, one bounded line of what was recorded and what was observed, in the
  feedback of a repair, with the name of the case (``case_name``: the function's name, never
  its file). Nothing is written about a case beside its name: no description, and nothing an
  author reads before a case of its candidate failed.
- For a candidate's run and for a knockout the recording travels with the check (``expecting``,
  from verification.as_candidate and leaf_test_validity). A case is then ``passed`` when its
  digest is the recorded one, ``failed`` when it differs and ``errors`` when the file could not
  be loaded; a recorded case the run did not reach is absent, which the comparison of cases
  counts as not executed. A failed case gets one bounded line of what was recorded and what was
  observed (``case_assertions``), for the feedback of a repair: each from its start or, where
  the two read the same that far, from a little before their first difference (_difference).

What makes a scenario evidence is decided by the machinery every check goes through: it must
observe the same in repeated runs on the original, and a case must change when its leaf is
knocked out (leaf_test_validity). What still varies after the runner's normalization makes the
scenario unstable, and the baseline names those cases (``differing``, the stability's
``unstable_cases``). They are no oracle: a candidate's run of them is unverified, never passed,
and the check is judged by its other cases alone, compared as for a stable scenario (``stable``,
verification.compare_result). A scenario whose every case varied, or whose record does not say
which did, compares nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

from . import scenario_runner
# The name a case is known by outside the verifier, its function's: what an owner's page shows it under
# and what an author is told of a case that failed. Its designer chose it, read the original's tests
# before, and nobody reviews it, so it is held to what a name is. The rule is the test design's, which
# holds every case of a file it accepts to it (design_static: CASE_NAME, MAX_CASE_NAME; a function of
# another name is taken out before the file runs, and a file whose run records a case the gates did not
# see is refused, leaf_test_design.STRAY_CASES). A scenario check an owner's manifest brought was never
# held to it: case_name gives None for a case of it that has no such name.
from .design_static import CASE_NAME, MAX_CASE_NAME, case_name  # noqa: F401

MAX_REPORT_BYTES = 8 * 1024 * 1024
MAX_CASES = 2000
MAX_ASSERTION = 300  # characters of the line a failed case gets
SHOWN = MAX_ASSERTION // 2 - 12  # of them, for each of the two things it says: what was recorded, what was observed


def _not_shown():
    """What a failed case's line says in place of what was observed, where the two read the same once
    what no author reads is masked. An entry of the prompt catalog, read when a line is written and
    not when this module is imported."""
    from . import prompts
    return prompts.text("author.feedback.scenario.masked_difference")


def __getattr__(name):
    if name == "NOT_SHOWN":  # the name the text had while it was a constant of this module
        return _not_shown()
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


_EMPTY = hashlib.sha256(b"").hexdigest()
_TEXTS = ("returned", "stdout", "stderr")


def validated(check, compare, argv):
    """Whether ``check`` asks to be a scenario check, after refusing one that cannot be: the field is
    true, on an output check whose command ends with the scenario's Python file, or whose command
    is the compiled toolkit's for one scenario file of a compiled language (compiled_file)."""
    if "scenario" not in check:
        return False
    if check["scenario"] is True and compare == "output" and compiled_file(argv) is not None:
        return True
    if argv and argv[0] == COMPILED:
        raise ValueError("scenario is true on a compare=output check whose compiled command is of kind scenario "
                         "for one scenario file of its language (scenario_<name> with the language's suffix), "
                         "the command's last word; or absent")
    if check["scenario"] is not True or compare != "output" or len(argv) < 2 \
            or not argv[-1].endswith(".py") or argv[-1].startswith("-"):
        raise ValueError("scenario is true on a compare=output check whose command ends with the scenario's "
                         ".py file, or absent")
    return True


COMPILED = "nanolize-compiled"   # nanolize.compiled's MARKER: the first word of a command of the compiled toolkit
REPORT = "{scenario_report}"     # the report word a stored compiled scenario command may carry: no path of any run


def compiled_file(argv):
    """The scenario file of a compiled language that the command ``argv`` runs, or None for any other
    command: a command of the compiled toolkit (its first word) of kind ``scenario`` for exactly one
    designed file, its last word, which is a scenario file of its language by its name
    (languages.designed: ``scenario_<name>`` with the language's suffix) in a language whose scenario
    files the compiled toolkit builds. The Python rule is a suffix; here the name says the language, and
    the command must say the same one, so that the cases are read for the file the program was built of."""
    return None if _compiled(argv) is None else argv[-1]


def _compiled(argv):
    """What the command ``argv`` says (nanolize.compiled.parse_command) where it runs one scenario file of
    a compiled language (compiled_file), else None."""
    if not argv or argv[0] != COMPILED or len(argv) < 2:
        return None
    from . import compiled, languages
    language, kind = languages.designed(argv[-1])
    if kind != "scenario" or languages.generator(language, "scenario") != "compiled":
        return None
    try:
        parsed = compiled.parse_command(argv)
    except ValueError:
        return None
    if parsed["kind"] != "scenario" or parsed["language"] != language or parsed["files"] != [argv[-1]]:
        return None
    return parsed


def command(check, report):
    """The command a scenario check runs: the check's own up to the scenario file, then nanolize's
    runner as the program, the file and where the runner writes its report. For a scenario file of
    a compiled language (compiled_file) there is no runner to put in front and no path to write into the
    command: it is the stored command as it is (its report word stays a word, which is all the toolkit
    takes), the verifier builds it, and ``report`` is put into the built program's command, which writes
    the same report there (verification._run_compiled reads the place from the run's check)."""
    if _compiled(check["argv"]) is not None:
        return list(check["argv"])
    source = Path(scenario_runner.__file__).read_text(encoding="utf-8")
    return [*check["argv"][:-1], "-c", source, check["argv"][-1], str(report)]


def run(check, once):
    """One run of the scenario ``check``: ``once(prepared check)`` runs the process (as any check's:
    sandbox, limits, runtime audit) and returns its result, to which the cases are added."""
    from . import confinement
    # The report names every case and what the original showed: where the job keeps such files from sessions.
    with tempfile.TemporaryDirectory(prefix="nanolize-scenario-", dir=confinement.scratch()) as directory:
        report = Path(directory) / "observed.json"
        result = once({**check, "argv": command(check, report), "_scenario_report": str(report),
                       "_writable": [*check.get("_writable", []), directory]})
        fields = read(report, check["argv"][-1], check.get("_scenario_recorded"))
    result.update(fields)
    if result.get("status") == "passed" and fields["case_evidence"] != "available":
        result["status"] = "failed"  # the report is what the check shows: without it it showed nothing
    return result


def expecting(check, baseline_result):
    """``check`` with the recording of ``baseline_result`` (the check's result on the original), for
    a run that is compared with it; unchanged for another check or a result without one."""
    cases = recording(baseline_result) if check.get("scenario") else None
    return check if cases is None else {**check, "_scenario_recorded": cases}


def recording(result):
    """What a result of a scenario check recorded, {case: {"sha256", "observed"?}}, or None."""
    cases = result.get("scenario", {}).get("cases") if isinstance(result, dict) and isinstance(result.get("scenario"), dict) else None
    return cases if isinstance(cases, dict) else None


def differing(first, others):
    """The cases whose observation is not the same in every one of the results ``first`` and
    ``others`` of one scenario check (a case one of them lacks differs), sorted."""
    runs = [recording(result) or {} for result in (first, *others)]
    return sorted(case for case in set().union(*runs)
                  if len({run.get(case, {}).get("sha256") for run in runs}) > 1)


def stable(result):
    """The result on the original of a scenario check whose runs there did not all show the same
    (``result``), as a candidate's run is compared with it: without the cases that showed something
    else in another run (its stability's ``unstable_cases``, see differing), which are no oracle
    and stay unverified. None when the record does not say which cases varied (a portable bundle
    keeps no stability) or when every case did: then nothing of the check compares."""
    stability = result.get("stability") if isinstance(result, dict) else None
    varying = stability.get("unstable_cases") if isinstance(stability, dict) else None
    cases = result.get("case_status") if isinstance(result, dict) else None
    if not isinstance(varying, list) or not varying or not isinstance(cases, dict):
        return None
    varying = set(varying)
    kept = {case: status for case, status in cases.items() if case not in varying}
    if not kept:
        return None
    counts = {key: sum(value == key for value in kept.values()) for key in ("passed", "failed", "errors", "skipped")}
    return {**result, "case_status": kept, "cases": {**counts, "executed": len(kept)}}


def read(path, file, recorded=None):
    """The fields a scenario check's result gets from the runner's report at ``path`` for the
    scenario ``file`` (see the module docstring); ``recorded`` is the recording it is compared with."""
    report = _report(path)
    if report is None:
        return {"case_evidence": "unavailable", "stdout_sha256": _EMPTY, "stderr_sha256": _EMPTY}
    observed = {file + "::" + case["name"]: case["observed"] for case in report["cases"]}
    digests = {case: _digest(value) for case, value in observed.items()}
    failed_loading = not report["loaded"]
    if recorded is None:
        statuses = dict.fromkeys(observed, "passed")
    elif failed_loading:
        statuses = dict.fromkeys(recorded, "errors")
    else:
        statuses = {case: "passed" if digests[case] == recorded[case].get("sha256") else "failed"
                    for case in observed if case in recorded}
    counts = {key: sum(value == key for value in statuses.values()) for key in ("passed", "failed", "errors", "skipped")}
    fields = {
        "case_evidence": "available", "case_status": statuses, "cases": {**counts, "executed": len(statuses)},
        "scenario": {"cases": {case: {"sha256": digests[case], **({"observed": observed[case]} if recorded is None else {})}
                               for case in observed}},
        "stdout_sha256": hashlib.sha256(_canonical(digests)).hexdigest(), "stderr_sha256": _EMPTY}
    importing = (sorted(statuses) if failed_loading and report["importing"] else
                 sorted(file + "::" + case["name"] for case in report["cases"]
                        if case["importing"] and statuses.get(file + "::" + case["name"]) == "failed"))
    if importing:
        fields["module_failures"] = importing
    if recorded is not None:
        lines = {case: _difference(recorded[case].get("observed"), observed[case])
                 for case, status in statuses.items() if status == "failed"}
        if lines:
            fields["case_assertions"] = lines
    return fields


def _difference(recorded, observed):
    """The line a failed case gets: what was recorded and what was observed, each as said says it
    in at most SHOWN characters.

    Two long values that first differ beyond that length would read the same, and a repair would
    learn nothing. They are shown where they differ instead, by the rule of two long lines of a
    program's output (assertion_feedback.from_difference): the start of each, which says what
    kind of thing it is, then the line from a little before the first character that differs,
    cut to the same length. So the repairs of one case may be shown different parts of what was
    recorded, as its difference moves: each part is bounded like the start was, and every
    hand-out is recorded.

    As for an output's line, each is first made what an author may read, whole, and cut or
    shown in part after that (assertion_feedback.readable): no part of an absolute path is
    shown. Two that then read the same differ only in what is masked, and the line says so in
    place of the second (NOT_SHOWN). Two that differ in nothing a line says (beyond what a
    recording keeps of a long text) still read the same."""
    from .assertion_feedback import from_difference, readable
    raw = said(recorded, None), said(observed, None)
    whole = readable(raw[0]), readable(raw[1])
    before, after = _cut(whole[0], SHOWN), _cut(whole[1], SHOWN)
    if before == after and raw[0] != raw[1]:
        before, after = from_difference(*whole, SHOWN, "...") if whole[0] != whole[1] else (before, _not_shown())
    return ("expected " + before + " / got " + after)[:MAX_ASSERTION]


def _cut(line, limit):
    return line if limit is None or len(line) <= limit else line[:max(0, limit - 3)] + "..."


def said(observed, limit):
    """What a case showed, as one line of at most ``limit`` characters (None: the whole line): its
    returned value, what it printed, its warnings and its exception, each as recorded."""
    if not isinstance(observed, dict):
        return "(not recorded)"
    parts = []
    if "raised" in observed:
        parts.append("raises " + _text(observed["raised"]["type"]) + ": " + _text(observed["raised"]["message"]))
    elif "returned" in observed:
        parts.append("returns " + _text(observed["returned"]))
    for name, label in (("stdout", "prints "), ("stderr", "prints to standard error ")):
        if observed.get(name):
            parts.append(label + '"' + _text(observed[name]).replace('"', '\\"') + '"')
    if observed.get("warnings"):
        parts.append("warns " + ", ".join(_text(category) + ": " + _text(message)
                                          for category, message in observed["warnings"]))
    return _cut("; ".join(parts) or "returns nothing", limit)


def _text(value):
    """A recorded text as one line says it: itself, or the kept start of one that was cut, with every
    control character spelled out (a line break as ``\\n``): what a call shows may hold a carriage
    return or an escape sequence, and a line of feedback holds neither."""
    text = value if isinstance(value, str) else value["start"] + "..."
    return "".join(character if character >= " " and character != "\x7f" else repr(character)[1:-1] for character in text)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _digest(observed):
    return hashlib.sha256(_canonical(observed)).hexdigest()


def _report(path):
    """The runner's report at ``path`` when it is one: a regular file within its bound that holds
    what scenario_runner writes and nothing else. The process under test wrote it, so its shape
    is checked field by field; None for anything else."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            data = stream.read(MAX_REPORT_BYTES + 1)
        value = json.loads(data.decode("utf-8")) if len(data) <= MAX_REPORT_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or type(value.get("loaded")) is not bool or not isinstance(value.get("cases"), list) \
            or len(value["cases"]) > MAX_CASES:
        return None
    names = set()
    for case in value["cases"]:
        if not isinstance(case, dict) or set(case) != {"name", "observed", "importing"} \
                or not isinstance(case["name"], str) or not case["name"].isidentifier() \
                or not case["name"].startswith(scenario_runner.PREFIX) or case["name"] in names \
                or type(case["importing"]) is not bool or not _observation(case["observed"]):
            return None
        names.add(case["name"])
    error = value.get("error")
    if value["loaded"]:
        importing = False
    elif isinstance(error, dict) and type(error.get("importing")) is bool and not value["cases"]:
        importing = error["importing"]
    else:
        return None
    return {"loaded": value["loaded"], "cases": value["cases"], "importing": importing}


def _recorded_text(value):
    return isinstance(value, str) or (
        isinstance(value, dict) and set(value) == {"start", "length", "sha256"} and isinstance(value["start"], str)
        and type(value["length"]) is int and isinstance(value["sha256"], str))


def _observation(value):
    """Whether ``value`` is one case's record as scenario_runner.observe writes it."""
    if not isinstance(value, dict) or set(value) - {*_TEXTS, "warnings", "raised"} \
            or not {"stdout", "stderr", "warnings"} <= set(value) or ("returned" in value) == ("raised" in value):
        return False
    if not all(_recorded_text(value[name]) for name in _TEXTS if name in value):
        return False
    if "raised" in value and not (isinstance(value["raised"], dict) and set(value["raised"]) == {"type", "message"}
                                  and all(_recorded_text(item) for item in value["raised"].values())):
        return False
    return isinstance(value["warnings"], list) and all(
        isinstance(item, list) and len(item) == 2 and all(_recorded_text(part) for part in item)
        for item in value["warnings"])
