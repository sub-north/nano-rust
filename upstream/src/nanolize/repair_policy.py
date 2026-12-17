# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select completed behavior failures without mistaking missing evidence for bugs.

This policy consumes verifier observations and the frozen capability plan. It
does not execute checks, change their results, infer causes from process output,
or authorize edits to verification inputs.
"""

from __future__ import annotations

import re



FROZEN_INPUT_ISSUES = frozenset({
    "original_tests_changed",
    # Of a candidate's comparison: the tests it holds are not the original's, or one is gone after
    # its checks ran. A test its checks added is the candidate's defect (checks_added_files below).
    "test_inventory_changed",
    "verification_inputs_changed",
    "checks_modified_verification_inputs",
    # Of a candidate's comparison: its checks changed or removed a file that was in its tree.
    "checks_modified_inputs",
    "checks_changed_head",
    # Verifier-owned settings deciding which tests run and how checks launch
    # differ from the frozen original.
    "test_runner_config_changed",
    "launcher_config_changed",
})
# Defects the candidate itself introduced (a module shadowing what the checks
# import; production code that reaches for the test runner or its report, or a
# run whose report did not hold the verifier's own cases as they must come out;
# source, test or dependency files its code wrote into the project while its checks
# ran, verification.added_files_issue). Its results are not evidence, but the author
# can repair the defect, so the offending paths are fed back instead of stopping as
# for frozen inputs.
CANDIDATE_DEFECT_ISSUES = frozenset({"import_shadowing", "test_machinery_referenced", "check_report_not_trusted",
                                     "checks_added_files",
                                     # An authored file names a release of one of the project's own packages
                                     # that the install holds and the checks are lent (dependencies.authored_reach).
                                     "authored_file_names_own_release",
                                     # A check's run on the candidate read such a release, and the original's run
                                     # of that check did not (own_release_watch): what the run itself recorded.
                                     "candidate_run_reads_own_release"})

# Of a job's candidate whose own preparation (the owner's recipes: the project's build) gave no build of it.
# The first is the reason of a check's result and of its comparison, which has regressed (verification.
# unbuilt_result, compare_result), and the kind of the failure an author is called for: a candidate that does
# not build is a wrong candidate, not an unmeasured one. It is no issue of a comparison and in neither class
# above: the checks' own rows say it, as executed failures. The second is the reason of a check that was not
# run and an issue of the whole comparison (unverified, a gap): the preparation was ended for a limit (its
# time, its memory) or could not be started, so nothing is known of the candidate and no author can repair it.
CANDIDATE_NOT_BUILT = "candidate_not_built"
PREPARATION_LIMIT = "candidate_preparation_limit_reached"

SLOW_CHECK_SECONDS = 60  # the leaf test policy's default light_seconds
# Why behavior repair stopped before every check passed; the best candidate is then
# delivered with what it still fails (see execution._repair_decision). The last: a candidate's
# checks changed frozen inputs, so its evidence is none, and a behavior-accepted candidate was
# saved, which is restored and delivered in its place.
STOP_REASONS = ("repair_stalled", "attempt_limit_reached", "repair_limit_reached", "time_exhausted",
                "token_limit_reached", "inconclusive_checks", "controller_stopped", "frozen_inputs_changed")
# The stops for a budget the owner can add to (time, tokens). With nothing accepted to deliver the
# job then waits for more instead of delivering what still fails (execution._repair_decision).
BUDGET_STOPS = ("time_exhausted", "token_limit_reached")
# How many optimization author calls a job may spend once behavior is accepted, unless its owner
# says another number (0-20): the one default of the command line, the MCP tool, the review
# service and the controller.
DEFAULT_MAX_OPTIMIZATION_ATTEMPTS = 2
# How many behavior and delivery repairs (the job's repair_attempts: author calls of the repair role
# that are no performance repair; a parallel group is one) a job may spend, unless its owner says
# another number (0-20) or None for no limit. A stop loss: one more than the most that five recorded
# runs of one project needed, the fifth repair of the longest of which was the one that held.
DEFAULT_MAX_BEHAVIOR_REPAIRS = 6
_INCOMPLETE_RESULTS = {
    "not_run": "not_run",
    "execution_failed": "execution_unavailable",
    "timed_out": "verification_timed_out",
    "output_limit_exceeded": "verification_output_incomplete",
    "output_incomplete": "verification_output_incomplete",
    "runtime_audit_failed": "runtime_evidence_incomplete",
}


# Terminal escape sequences, removed before output is parsed or recorded.
ANSI_SEQUENCE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# pytest's short summary. A node id starts with no parenthesis: unittest's last line is "FAILED (failures=1)".
_SUMMARY_LINE = re.compile(r"^(?:FAILED|ERROR) (?!\()(\S+)(?: - (.*))?$", re.M)
_VERBOSE_LINE = re.compile(r"^(\S+::\S+) (?:FAILED|ERROR)\b", re.M)
_FAILURE_SECTION = re.compile(r"^_{3,} (?:ERROR at (?:setup|teardown) of )?(.+?) _{3,}$")
_PYTEST_TOTALS = re.compile(r"^=* ?((?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?|rerun)"
                            r"(?:, )?)+|no tests ran) in [\d.]+s\b", re.M)
_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in ", re.M)
# unittest's heading of a test in the list of failures and errors it prints at the end, under a rule
# of its own: "FAIL: test_name (package.module.Class.test_name)" since Python 3.11,
# "(package.module.Class)" before; a subtest's parameters and a docstring's first line may follow.
# The check's output is the candidate's to write, so a heading is held to what one can be: a name
# and a dotted name of at most MAX_DOTTED parts after the first (a module's packages, its classes
# and the test), each of a bounded length, whatever follows them on the line (a subtest's
# parameters may be long). The pattern reads a bounded start of a line, so reading stays linear
# in the output.
MAX_DOTTED = 30
_UNITTEST_HEADING = re.compile(r"(?:FAIL|ERROR): (?P<name>\S{1,300}) \((?P<dotted>[A-Za-z_]\w{0,99}(?:\.[A-Za-z_]\w{0,99}){0,%d})\)" % MAX_DOTTED)
_UNITTEST_RULES = ("=" * 70, "-" * 70)  # before a heading, and after it and at the end of the list
_TRACEBACK = "Traceback (most recent call last):"
_UNITTEST_NOT_PASSED = re.compile(r"^(?:OK|FAILED) \((.*)\)$", re.M)


def behavior_repair_limit(config) -> int | None:
    """The owner's limit on the job's behavior and delivery repairs (``max_behavior_repairs``; None:
    none). A job whose configuration does not name it, as every job made before the setting, has
    the default."""
    return (config or {}).get("max_behavior_repairs", DEFAULT_MAX_BEHAVIOR_REPAIRS)


def behavior_repairs_left(config, progress) -> int | None:
    """How many behavior or delivery repairs the owner's limit still allows a job with ``progress``
    (its repair_attempts); None without a limit."""
    limit = behavior_repair_limit(config)
    return None if limit is None else max(0, limit - ((progress or {}).get("repair_attempts") or 0))


def _text(output) -> str:
    """Output text without terminal escapes: a string, or a result's stdout and stderr (unittest reports on stderr)."""
    if isinstance(output, dict):
        output = "\n".join(output.get(stream) for stream in ("stdout", "stderr") if isinstance(output.get(stream), str))
    return ANSI_SEQUENCE.sub("", output) if isinstance(output, str) else ""


def passed_tests(output) -> int | None:
    """How many tests passed by the final pytest or unittest summary line; None without one.

    unittest counts a test method once in ``Ran N tests`` and each of its failing subtests in
    ``FAILED (failures=..., errors=...)``, so the two do not subtract. Where its list of
    failures and errors is read (_unittest_blocks, of that run), the tests that failed are the
    distinct tests its headings name; the summary's failures and errors count only where no
    heading is read. What else did not pass (skipped, expected failures, unexpected successes)
    is the summary's."""
    text = _text(output)
    totals = _PYTEST_TOTALS.findall(text)
    if totals:
        found = re.search(r"(\d+) passed", totals[-1])
        return int(found.group(1)) if found else 0
    lines = text.splitlines()
    runs = [index for index, line in enumerate(lines) if _UNITTEST_RAN.match(line)]
    if not runs:
        return None
    others = _UNITTEST_NOT_PASSED.findall(text)
    counted = {name.strip(): int(number) for name, number in re.findall(r"([a-z ]+)=(\d+)", others[-1] if others else "")}
    named = {(heading.group("name"), heading.group("dotted")) for heading, _ in _unittest_blocks(lines[runs[-2] if len(runs) > 1 else 0:runs[-1]])}
    failed = len(named) if named else counted.get("failures", 0) + counted.get("errors", 0)
    ran = int(_UNITTEST_RAN.match(lines[runs[-1]]).group(1))
    return max(0, ran - failed - sum(number for name, number in counted.items() if name not in {"failures", "errors"}))


def _unittest_blocks(lines):
    """unittest's list of failures and errors among the lines of a check's output: for each, the
    match of its heading (_UNITTEST_HEADING, under a rule of "=") and the lines that stand under
    it up to unittest's next rule. Every line is passed once."""
    index = 1
    while index < len(lines):
        heading = _UNITTEST_HEADING.match(lines[index]) if lines[index - 1] == _UNITTEST_RULES[0] else None
        if heading is None:
            index += 1
            continue
        end = index + 1
        while end < len(lines) and lines[end] != _UNITTEST_RULES[0] and not (
                lines[end] == _UNITTEST_RULES[1] and end - index > 2):
            end += 1
        yield heading, lines[index + 1:end]
        index = end


def _unittest_error(body):
    """The line that says why a test of unittest's list failed, for the owner's record
    (failing_tests): where it stands among the lines under the test's heading, the first line
    after the last traceback that is not indented (the frames and the source lines they quote
    are); None without one. No author is told it, and nothing else under a heading is read:
    what unittest prints there is free text that the test and the code under test write into
    too (assertion_feedback says why no compared value is read from it)."""
    last = max((at for at, below in enumerate(body) if below == _TRACEBACK), default=None)
    return None if last is None else next(
        (at for at in range(last + 1, len(body)) if body[at] and not body[at][0].isspace()), None)


def failing_tests(output, files=()) -> dict:
    """The failing tests a check's output names, as pytest node ids, each mapped to a one-line
    reason or None.

    Of pytest, both the short test summary (``FAILED <id> - <reason>``) and verbose result lines
    (``<id> FAILED``) count, because projects often run ``-v`` with a summary that
    leaves failures out. Without a summary reason, the reason is the first ``E`` line
    of that test's failure section. Repeats are dropped.

    Of unittest, the headings of its list of failures and errors count (_UNITTEST_HEADING), each
    named as pytest would name the test (_unittest_node) so that one rule compares both with a
    check's declared test files: ``files`` are those, by which a module that unittest names from
    where it started is known. The reason is the last error line of the traceback under the
    heading. A test method whose subtests failed is headed once for each and is one test.
    """
    text = _text(output)
    found = {}
    for match in _SUMMARY_LINE.finditer(text):
        found.setdefault(match.group(1), match.group(2) or None)
    for match in _VERBOSE_LINE.finditer(text):
        found.setdefault(match.group(1), None)
    # A failure section is headed by the node id without its file: "Class.test[param]".
    pending = {".".join(node.split("::")[1:]): node for node, reason in found.items() if reason is None}
    section = None
    lines = text.splitlines()
    for line in lines if pending else ():
        header = _FAILURE_SECTION.match(line)
        if header:
            section = pending.get(header.group(1))
        elif section and found[section] is None and line.startswith("E "):
            found[section] = line[1:].strip() or None
    for heading, body in _unittest_blocks(lines):
        doctest = body[0][len("Doctest: "):] if body and body[0].startswith("Doctest: ") else None
        at = None if doctest else _unittest_error(body)
        found.setdefault(_unittest_node(heading.group("name"), heading.group("dotted"), files, doctest), None if at is None else body[at].strip())
    return found


def _unittest_node(name, dotted, files=(), doctest=None):
    """The pytest node id of the test that unittest heads ``name (dotted)``:
    ``path/of/module.py::Class::name``.

    ``dotted`` is the module, the class and, since Python 3.11, the test's name again. Which part
    ends the module is not written: it is the longest leading part that is one of ``files`` (the
    check's declared test files), where one of them is that module or ends with it (unittest
    names a module from where it started: ``discover -s tests`` says ``test_more`` for
    tests/test_more.py), and it is known to be one alone; else every part but the last, which is
    the class. A file that was run itself is ``__main__``: the one declared file, where there is
    one. Named without a class: a module that could not be imported (unittest reports it as a
    test of its own, under the module's name), ``setUpModule`` and ``tearDownModule``, and a
    doctest (``doctest``: the name unittest prints under the heading), which pytest names by the
    file and the object's dotted name."""
    def path(parts):
        spelled = "/".join(parts) + ".py"
        declared = [file for file in files if file == spelled or file.endswith("/" + spelled)]
        if parts == ["__main__"] and len(files) == 1:
            declared = list(files)
        return (declared[0], True) if len(declared) == 1 else (spelled, False)

    parts = dotted.split(".")
    if parts[:3] == ["unittest", "loader", "_FailedTest"]:
        return path(name.split("."))[0]
    if doctest:
        return path(parts)[0] + "::" + doctest
    if name in {"setUpModule", "tearDownModule"}:
        return path(parts)[0] + "::" + name
    if len(parts) > 2 and parts[-1] == name:
        parts = parts[:-1]
    for end in range(len(parts) - 1, 0, -1):
        file, known = path(parts[:end])
        if known:
            return "::".join([file, *parts[end:], name])
    return "::".join([path(parts[:-1] or parts)[0], *parts[-1:], name])


# An error's ``coupling``: its check reads a private name of the original that no contract states.
COUPLING = "private_structure"


def _contract(plan):
    """What tells whether a name is private structure in the job of ``plan``, as a conversion and
    the freeze audit are told it: (the names the manifest's external contract states, the dotted
    names of the project's modules, the contract's names with what each lies in), or None for a
    manifest that declares no contract. The modules are named from the paths of the plan's source
    (graph_contract.module_name), with the contract's names as the evidence for namespace
    packages. No file is read here, so what the project's own files import is no such evidence,
    as it is for the audit (module_names); a plan whose source holds no Python file names no
    module, and a private module is then not told from any other private name. The third part is
    made once for a comparison (graph_contract._prefixes): asked for every missing name anew, a
    contract of thousands of names cost a repair seconds."""
    from . import graph_contract
    manifest = plan.get("manifest")
    if not graph_contract.enabled(manifest):
        return None
    external, files = set(graph_contract.names(manifest)), set(plan.get("inventory") or ())
    evidence = graph_contract.module_evidence(external)
    modules = {graph_contract.module_name(name, files, evidence) for name in files if name.endswith(".py")} - {None}
    return external, modules, graph_contract._prefixes(external)


def _private(name, contract=None):
    """Whether the dotted ``name`` is private structure: it has a private part (one that starts
    with an underscore, other than a ``__name__``, a name of the form ``_x_`` (an Enum's own),
    ``_`` alone and, as the last part, a namedtuple's method) that the external contract does not
    state. The judge is the one of the conversion and of the freeze audit
    (graph_contract.unstated_private, by the rule private_structure states): a member that a
    listed module stands for and a name that was stated for a kept check are none, and a check
    that reads one is a criterion like any other.

    A name with a dunder part is asked twice, as the error names it and with every dunder part
    left out (graph_contract.without_dunders), which is how a reading of a test asks it, and it
    is private structure only where both answers say so. So a name is none where, without its
    dunder parts, it is one the contract covers or no private name at all, which is where a
    reading of a test finds nothing: ``pkg._util.__version__`` and ``pkg._util.__class__.clamp``
    where the contract lists ``pkg._util.clamp``; ``pkg.core.Point._replace.__doc__``, a
    namedtuple's own method with dunder parts alone behind it, with or without a contract. What
    the contract does not cover behind a dunder part keeps the mark, another member as a private
    one (``pkg._util.__dict__.other`` and ``pkg._util.__dict__._hidden`` beside the listed
    ``pkg._util.clamp``). And a name that the contract states as it is written is none either,
    also where one of its parts is a module's own dunder name (``pkg.__main__._run``): the
    freeze audit, which asks of ``pkg._run`` alone, calls a test that uses it private structure,
    but a repair that marked the error would tell controller and author that no contract states
    a name the contract states. The limit of asking both ways: a member of such a module with a
    namesake that the contract states in the package above (``pkg.__main__._run`` where the
    contract states another object, ``pkg._run``) is private, nothing states it, and its error
    carries no mark, as a reading of a test finds nothing there: a true hint less, and no false
    sentence.

    ``contract``: _contract of the job's plan. None where the manifest declares no contract: a
    private part alone decides there, as nothing states any name."""
    from .graph_contract import unstated_private, without_dunders
    external, modules, within = contract or ((), (), None)
    return all(unstated_private(asked, external, modules, within) is not None
               for asked in dict.fromkeys((name, without_dunders(name))))


def _whose(error, original=None):
    """``error`` as an author may see it, with whose requirement it is as its ``origin``: for a
    requirement pip could not resolve that the candidate's pyproject.toml declares
    (failure_digest's ``requirement``, in the table ``declared``). ``original`` is what the
    original's pyproject.toml declares, as the baseline recorded it (the scope evidence's
    ``declared_requirements``: {table: {name: [{"sha256", "releases"}, ...]}}, only the tables
    that state their requirements completely), or a function that gives it, asked only for
    such an error.

    ``environment`` where the original declares the same requirement in the same table (the
    same digest of the whole requirement in its normal form): the original requires it too,
    and where the check ran no distribution of it can be had. ``candidate`` where the record
    holds that table and, under that name, nothing, or only requirements that certainly allow
    other versions (two ranges of releases that are plain to say and differ). Decided by the
    requirement, never by the file: a candidate's pyproject.toml is its author's, and
    integration moves the runner's tables in it. In every other case nothing is known and the
    origin stays as it is: nothing recorded, a table the record does not hold (the original
    states those requirements elsewhere, or its file does not parse), a requirement that is
    written otherwise and may mean the same. What the error holds for this comparison alone
    is left out (failure_digest.COMPARED)."""
    from .failure_digest import COMPARED, DEPENDENCY, _requirement_name
    requirement, table = error.get("requirement"), error.get("declared")
    digest, releases = (error.get(key) for key in COMPARED)
    error = {key: value for key, value in error.items() if key not in COMPARED}
    if error.get("type") != DEPENDENCY or not isinstance(requirement, str) or not isinstance(table, str) or not isinstance(digest, str):
        return error
    original = original() if callable(original) else original
    names = original.get(table) if isinstance(original, dict) else None
    if not isinstance(names, dict):
        return error
    declared = names.get(_requirement_name(requirement), [])
    if not isinstance(declared, list) or not all(isinstance(item, dict) for item in declared):
        return error
    if any(item.get("sha256") == digest for item in declared):
        return {**error, "origin": "environment"}
    other = all(isinstance(item.get("releases"), str) and isinstance(releases, str) and item["releases"] != releases for item in declared)
    return {**error, "origin": "candidate"} if other else error


def _named(error, imports, members, contract=None):
    """``error`` as an author may see what it says is missing (failure_digest's ``missing`` and
    ``missing_member``): a ``missing`` name stays only when the check imports it (``imports``, or
    a package above one of them). A ``missing_member`` (``Class.name``) is never kept as it is:
    it becomes the ``missing`` name ``module.Class.name`` where the error did not come out of the
    candidate's own code (a result kept from before the digest left the field out there may
    hold it) and one of ``imports`` is a class of
    that bare name that binds the member in the original (``members``: {a class as a check
    imports it: the names it binds}, the scope evidence's ``class_members``), the first of them
    by name where several do. A name that is kept and is private structure (_private, with
    ``contract``: a private part that the job's external contract does not state) marks the
    error as the check's coupling to private structure (COUPLING), unless the error came out of
    the candidate's own code: then the candidate read the name, not the check."""
    from . import failure_digest
    told = {key: value for key, value in error.items() if key not in {"missing", "missing_member", "coupling"}}
    missing, member = error.get("missing"), error.get("missing_member")
    if isinstance(missing, str) and failure_digest.imported_by(imports, missing):
        told["missing"] = missing
    elif isinstance(member, str) and isinstance(members, dict) and error.get("origin") not in failure_digest.OWN:
        owner, _, name = member.partition(".")
        owners = sorted(known for known in imports if isinstance(known, str) and known.rpartition(".")[2] == owner
                        and isinstance(members.get(known), list) and name in members[known])
        if owners:
            told["missing"] = owners[0] + "." + name
    if "missing" in told and _private(told["missing"], contract) and error.get("origin") not in failure_digest.OWN:
        told["coupling"] = COUPLING
    return told


def told_missing_file(error, differing=(), absent=()):
    """The file an author may be told that a check could not open, as a path from the top of the
    repository, or None: what failure_digest read from the error's message (``missing_file``, or
    ``missing_tail`` for a path outside the tree the check ran in), kept only on the comparison's
    own evidence. The candidate writes the message, so what is told is always a path of the
    comparison's record, never a part of the message.

    ``differing`` are the paths at which the candidate's files differ from the original's and
    ``absent`` those of them that the original holds and the candidate does not (the report's
    ``changes``). A path of plain names is told where the files differ there, as it always was:
    for a file that is missing, that is a file the original has. A path with a hidden name (a
    template under ``.meta``) only where the original holds the file and the candidate lacks it.
    A tail, the digests of what a path in a copy a test made elsewhere ends with, names the one
    file of ``absent`` whose whole path's digest is among them, where that can be the name of a
    data or configuration file (failure_digest.data_file) and lies below a directory: a file at
    the top of the repository is not named this way (a path that ends with README.md may be any
    file a test wrote), and with several such files nothing says which was meant, so none is
    named. Never a file that
    other tools run or obey (rewrite.acted_on): what an author writes there is left out of
    every candidate, so the next round would tell it the same again."""
    from . import failure_digest
    from .rewrite import acted_on
    named, tail = error.get("missing_file"), error.get("missing_tail")
    if isinstance(named, str):
        evidence = absent if failure_digest.hidden(named) else differing
        return named if named in evidence and not acted_on(named) else None
    if not isinstance(tail, str) or not tail:
        return None
    ends = set(tail.split())
    found = [name for name in absent if isinstance(name, str) and "/" in name and failure_digest.path_digest(name) in ends
             and failure_digest.data_file(name) and not acted_on(name)]
    return found[0] if len(found) == 1 else None


CARRIED = "carried"  # the origin of an error whose frame is a file of the original that the edition carries
_PLACE = re.compile(r"(?P<path>[^\n]+?):\d+(?: in [^\n]*)?")  # failure_digest's ``where``: path, line, function


def _whose_file(error, carried, differing):
    """``error`` with the origin ``carried`` where it says ``candidate`` and the file of its frame
    (``where``) is one the plan carries (``carried``: capabilities.carried_paths, the files the
    verifier puts into every candidate unchanged: a test helper, a set-up file), which no author
    wrote and none may change. failure_digest calls every source file of the tree that is no test
    the candidate's, since it reads one tree and knows no plan. A carried file that the comparison
    lists among the files that differ from the original's (``differing``) is not the file the
    plan carried, and stays the candidate's; so does every file of a plan that carries nothing (a
    candidate that is the original edited in place holds unchanged files that are its own).

    This holds for every ecosystem: a Python job whose plan carries a file is told ``carried`` for
    an error raised there, which it was not before, since the file is as little its author's to
    change; a job that carries nothing is told what it was. And for an error of origin
    ``library``, whose frame is the tree's file that called the library: a project's own
    transform is such a file, and every test that Babel failed under it named its line."""
    # A library's error has the frame of the tree's file that called the library: where that file is carried,
    # the author is sent to a file that is not its own, as for an error the file raised itself.
    place = _PLACE.fullmatch(error.get("where") or "") if carried and error.get("origin") in ("candidate", "library") else None
    return {**error, "origin": CARRIED} if place and place.group("path") in carried and place.group("path") not in differing \
        else error


def _errors(previous, current, imports=(), files=(), members=None, requirements=None, absent=(), carried=(),
            contract=None):
    """What went wrong in a failed check, as far as an author may see it (failure_digest).

    With case reports on both sides: the errors of the cases that passed on the original and no
    longer pass, and of the cases the original did not have (a test file that no longer imports is
    reported under a case of its own, not under the cases it lost). Otherwise the errors the run
    kept from its plain output (``output_errors``, read
    where the tree was known), or the final error of each Python traceback in that output.
    ``imports`` are the names the check statically imports: an import error keeps its ``missing``
    name only when the check itself imports it, so the field can say nothing else. ``members``
    is what the classes that the checks import bind in the original: a member that an error says
    a class lacks is named only for a class this check imports that binds it (_named).
    ``files`` are the paths at which the candidate's files differ from the original's and
    ``absent`` those the original holds and the candidate does not: an error names a
    ``missing_file`` only on that evidence (told_missing_file), and what the digest kept of a
    path outside the tree (``missing_tail``) is never told. ``requirements`` is what the
    original declares to require: by it a requirement pip could not resolve says whose it is
    (_whose). ``carried`` are the files the plan carries: an error whose frame is one of them
    says so (_whose_file). ``contract`` is what the job's external contract states (_contract): by
    it a missing name is private structure or not (_named).
    """
    from . import failure_digest
    before, after, reported = previous.get("case_status"), current.get("case_status"), current.get("case_errors")
    if isinstance(before, dict) and isinstance(after, dict) and isinstance(reported, dict):
        found = [reported.get(case) for case, value in before.items() if value == "passed" and after.get(case) != "passed"]
        found += [error for case, error in reported.items() if case not in before]
    elif isinstance(current.get("output_errors"), list):
        found = current["output_errors"]
    else:
        found = failure_digest.from_output(_text(current))
    told = []
    for error in found:
        if isinstance(error, dict):
            lacking = told_missing_file(error, files, absent)
            named = _whose(_named(error, imports, members, contract), requirements)
            told.append(_whose_file({**{key: value for key, value in named.items()
                                        if key not in {"missing_file", "missing_tail"}},
                                     **({"missing_file": lacking} if lacking else {})}, carried, files))
    errors, omitted = failure_digest.summarize(told)
    return {"errors": errors, **({"omitted_errors": omitted} if omitted else {})} if errors else {}


_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")  # a dotted name of plain words


def _program_names(check):
    """The dotted names the program of a check's own command names: what the code after ``-c`` and
    the code on its stdin import and read from what they import (through the names they give it,
    as graph_contract.uses follows them), and the module a command runs with ``-m``. A script the
    command runs is not its program: in the candidate's tree the candidate writes that. Text that
    does not parse names nothing."""
    import ast

    from .graph_contract import inline_sources, uses
    argv = [item for item in check.get("argv") or [] if isinstance(item, str)]
    names = {module for flag, module in zip(argv, argv[1:]) if flag == "-m" and _MODULE.fullmatch(module)}
    for source in [*inline_sources(check), *([check["stdin"]] if isinstance(check.get("stdin"), str) else [])]:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        tops = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        tops |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module and not node.level}
        names |= {name for name in uses(source, tops) or () if _MODULE.fullmatch(name)}
    return names


def owner_check_errors(check, result, original=None):
    """What went wrong in a failed check its owner wrote for the candidate to satisfy (an installation
    or delivery check ``check`` with its ``result``), as far as an author may see it: the errors of
    its output (failure_digest), read where it ran or from the output it kept. A requirement that
    pip could not resolve says whose it is where ``original`` tells what the original declares to
    require (the baseline's record, or a function that reads it): the original's own, which the
    place where the check ran cannot provide, or the candidate's (_whose).
    ``missing`` stays
    only when the check's own program names it (_program_names: that name, or a package above
    it), as a behavior check keeps it only for what it imports: the candidate writes the message,
    so the field may say nothing but one of the few names the owner's program spells. A
    ``missing_file`` is never kept here, nor what the digest kept of a path outside the tree
    (``missing_tail``): no comparison with the original says which files those are.
    Neither is a ``missing_member``: nothing says what a class binds in the original."""
    from . import failure_digest
    found = result.get("output_errors")
    found = found if isinstance(found, list) else failure_digest.from_output(_text(result))
    names = _program_names(check)
    asked = []

    def recorded():  # what the original declares, read once and only for an error that names a requirement
        if not asked:
            asked.append(original() if callable(original) else original)
        return asked[0]
    found = [{key: value for key, value in _whose(error, recorded).items()
              if key not in {"missing_file", "missing_tail", "missing_member", "coupling"}
              and (key != "missing" or failure_digest.imported_by(names, value))}
             for error in found if isinstance(error, dict)]
    errors, omitted = failure_digest.summarize(found)
    return {"errors": errors, **({"omitted_errors": omitted} if omitted else {})} if errors else {}


def count_error(report, error):
    """What an author may see of the error of a failed case of a count check (capabilities.count_checks)
    in the comparison ``report``: its ``type`` and, where the case could not open a file, the
    ``missing_file`` an error of a failed behavior check would keep (told_missing_file, on the
    comparison's own record of where the candidate's files differ from the original's and which
    of the original's it lacks: so also a template in a hidden directory that the candidate does
    not have, read from the end of a path in a copy the test made). Nothing else of the case's
    error (``error``, a case report's entry) is an author's: no frame, no name, no part of the
    message, and never what the test compared."""
    changes = report.get("changes") if isinstance(report.get("changes"), dict) else {}
    differing, absent = ({name for name in (changes.get(key) if isinstance(changes.get(key), list) else []) if isinstance(name, str)}
                         for key in ("files", "absent"))
    kind, path = error.get("type"), told_missing_file(error, differing, absent)
    return {**({"type": kind} if isinstance(kind, str) else {}), **({"missing_file": path} if path else {})}


MAX_DOCSTRINGS = 20  # objects a failed obligation names for their docstring examples


def _discovered(plan, previous, current):
    """What a failed check says of cases it finds in the code under test, for the author: no test
    names, only how many tests ran and which of the author's own objects are meant.

    ``cases_run``: how many tests the runner said it ran on the original and now, where it ran
    fewer (a runner without case reports, verification._tests_ran). ``docstring_examples``: the
    objects of production files (the plan's inventory) whose docstring the check ran as a doctest
    on the original and whose case no longer passes: the docstring is gone, holds other examples
    than the original's (docstring_examples), or its examples fail. Named as the doctest names
    them, ``module.Class.method``; a doctest of a test file is a test and is not named.

    The examples are in the original's file, which a repair reads only when it is lent the
    capability that owns the file. That need not be a capability the check names (a doctest check
    of the whole package names none, or another one), so the selected capabilities that own these
    files are listed too (``docstring_capabilities``), and source_reference lends their files with
    those of the check's own. An object whose file belongs to no selected capability can be lent
    nothing: it is listed apart (``docstring_examples_unlendable``)."""
    found = {}
    before, now = previous.get("tests_ran"), current.get("tests_ran")
    if type(before) is int and type(now) is int and now < before:
        found["cases_run"] = {"original": before, "candidate": now}
    pinned, after = previous.get("docstring_examples"), current.get("case_status")
    if isinstance(pinned, dict) and isinstance(after, dict):
        inventory, kept, owners = set(plan.get("inventory") or ()), set(plan.get("selection", {}).get("kept", [])), {}
        for node in plan.get("capabilities") or []:
            for path in node.get("files", []) if node.get("id") in kept else ():
                owners.setdefault(path, set()).add(node["id"])
        lost = sorted((case.partition("::")[2], case.partition("::")[0].replace(".", "/") + ".py")
                      for case in pinned if after.get(case) != "passed")
        lost = [(name, path) for name, path in lost if path in inventory]
        names = [name for name, path in lost if owners.get(path)]
        apart = [name for name, path in lost if not owners.get(path)]
        if names:
            found["docstring_examples"] = names[:MAX_DOCSTRINGS]
            found["docstring_capabilities"] = sorted({name for _, path in lost for name in owners.get(path, ())})
            if len(names) > MAX_DOCSTRINGS:
                found["omitted_docstring_examples"] = len(names) - MAX_DOCSTRINGS
        if apart:
            found["docstring_examples_unlendable"] = apart[:MAX_DOCSTRINGS]
    return found


def _lost(previous, current):
    """The cases of a check that passed on the original and no longer pass, by their identities in
    the case reports of both sides; None without a report on either side."""
    before, after = previous.get("case_status"), current.get("case_status")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    return [case for case, value in before.items() if value == "passed" and after.get(case) != "passed"]


_SCRIPT_ENDINGS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".json")
# What a TypeScript project writes for a file of another ending: "./x.js" names x.ts.
_WRITTEN_AS = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
MAX_MODULE = 300  # characters of what a file asked for


def _asked_of_the_original(module, asked_from, lent):
    """The file of ``lent`` (the original's source files of the selected capabilities) that the
    specifier ``module`` names when the file ``asked_from`` writes it, or None: a relative
    specifier, placed from that file's directory, as it stands, under the ending a TypeScript
    project means by the one it writes, with a script's ending added, or as a directory's index.
    A package's name, an alias and a path that leaves the tree name nothing."""
    import posixpath
    if not isinstance(module, str) or not module.startswith(("./", "../")) or len(module) > 400:
        return None
    place = posixpath.normpath(posixpath.join(posixpath.dirname(asked_from), module))
    if place.startswith(("../", "/")) or place in ("..", "."):
        return None
    stem, ending = posixpath.splitext(place)
    names = [place, *(stem + other for other in _WRITTEN_AS.get(ending, ())),
             *(place + other for other in _SCRIPT_ENDINGS), *(place + "/index" + other for other in _SCRIPT_ENDINGS)]
    return next((name for name in names if name in lent), None)


MAX_TRANSFORM_MESSAGE = 300  # characters of what a transform says of a file
MAX_TRANSFORM_SOURCE = 200   # characters of the file's own line at that place


def transform_told(record, known):
    """One record of a file that a transform refused (case_reports.asked_transform) as a repair is
    told it, or None: only for a file the job knows as the candidate's (``known``, _known). The
    file, the line and column where the record has them, the first line of what the transform
    says and the file's own line at that place, each printable and cut."""
    if not isinstance(record, dict) or not isinstance(record.get("file"), str) or record["file"] not in known \
            or not isinstance(record.get("message"), str) or not record["message"].strip():
        return None
    told = {"file": _cut(_printable(record["file"]), MAX_DEFECT_FINDING)}
    for key in ("line", "column"):
        if type(record.get(key)) is int and 0 < record[key] < 10 ** 7:
            told[key] = record[key]
    told["message"] = _cut(_printable(record["message"].strip()), MAX_TRANSFORM_MESSAGE)
    if isinstance(record.get("source"), str) and record["source"].strip() and "line" in told:
        told["source"] = _cut(_printable(record["source"].strip()), MAX_TRANSFORM_SOURCE)
    return told


def _transforms(previous, current, known):
    """What a repair is told of the files the project's transform refused (assertion_feedback says
    why, and the limits): one entry a file, among the cases that passed on the original and no
    longer pass and the cases the original did not have (the report's ``case_transforms``), and,
    for a run that ended without a case report, what its plain output said (``output_transform``)."""
    said = current.get("case_transforms")
    before, after = previous.get("case_status"), current.get("case_status")
    records = []
    if isinstance(said, dict) and isinstance(after, dict):
        before = before if isinstance(before, dict) else {}
        records = [record for case, record in said.items()
                   if after.get(case) != "passed" and not (case in before and before[case] != "passed")]
    if isinstance(current.get("output_transform"), dict) and not isinstance(after, dict):
        records.append(current["output_transform"])
    found = {}
    for record in records:
        told = transform_told(record, known)
        if told and told["file"] not in found:
            found[told["file"]] = told
    return list(found.values())


def _modules(previous, current, known, lent):
    """What a repair is told of the modules a check's cases could not find (assertion_feedback
    says why, and the limits): one entry for each distinct finding among the cases that passed on
    the original and no longer pass, and the cases the original did not have (a test file that
    does not load is such a case), from the report's ``case_modules``; and, for a run that ended
    without a case report, what its plain output said (``output_module``).

    - The file that asked is one the job knows as the candidate's (``known``, _known) and holds
      what it asked for as a text of its own (the record's ``written``): {``from``: that file,
      ``module``: what it asked for}, each printable and cut.
    - Any other file asked: what it wrote is not told. {``original``: path} where what it asked
      for is a file of ``lent`` (the original's source files of the selected capabilities, without
      what a check names), read from that file's place (_asked_of_the_original): a module of the
      original that the checks load and the candidate does not hold.
    - Nothing otherwise."""
    said = current.get("case_modules")
    before, after = previous.get("case_status"), current.get("case_status")
    records = []
    if isinstance(said, dict) and isinstance(after, dict):
        before = before if isinstance(before, dict) else {}
        records = [record for case, record in said.items()
                   if after.get(case) != "passed" and not (case in before and before[case] != "passed")]
    if isinstance(current.get("output_module"), dict) and not isinstance(after, dict):
        records.append(current["output_module"])  # the runner ended before its report: what its output says
    found = []
    for record in records:
        if not isinstance(record, dict):
            continue
        module, asked_from = record.get("module"), record.get("from")
        if not isinstance(module, str) or not isinstance(asked_from, str) or not module or not asked_from:
            continue
        if asked_from in known:
            if record.get("written") is not True:
                continue
            entry = {"from": _cut(_printable(asked_from), MAX_DEFECT_FINDING), "module": _cut(_printable(module), MAX_MODULE)}
        elif original := _asked_of_the_original(module, asked_from, lent):
            entry = {"original": original}
        else:
            continue
        if entry not in found:
            found.append(entry)
    return found


def _assertions(declaration, previous, current, known=frozenset(), lent=frozenset()):
    """What the failed assertions of a check's lost cases compared, for a repair (assertion_feedback):
    for at most MAX_CASES cases, the lines the case report kept (``case_assertions``);
    ``omitted_assertions`` counts the cases beyond those. A case of a Jest or vitest report that
    compared nothing a runner states, and ended in an error that a file the job knows as the
    candidate's raised (``known``, _known), is among them with that error's message instead
    (``raised`` in place of ``compared``, from the report's ``case_messages``; assertion_feedback
    says when a message is told), once for each distinct message; so for what two cases compared
    alike. Before them stand the files
    the project's transform refused (``transform_failed``, _transforms) and the modules the
    check's cases could not find (``missing_module``, _modules; ``lent`` are the original's
    files that another file's request may be named by). No test is named. A failed case of a
    scenario check is: by its scenario function (``case``, scenarios.case_name: never the file,
    and nothing for a name that function does not let out), which says which use of the capability
    failed where the line alone does not. A check that is a program of its own has no case report:
    the line a second run of it found (probe_diagnosis) stands for the whole check. Nothing where
    neither says anything: so for a check that unittest itself ran, which has no case report
    and whose printed list of failures is not read for this (assertion_feedback says why; what
    an earlier reading kept of it in a result, ``output_assertions``, is not read either)."""
    from .assertion_feedback import MAX_CASES, stated
    from .probe_diagnosis import CASE
    from .scenarios import case_name
    said, lost = current.get("case_assertions"), _lost(previous, current)
    messages = current.get("case_messages") if isinstance(current.get("case_messages"), dict) else {}
    modules = [*({"transform_failed": entry} for entry in _transforms(previous, current, known)),
               *({"missing_module": entry} for entry in _modules(previous, current, known, lent))]
    if not isinstance(said, dict):
        if not messages and not modules:
            return {}
        said = {}
    if lost is None:  # no case report on a side: the check's own program, when a second run said what it compared
        lost = [CASE] if CASE in said else []
    found, again = list(modules), 0
    for case in lost:
        lines = stated(said.get(case))
        if lines:
            name = case_name(case) if declaration.get("scenario") else None
            entry = {"compared": lines, **({"case": name} if name else {})}
            if entry in found:
                again += 1  # what another case compared, line for line: said once
            else:
                found.append(entry)
        elif isinstance(messages.get(case), dict) and messages[case].get("from") in known \
                and stated(messages[case].get("lines")):
            entry = {"raised": stated(messages[case]["lines"])}
            if entry in found:
                again += 1  # the same message of another case: said once, the case counted with those not listed
            else:
                found.append(entry)
    if not found:
        return {}
    omitted = max(0, len(found) - MAX_CASES) + again
    return {"assertions": found[:MAX_CASES], **({"omitted_assertions": omitted} if omitted else {})}


def _output_difference(declaration, previous, current, trees=None):
    """Where the output of a check's program first differs from the original's, for a repair
    (assertion_feedback.first_difference): only for a check that compares what a program of its
    own prints, given in its command (probe_diagnosis.program), that names no test and reads no
    file the verifier keeps for it (no ``test_nodes``, no ``inputs``). A scenario's output is the
    verifier's recording of its cases, and what a test runner or a test file prints holds the
    names of tests, whether or not a case report came with it: none of those is ever read here.

    For a check whose output on the original differs with the tree it runs in (the baseline's mark
    on ``previous``), the place is looked for where the comparison found a difference
    (differs_with_tree_alone): in the streams that differ with the tree only where the comparison
    read them (``trees``: the two trees, which the comparison's record keeps when it did), and
    not at all otherwise. Each side is shown with its own tree's path as a token
    (assertion_feedback.without_tree; the author's text says what the token stands for): so the
    first line that differs is one the candidate can change, and no author is shown the path of
    the original's worktree in it (a line is cleaned by a pattern for paths, which does not take
    one that follows ``-I``). The comparison itself never reads the token."""
    from .assertion_feedback import first_difference, without_tree
    from .probe_diagnosis import program
    if (declaration.get("scenario") or program(declaration) is None or declaration.get("inputs")
            or declaration.get("test_nodes") or isinstance(previous.get("case_status"), dict)
            or isinstance(current.get("case_status"), dict)):
        return {}
    mark = previous.get("tree_dependent")
    if isinstance(mark, dict):
        previous, current = dict(previous), dict(current)
        read = mark.get("paths_alone") is True and isinstance(trees, (list, tuple)) and len(trees) == 2
        for stream in mark.get("streams") if isinstance(mark.get("streams"), list) else ():
            if isinstance(previous.get(stream), str) and isinstance(current.get(stream), str):
                if read:
                    previous[stream], current[stream] = without_tree(previous[stream], trees[0]), without_tree(current[stream], trees[1])
                else:
                    current[stream] = previous[stream]  # nothing of this stream is the candidate's to change
    found = first_difference(previous, current)
    return {"output_difference": found} if found else {}


# Why a retained check is no criterion for any candidate: the original itself did not pass it
# (``failed_on_original``), passed it once and then not the same way (``flaky_on_original``), or
# printed something else on each run (``unstable_output_on_original``: its exit status and its
# reported cases still compare, its output does not). Such a check never was an oracle. It is
# listed apart (a report's and a classification's ``not_criteria``) and is neither a failure to
# repair nor a gap that keeps a comparison unverified. It still leaves the original baseline
# unverified (verification.observe_baseline's issues, ORIGINAL_ISSUES below), so a delivery on it
# is never a success (job_tools.acceptance's original_coverage_incomplete).
NOT_CRITERIA = ("failed_on_original", "flaky_on_original", "unstable_output_on_original", "unstable_cases_on_original",
                "excluded_cannot_run_here", "fails_in_scope_baseline", "tree_dependent_output")
# ``unstable_cases_on_original``: a scenario check none of whose cases showed the same in every run on
# the original (verification.compare_result's ``unstable_baseline_cases``). A scenario whose stable
# cases are known is judged by those (scenarios.stable) and is a criterion; this one has nothing
# left to compare, since the scenario runner exits 0 whatever its calls do.
UNSTABLE_CASES = "unstable_cases_on_original"
# The last: a check that cannot be executed where the job's checks run (it needs a GPU) and that
# the job's owner excluded for that reason (check_executor.EXCLUDED). It ran on neither side.
EXCLUDED = "excluded_cannot_run_here"
# And one that is no fact about the original's own run: the original no longer passes the check once
# what the job's selection removes is taken out of it (scope_baseline). The job's freeze found that
# in its scope baseline tree, and a comparison that is told (capability_verification's
# ``_scope_failures``) marks a check so where the candidate loses nothing beyond what that tree
# loses: status unverified with this reason. No author can repair it without writing the removed
# capability back, so it is no failure and nothing a repair is asked for. It is a gap of the
# scope: job_tools.acceptance names it under original_coverage_incomplete, with the checks the
# original left without an oracle. A case the candidate loses beyond those is its own, and the
# check then stays regressed.
SCOPE_FAILURE = "fails_in_scope_baseline"
# And one more fact about the original's own run: an output check printed something else in a copy
# of the original's tree at another path (verification._run_checks_here marks its result
# ``tree_dependent``; the baseline's issue, the comparison's reason and this code are one word). Its
# output names the tree it ran in, or differs with the place, and a candidate always runs in another
# tree: that output is no oracle, as one that differs from run to run is none, and the check is
# judged by its exit status and its reported cases alone.
TREE_DEPENDENT = "tree_dependent_output"
# The reasons under which a check stays a criterion by its exit status and cases: its output on the
# original is no oracle, and a comparison that found nothing else against it counts it as passed
# (criteria). Under every other reason of NOT_CRITERIA a check is no criterion at all.
BY_EXIT_STATUS = ("unstable_output_on_original", TREE_DEPENDENT)
# The baseline's issues that say the same of the checks they name.
ORIGINAL_ISSUES = {"preexisting_failure": "failed_on_original", "flaky_baseline_check": "flaky_on_original",
                   "unstable_baseline_output": "unstable_output_on_original", TREE_DEPENDENT: TREE_DEPENDENT}


def not_criterion(comparison: dict) -> str | None:
    """Why a compared check (a report's ``checks`` item) is no criterion, by NOT_CRITERIA; None when it is one.

    A check with unstable output that failed, or lost a case the original passed, has regressed
    all the same: only a result the unstable output alone left unverified is set aside. The same
    holds of a check whose output differs with the tree (TREE_DEPENDENT), and a run of it that
    printed the original's output has passed: a criterion like any other."""
    if (comparison.get("baseline") or {}).get("reason") == EXCLUDED:
        return EXCLUDED
    if comparison.get("status") in {"preexisting_failure", "fixed_baseline_failure"} and observed_failure(
            comparison.get("baseline") or {}):
        return "failed_on_original"
    if comparison.get("status") == "unverified":
        return {"flaky_baseline_check": "flaky_on_original",
                "unstable_baseline_output": "unstable_output_on_original",
                "unstable_baseline_cases": UNSTABLE_CASES,
                SCOPE_FAILURE: SCOPE_FAILURE, TREE_DEPENDENT: TREE_DEPENDENT}.get(comparison.get("reason"))
    return None


def criteria(plan: dict, report: dict, classified: dict | None = None) -> list[tuple[dict, bool]]:
    """The retained checks of ``report`` its candidate is judged by, each with whether it passed.

    A check the original failed or ran flakily is none (the classification's ``not_criteria``),
    nor one the comparison found failing only as the scope baseline fails it (SCOPE_FAILURE),
    and neither is a scenario none of whose cases the original showed the same way twice: its
    passing exit status says nothing of its calls. One whose original output was unstable is
    judged by its exit status and reported cases alone: it counts as passed when the
    classification found nothing else against it, and so does one whose original output differs
    with the tree it runs in (BY_EXIT_STATUS). A scenario whose stable cases are known is
    judged by those, as its comparison was (verification.compare_result), and counts by its
    status: its other cases are unverified, never passed. Read from the classification, so a
    report saved before checks were marked is judged the same way."""
    classified = classified or classify_verification_failures(plan, report)
    declarations = plan.get("manifest", {}).get("checks", [])
    aside = {declarations[int(item["id"].rsplit("-", 1)[1]) - 1].get("name"): item["reason"]
             for item in classified.get("not_criteria", [])}
    return [(check, check.get("status") == "passed" or aside.get(check.get("name")) in BY_EXIT_STATUS)
            for check in report.get("checks", [])
            if check.get("scope") == "retained"
            and aside.get(check.get("name")) not in {"failed_on_original", "flaky_on_original", UNSTABLE_CASES,
                                                     EXCLUDED, SCOPE_FAILURE}]


def observed_failure(result: dict) -> bool:
    """Whether a check's run on the original ended with a verdict that it does not pass: it ran to
    its end and failed. A check that could not be launched, ran out of time or output, or broke
    a runtime rule gave no verdict: that is missing evidence (a gap), never a reason to set it aside."""
    code = result.get("exit_code")
    return result.get("status") == "failed" or (result.get("status") == "passed" and type(code) is int and code != 0)


def unstable_checks(results: list, issues: list) -> tuple[set, set]:
    """Checks whose repeated baseline runs differed: (output unstable, exit flaky).

    Both verifiers and the repair policy use this one rule. Per-result
    ``stability`` records and the baseline's issues both count, so records that
    dropped the stability field (portable bundles) keep their instability.
    """
    unstable, flaky = set(), set()
    for result in results:
        stability = result.get("stability") if isinstance(result, dict) else None
        if isinstance(stability, dict):
            if stability.get("exit_stable") is False:
                flaky.add(result.get("name"))
            elif stability.get("output_stable") is False:
                unstable.add(result.get("name"))
    for issue in issues:
        names = issue.get("checks") if isinstance(issue.get("checks"), list) else []
        if issue.get("code") == "flaky_baseline_check":
            flaky.update(names)
        elif issue.get("code") == "unstable_baseline_output":
            unstable.update(names)
    return unstable - flaky, flaky


def tree_dependent_streams(results: list, issues: list) -> dict:
    """Output checks whose output on the original differs with the tree they run in (TREE_DEPENDENT),
    each with the streams that differ ("stdout", "stderr"): {name: streams}. The names a baseline
    marked on their results (``tree_dependent``, which names the streams) and those its issue
    names, with the streams the issue names for each (``streams``), so that a record which
    dropped the mark (a portable bundle keeps a result's digests and the issues) keeps the fact
    and the streams, as unstable_checks keeps an instability. Where a record names no stream
    for a check they are not known (an empty set: either may differ). A baseline made before
    the mark existed names none, and its checks compare as they did."""
    found = {}
    for issue in issues:
        if isinstance(issue, dict) and issue.get("code") == TREE_DEPENDENT and isinstance(issue.get("checks"), list):
            named = issue.get("streams") if isinstance(issue.get("streams"), dict) else {}
            for name in issue["checks"]:
                streams = named.get(name) if isinstance(named.get(name), list) else []
                found[name] = frozenset(stream for stream in streams if stream in ("stdout", "stderr"))
    for result in results:
        mark = result.get("tree_dependent") if isinstance(result, dict) else None
        if isinstance(mark, dict):
            streams = mark.get("streams") if isinstance(mark.get("streams"), list) else []
            found[result.get("name")] = frozenset(stream for stream in streams if stream in ("stdout", "stderr"))
    return found


def tree_dependent_checks(results: list, issues: list) -> set:
    """The names of tree_dependent_streams: the output checks whose output differs with the tree."""
    return set(tree_dependent_streams(results, issues))


def differs_with_tree_alone(streams, previous: dict, current: dict, trees=None) -> bool:
    """Whether what a run of an output check printed (``current``) differs from the original's
    (``previous``) only where the baseline found the original's own output to differ with the
    tree: in ``streams`` (tree_dependent_streams; empty: the record does not say which, so in
    either). A stream that printed the same in a copy of the original's tree is still an oracle:
    a candidate whose standard output changed is not excused by a warning on standard error that
    names the tree. False when nothing differs.

    Within such a stream, what can be held against the candidate depends on what the original
    itself showed (the baseline's mark on ``previous``, ``tree_dependent``):

    - ``paths_alone``: the original's own output in a copy of its tree read as its output in the
      tree once the tree's path stood where the copy's had (assertion_feedback.rerooted: the
      path as given and as resolved, and addresses). Then a candidate's output is read the same
      way, with the two trees ``trees`` (the tree the original ran in, the tree this run was
      made in): the original's tree is put where the candidate printed its own, and the
      original's output is left as it was printed. A difference that remains is the
      candidate's (a value on the line beside the path, a line more or less, another file's
      name, a made-up word where the path belongs) and this is False; one that does not remain
      is the tree's. Whoever calls gives ``trees`` only for a tree the mark was decided for
      (verification.trees_for: the copy's path was as long as this tree's).
    - not so (the tree's base name, the length of its path, a line wrapped at another place, an
      output in directory order): the original itself does not print in a second tree what it
      prints in the first, whatever is taken out, so nothing a candidate prints in that stream
      can be held against it. The stream decides: this is True, the check is judged by its exit
      status and its cases, and no author is asked to repair what none could.

    The stream decides as well where the two texts cannot be read so: one was not kept (a
    portable bundle keeps digests alone) or was cut, the record has no mark (the baseline's
    issue alone), or the trees are not known."""
    differing = {stream for stream in ("stdout", "stderr")
                 if current.get(stream + "_sha256") != previous.get(stream + "_sha256")}
    if not differing or (streams and not differing <= set(streams)):
        return False
    mark = previous.get("tree_dependent")
    if (not isinstance(mark, dict) or mark.get("paths_alone") is not True or trees is None
            or previous.get("output_truncated") or current.get("output_truncated")):
        return True
    from .assertion_feedback import rerooted, unaddressed
    return all(unaddressed(previous[stream]) == rerooted(current[stream], trees[1], trees[0]) for stream in differing
               if isinstance(previous.get(stream), str) and isinstance(current.get(stream), str))


def _successful(result: dict) -> bool:
    return (result.get("status") == "passed"
            and type(result.get("exit_code")) is int and result["exit_code"] == 0)


def _reach_kinds(issue) -> dict:
    """{path: kinds} of an issue that names, per file, the kinds of reach for the test machinery that
    are new in it (verification.machinery_issue); {} for any other issue. Only kinds that
    test_machinery knows, of paths the issue names: what a saved report holds is not trusted further."""
    from .test_machinery import KINDS
    kinds, paths = issue.get("kinds"), issue.get("paths") or []
    if not isinstance(kinds, dict):
        return {}
    return {path: [kind for kind in KINDS if kind in found]
            for path, found in sorted(kinds.items())
            if isinstance(path, str) and path in paths and isinstance(found, list)
            and any(kind in found for kind in KINDS)}


MAX_DEFECT_DETAIL = 6000    # characters of a defect's own sentence that its author is told
MAX_DEFECT_FILES = 50       # files of a defect whose findings are told one by one
MAX_DEFECT_FOUND = 8        # findings of one file
MAX_DEFECT_FINDING = 600    # characters of one finding, and of any one text that a run recorded
MAX_DEFECT_REACHES = 20000  # characters of all the findings of one defect, with the names of their files
MAX_DEFECT_PATHS = 200      # paths of one defect
MAX_DEFECTS_TOLD = 40000    # characters of what all the defects of one comparison say beside their codes
TEST_FILE = "a test file"   # stands where a run's record names a test of the original as the file that read
_MORE = re.compile(r"and (\d{1,9}) more")  # how own_releases.reach ends the findings of a file that has more of them


def _printable(text):
    """``text`` with every character that is not printable written as its escape (assertion_feedback.printable):
    what a candidate wrote into a file's name, a specifier or a program's name is shown as what it
    is, and cannot break a line, move the cursor or turn the text around where its next author
    reads it."""
    from .assertion_feedback import printable
    return printable(text)


OTHER_FILE = "a file that is not the candidate's"  # stands for a file the job does not know as the candidate's


def _written(report):
    """The files the candidate's authors wrote, as the comparison knows them: the files of the
    candidate that differ from the original's or that the original does not hold (the report's
    ``changes``: its ``held``; in a report that has no such list, its ``files`` without the data
    files the candidate lacks, ``absent``, which still counts the original's other files that
    the candidate left out). An integration puts
    the verifier's files and the carried ones into a candidate as the original has them and
    everything else from what the authors wrote, so a file that differs is an author's; one the
    author wrote exactly as the original has it is known by the plan or not at all. Never a file
    that is a test by the rules that refuse one in a candidate: a test by its name or place, a
    test runner's configuration (an integration leaves such a file out of what authors wrote, so
    one that differs was changed by something else)."""
    from . import ecosystems
    from .repository import classify
    changes = report.get("changes") if isinstance(report.get("changes"), dict) else {}
    absent = {name for name in changes.get("absent") or [] if isinstance(name, str)}
    held = changes.get("held") if isinstance(changes.get("held"), list) else changes.get("files") or []
    return {name for name in held if isinstance(name, str) and name not in absent
            and classify(name) != "test" and not ecosystems.is_test_name(name) and ecosystems.verifier_owner(name) is None}


def _known(plan, report=None):
    """The files the job knows as the candidate's: the ones its authors write (the source files of
    the selected capabilities, as the plan names them: source_reference.kept_files; and the files
    the comparison shows they wrote, whether the plan lists them or not: _written), and the ones
    the plan carries (capabilities.carried_paths), without every file a check names as its input
    or as the file of one of its tests. Nothing is known by what a file is called: a test that
    Jest takes by the name ``test.js``, a file under ``__mocks__`` and a set-up file that the
    plan does not carry are under no capability and are in the candidate as the original has
    them, and a path that looks like source says nothing of who wrote it. (A set-up file the
    plan carries is a carried file, and known.) The message of an error is told
    only where a file of these raised it (_assertions), and only such a file is named as the one
    that read a release (_watched)."""
    from .capabilities import carried_paths
    from .source_reference import kept_files
    named = set()
    for check in plan.get("manifest", {}).get("checks", []):
        named.update(name for name in check.get("inputs") or [] if isinstance(name, str))
        named.update(node.split("::", 1)[0] for node in check.get("test_nodes") or [] if isinstance(node, str))
    return frozenset((set(kept_files(plan)) | set(carried_paths(plan)) | _written(report or {})) - named)


def _cut(text, limit):
    """``text`` within ``limit`` characters; one that is cut says by how many."""
    return text if len(text) <= limit else text[:limit] + " [%d more characters]" % (len(text) - limit)


def _within(text, limit, left):
    """``text`` as a defect tells it: printable, within ``limit`` characters and within what is left
    of the whole (``left``: one number in a list, from which what is told is taken). None where
    nothing is left."""
    room = min(limit, left[0])
    if room <= 0:
        return None
    text = _printable(text)
    left[0] -= min(len(text), room)
    return _cut(text, room)


def _reaches(issue, left):
    """What was found in each file of an issue of own_releases, for the files it names: (findings by
    file, files left out). At most MAX_DEFECT_FILES files and MAX_DEFECT_REACHES characters in all;
    of one file at most MAX_DEFECT_FOUND findings of MAX_DEFECT_FINDING characters, and a last
    entry that counts the findings beyond those: the ones the reading itself left out (its own
    last entry, _MORE) and the ones left out here."""
    reaches = issue.get("reaches") if isinstance(issue.get("reaches"), dict) else {}
    named = {path for path in issue.get("paths") or [] if isinstance(path, str)}
    found, room, omitted = {}, [min(MAX_DEFECT_REACHES, left[0])], 0
    for path, said in sorted(reaches.items()):
        if path not in named or not isinstance(said, list):
            continue
        findings = [finding for finding in said if isinstance(finding, str)]
        more = _MORE.fullmatch(findings[-1]) if findings else None
        beyond = int(more.group(1)) if more else 0
        findings = findings[:-1] if more else findings
        if not findings:
            continue
        beyond += max(0, len(findings) - MAX_DEFECT_FOUND)
        name = _within(path, MAX_DEFECT_FINDING, room) if len(found) < MAX_DEFECT_FILES else None
        told = [text for text in (_within(finding, MAX_DEFECT_FINDING, room) for finding in findings[:MAX_DEFECT_FOUND])
                if text is not None] if name is not None else []
        if not told:
            omitted += 1
            continue
        beyond += min(len(findings), MAX_DEFECT_FOUND) - len(told)
        found[name] = told + (["and %d more" % beyond] if beyond else [])
    left[0] -= min(MAX_DEFECT_REACHES, left[0]) - room[0]
    return found, omitted


def _watched(issue, aliases, tests, known):
    """An issue of own_release_watch as an author is told it: the same issue, built again by its own
    builder from what it holds, with every check under the name an author knows it by (check-N:
    its real name is the verifier's) and with a file named only where the job knows it as the
    candidate's (``known``, _known). Any other file stands as what it is: TEST_FILE for a test
    by its name (``tests``), OTHER_FILE for the rest: a test of the original may be the nearest
    file of the tree on a stack, under whatever name, and its path is no author's to see. A check
    the manifest does not hold is left out. None where the issue holds nothing of that.

    No check of a report that a comparison of this plan made is left out so: a comparison runs the
    manifest's checks and no other (capability_verification._all_checks) and says something only of
    a check the baseline has a result of (own_release_watch.compared). One that is left out is of a
    report made over another plan, or changed where it is kept. A host loses nothing by it: the
    report's own issue is not touched here and keeps every check under its name."""
    from . import own_release_watch

    def file(name):
        if not isinstance(name, str) or not name or name in known:
            return name
        return TEST_FILE if tests(name) else OTHER_FILE

    def of(field, name):
        value = issue.get(field)
        return value.get(name) if isinstance(value, dict) else None
    found = {}
    names = {name for field in ("reads", "readers", "through", "hidden", "started", "unknown")
             if isinstance(issue.get(field), dict) for name in issue[field]}
    for name in sorted(name for name in names if name in aliases):
        said = {}
        if isinstance(of("reads", name), dict):
            said["reads"] = dict(of("reads", name))
        if isinstance(of("readers", name), dict):
            said["readers"] = {release: list(dict.fromkeys(file(item) for item in files))
                               for release, files in of("readers", name).items() if isinstance(files, list)}
        if isinstance(of("through", name), dict):
            said["through"] = {release: [[item[0], file(item[1])] for item in helped if isinstance(item, list) and len(item) == 2]
                               for release, helped in of("through", name).items() if isinstance(helped, list)}
        if isinstance(of("hidden", name), list):
            said["hidden"] = list(of("hidden", name))
        if isinstance(of("started", name), list):
            said["started"] = [[item[0], file(item[1]), *item[2:]] for item in of("started", name)
                               if isinstance(item, list) and len(item) == 4]
        if isinstance(of("unknown", name), str):
            said["unknown"] = of("unknown", name)
        if said:
            found[aliases[name]] = said
    if not found:
        return None
    try:
        told = own_release_watch.issue(found)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return None  # a record that is not in the form the builder writes: nothing of it is told
    return {**told, "paths": [name for name in told.get("paths") or [] if name not in (TEST_FILE, OTHER_FILE)]}


def _bounded(value, left):
    """``value`` (what a run recorded: texts in lists and tables) as a defect tells it: every text
    printable and within MAX_DEFECT_FINDING characters, and the whole within what is left
    (``left``). What no room is left for is left out; a table or a list that lost something this
    way says so in a last entry (``[N more]``)."""
    if isinstance(value, str):
        return _within(value, MAX_DEFECT_FINDING, left)
    if isinstance(value, dict):
        told, lost = {}, 0
        for key, item in value.items():
            name = _within(key, MAX_DEFECT_FINDING, left) if isinstance(key, str) else None
            kept = _bounded(item, left) if name is not None else None
            if kept is None:
                lost += 1
            else:
                told[name] = kept
        if lost:
            told["[%d more]" % lost] = []
        return told if told else None
    if isinstance(value, list):
        told = [kept for kept in (_bounded(item, left) for item in value) if kept is not None]
        if len(told) < len(value):
            told.append("[%d more]" % (len(value) - len(told)))
        return told if value else []
    return value if isinstance(value, (int, float, bool)) or value is None else None


def _defect(issue, aliases, left, tests, known=frozenset()):
    """One defect of the candidate as its author is told it, from the comparison's ``issue``.

    A code and a path are no instruction. An author that was told ``authored_file_names_own_release``
    for one file looked through it for the name of a release, found none, and left what the reading
    had counted (a ``require`` written where it is not called, with its line) in the file through two
    candidates: the sentence that said so stayed in the verifier's report. So a defect carries:

    - ``code`` and ``paths``, as always; at most MAX_DEFECT_PATHS paths, and ``omitted_paths``
      counts the rest.
    - ``detail``, the issue's own text, at most MAX_DEFECT_DETAIL characters: what the defect is and
      what is to be done.
    - ``reaches``, for a file that reaches a release (own_releases.issue): what was found in each
      file (_reaches); ``omitted_reaches`` counts the files left out. Its ``detail`` is then the
      issue's text for no file (the sentences that hold for every such finding) and how many files
      there are: what was found is said once.
    - ``kinds``, for production code that reaches for the test machinery (_reach_kinds): of the
      paths that are told, under the same names.
    - for a run that read a release (own_release_watch): which check's run read which release
      through which file, and which program it started, with every check under the name an author
      knows and a file named only where the job knows it as the candidate's (_watched, ``known``);
      its ``detail`` is built from the same.
    - ``checks``, for a report that is not trusted (verification.UNVERIFIED_REASONS): the checks it
      is about, as check-N; a check the manifest does not hold is left out. This defect has no
      ``detail``: the issue's text names the measure by which a run that rewrites its own results is
      found, and saying it to the one whose code did so would say how to pass it. Which checks
      are not trusted says nothing of how that is seen. The verifier's report keeps the text.

    **What reaches an author here.** Only the issues of CANDIDATE_DEFECT_ISSUES are read. Three of
    them are fixed sentences with the names of the candidate's own files and kinds of a closed
    list, and of one (a report that is not trusted) no sentence is told. The two of the project's own releases also quote what the candidate wrote (a specifier, a
    string, the name of a program it started) and what the install holds (a release's name and
    place): none reads a test, an expected value or the original's output, but the candidate's
    words come back to its next author beside the verifier's. So every text is made printable
    (_printable), every cut says that it is one, and what all the defects of one comparison say
    is bounded as a whole (``left``: MAX_DEFECTS_TOLD characters, from which each text is taken;
    a defect for which nothing is left keeps its code and its paths). The text of any other issue
    stays with the verifier (a frozen input that changed, an environment that differs)."""
    code = issue["code"]
    run = code == "candidate_run_reads_own_release"
    watched = _watched(issue, aliases, tests, known) if run else None
    # Of a run's record that is not in its builder's form, only the paths the job knows as the candidate's are told.
    paths = sorted({path for path in (watched if watched is not None else issue).get("paths") or []
                    if isinstance(path, str) and not (run and watched is None and path not in known)})
    told = {"code": code, "paths": [_printable(path) for path in paths[:MAX_DEFECT_PATHS]]}
    if len(paths) > MAX_DEFECT_PATHS:
        told["omitted_paths"] = len(paths) - MAX_DEFECT_PATHS
    # Which kinds of reach for the test machinery are new in each file (verification.machinery_issue): of the
    # paths that are told, under the names they are told by.
    kinds = _reach_kinds(issue)
    kinds = {_printable(path): kinds[path] for path in paths[:MAX_DEFECT_PATHS] if path in kinds}
    if kinds:
        told["kinds"] = kinds
    detail = (watched or {}).get("detail") if run else issue.get("detail")  # a run's: only as it was built again
    if code == "check_report_not_trusted":
        detail = None  # it says how such a report is found: kept from an author (the docstring says why)
    if code == "authored_file_names_own_release":
        from . import own_releases, prompts
        files = [path for path, said in (issue.get("reaches") or {}).items()
                 if path in paths and isinstance(said, list) and any(isinstance(finding, str) for finding in said)] \
            if isinstance(issue.get("reaches"), dict) else []
        if files:
            # The sentences that hold for every finding: the issue's text for no file, without the
            # stop that would end its list of files.
            detail = (re.sub(r"[\s.;]+\Z", "", own_releases.issue({})["detail"]) + ". " + prompts.render(
                "author.feedback.candidate_defects.authored_file_names_own_release.detail",
                files="%d file%s" % (len(files), "" if len(files) == 1 else "s")))
    if isinstance(detail, str) and detail.strip():
        said = _within(detail, MAX_DEFECT_DETAIL, left)
        if said is not None:
            told["detail"] = said
    if code == "authored_file_names_own_release":
        found, omitted = _reaches(issue, left)
        if found:
            told["reaches"] = found
        if omitted:
            told["omitted_reaches"] = omitted
    if watched is not None:
        # Which check's run read which release of the project's own packages, and of which run that is
        # not known (own_release_watch.issue): the author is told the check, not only the path read.
        for key in ("reads", "readers", "through", "hidden", "started", "unknown"):
            if isinstance(watched.get(key), dict) and watched[key]:
                kept = _bounded(watched[key], left)
                if kept:
                    told[key] = kept
    if code == "check_report_not_trusted" and isinstance(issue.get("checks"), list):
        checks = sorted({aliases[name] for name in issue["checks"] if isinstance(name, str) and name in aliases},
                        key=lambda alias: int(alias.rpartition("-")[2]))
        if checks:
            told["checks"] = checks
    return told


def _output_mismatch(before: dict, after: dict) -> bool | None:
    """None means the comparison cannot be reconstructed from complete hashes."""
    values = [record.get(stream + "_sha256")
              for record in (before, after) for stream in ("stdout", "stderr")]
    if not all(isinstance(value, str) and len(value) == 64
               and all(char in "0123456789abcdef" for char in value) for value in values):
        return None
    return any(before[stream + "_sha256"] != after[stream + "_sha256"]
               for stream in ("stdout", "stderr"))


def classify_verification_failures(plan: dict, report: dict, *, errors=False, assertions=False) -> dict:
    """Return source-free repair targets for retained, completed comparisons.

    Check aliases follow the manifest order used by the semantic rewrite
    contract. Only a successful original observation can establish a candidate
    regression. Running out the output limit the original stayed within, or a time
    limit the original met in under half of it, is one (for a compiled check whose build
    ran out of its time, the build's limit against what the original's build took), and so is
    a check of a job's candidate that was not built (CANDIDATE_NOT_BUILT: its preparation did
    not pass, or passed and left no program for the check to start; no program of it ran, and
    its ``failure_kind`` says so); other
    time/output limits, launch failures, missing checks and incomplete runtime audits remain unverified,
    even when a coarse comparison labels them regressed. Conversely an aggregate
    ``unverified`` report does not suppress a completed failed check. Explicit
    outcome fields, never logs or error text, decide which observations are
    actionable. A failed check of a compiled check whose program was not built says so
    (``build``: failed or timed_out, verification.build_outcome).
    ``candidate_defects`` lists issues the candidate introduced with
    their candidate paths and what each of them says (_defect); they are repairable but never make
    any check result evidence. With ``assertions`` (a repair's feedback in a job), a failed check also states what
    the failed assertions of its lost cases compared (_assertions) and, for a program whose output
    is compared, where that output first differs (_output_difference).

    A count check (capabilities.count_checks) is none of this: neither failed, unverified nor set
    aside, whatever it showed, and nothing of its cases is read here. Where the manifest has such
    checks they are listed apart (``count_checks``: each with its alias, its capabilities and
    ``status``: passed, failed, or not_established for a comparison that did not run it or left
    it undecided). What they say of the performance criteria is performance.counted's.
    """
    kept = set(plan.get("selection", {}).get("kept", []))
    blockers = {item.get("code") for item in report.get("issues", [])
                if item.get("code") in FROZEN_INPUT_ISSUES}
    aliases = {check.get("name"): "check-" + str(index + 1)
               for index, check in enumerate(plan.get("manifest", {}).get("checks", [])) if isinstance(check.get("name"), str)}
    from .repository import classify
    from .verification import build_outcome
    told = [MAX_DEFECTS_TOLD]  # what is left of what all the defects may say (_defect)
    known = _known(plan, report)
    # The original's source files of the selected capabilities, which the job's authors may read in the original:
    # a module that a test asked for is named by one of them, and by nothing else (_modules).
    from .source_reference import kept_files
    lent = frozenset(name for name in kept_files(plan) if name in known and classify(name) != "test") if assertions else frozenset()
    defects = [_defect(item, aliases, told, lambda name: classify(name) == "test", known)
               for item in report.get("issues", []) if item.get("code") in CANDIDATE_DEFECT_ISSUES]
    # Baselines whose repeated runs differed are not oracles for these checks.
    unstable, flaky = unstable_checks(
        [{**check["baseline"], "name": check.get("name")} for check in report.get("checks", [])
         if isinstance(check.get("baseline"), dict)],
        report.get("issues", []))
    # A report lists them apart (not_criteria); records that dropped the stability field keep it there.
    for item in report.get("not_criteria") or []:
        if isinstance(item, dict) and item.get("reason") == "flaky_on_original":
            flaky.add(item.get("name"))
        elif isinstance(item, dict) and item.get("reason") in {"unstable_output_on_original", UNSTABLE_CASES}:
            unstable.add(item.get("name"))
    unstable -= flaky
    # So for the baselines whose output differs with the tree they ran in (tree_dependent_checks).
    placed = tree_dependent_streams(
        [{**check["baseline"], "name": check.get("name")} for check in report.get("checks", [])
         if isinstance(check.get("baseline"), dict)],
        report.get("issues", []))
    for item in report.get("not_criteria") or []:
        if isinstance(item, dict) and item.get("reason") == TREE_DEPENDENT:
            placed.setdefault(item.get("name"), frozenset())
    observed = {}
    for check in report.get("checks", []):
        observed.setdefault(check.get("name"), []).append(check)
        # Some unavailable checks carry the input-integrity violation directly.
        reason = check.get("current", {}).get("reason")
        if reason in FROZEN_INPUT_ISSUES:
            blockers.add(reason)

    declarations = plan.get("manifest", {}).get("checks", [])
    # What each check statically imports (the frozen scope evidence): the only names an import error may name.
    imported = {item.get("name"): {entry.get("module") for entry in item.get("imports", []) if isinstance(entry.get("module"), str)}
                for item in (report.get("scope_evidence") or {}).get("checks", []) if isinstance(item, dict)} if errors else {}
    # What the classes among those names bind in the original: the only members an error may name as missing.
    members = (report.get("scope_evidence") or {}).get("class_members") if errors else None
    # What the original declares to require: by it an unresolved requirement says whose it is.
    requirements = (report.get("scope_evidence") or {}).get("declared_requirements") if errors else None
    # Where the candidate's files differ from the original's: the only paths an error may name as a missing file.
    changes = report.get("changes") if isinstance(report.get("changes"), dict) else {}
    differing = {name for name in changes.get("files") or [] if isinstance(name, str)} if errors else set()
    # The files the plan carries into every candidate: a frame there is no code of the author's (_whose_file).
    from .capabilities import carried_paths
    carried = frozenset(carried_paths(plan)) if errors else frozenset()
    # And those of them that the original holds and the candidate does not: the only hidden paths it may name.
    listed = changes.get("absent") if isinstance(changes.get("absent"), list) else []
    absent = {name for name in listed if isinstance(name, str)} if errors else set()
    # What the external contract states, where the manifest declares one: a missing name that it covers is no
    # private structure, by the judge of the conversion and of the freeze audit (_private).
    contract = _contract(plan) if errors else None
    failed, unverified, slow, aside, counted = [], [], [], [], []
    # What the longest build of the original's compiled checks took: the compiled checks of a tree share one build,
    # so the first of them paid for the project and each other for the little that is its own (verification._beside).
    builds = [row["baseline"]["build"].get("seconds") for row in report.get("checks", [])
              if isinstance(row, dict) and isinstance(row.get("baseline"), dict) and isinstance(row["baseline"].get("build"), dict)]
    longest = max((seconds for seconds in builds if type(seconds) in (int, float)), default=0.0)
    compared = {check.get("name"): check for check in report.get("count_checks") or [] if isinstance(check, dict)}
    for index, declaration in enumerate(declarations):
        declared = set(declaration.get("capabilities", []))
        if declared and not declared & kept:
            continue  # Retired functionality is outside the requested contract.
        if declaration.get("count") is True:
            # No behavior check: its alias keeps its place in the manifest's order, and it is listed apart.
            row = compared.get(declaration.get("name")) or {}
            counted.append({"id": "check-" + str(index + 1), "capabilities": sorted(declared & kept),
                            "status": {"passed": "passed", "regressed": "failed"}.get(row.get("status"), "not_established")})
            if ((row.get("baseline") or {}).get("duration_seconds") or 0) > SLOW_CHECK_SECONDS:
                slow.append("check-" + str(index + 1))  # kept out of a repair's screen like any slow check
            continue
        global_obligation = not declared
        capabilities = sorted(declared & kept if declared else kept)
        identity = {"id": "check-" + str(index + 1), "capabilities": capabilities,
                    "global_obligation": global_obligation}

        def gap(reason):
            unverified.append({**identity, "reason": reason})

        def set_aside(reason):  # no criterion (NOT_CRITERIA): nothing to repair, and no gap
            aside.append({**identity, "reason": reason})

        if declared - kept:
            # Retained, separately frozen adaptations carry this obligation when
            # together they cover its kept capabilities, as readiness requires;
            # their own results are classified as ordinary retained checks.
            covered = set().union(*(
                set(other.get("capabilities", [])) for other in declarations
                if other.get("adapts") == declaration.get("name")
                and set(other.get("capabilities", [])) <= kept))
            if declared & kept - covered:
                gap("mixed_scope_needs_adaptation")
            continue
        records = observed.get(declaration.get("name"), [])
        if len(records) != 1:
            gap("missing_result" if not records else "ambiguous_result")
            continue
        check = records[0]
        if check.get("scope", "retained") != "retained" or check.get("status") == "out_of_scope":
            gap("scope_not_retained")
            continue
        previous, current = check.get("baseline", {}), check.get("current", {})
        if previous.get("duration_seconds", 0) > SLOW_CHECK_SECONDS:
            slow.append(identity["id"])
        if previous.get("status") == "not_run":
            if previous.get("reason") == EXCLUDED:
                set_aside(EXCLUDED)
            else:
                gap("original_baseline_not_passed")  # never observed on the original: missing evidence
            continue
        if not _successful(previous):
            if observed_failure(previous):
                set_aside("failed_on_original")
            else:
                gap("original_baseline_not_passed")  # no verdict on the original: missing evidence
            continue
        name = declaration.get("name")
        if name in flaky:  # whatever the candidate did, including a timeout
            set_aside("flaky_on_original")
            continue
        if check.get("status") == "unverified" and check.get("reason") == SCOPE_FAILURE:
            # What the candidate lost of this check, the original loses too once the removed capabilities
            # are taken out (the comparison's word, from the job's scope baseline): no author's to repair.
            set_aside(SCOPE_FAILURE)
            continue
        status, exit_code = current.get("status"), current.get("exit_code")
        # Running out a time limit the original met in under half of it, or the output limit the
        # original stayed within, is a regression to repair.
        # The limit this run had: the declared one, or the one it was given from the original's run time.
        limit = current.get("timeout_seconds")
        limit = limit if type(limit) in (int, float) else declaration.get("timeout", 30)
        took = previous.get("duration_seconds", float("inf"))
        outcome = build_outcome(current)  # of a compiled check whose build gave no program here: why
        if outcome == "timed_out":
            # A compiled check whose BUILD ran out of its time on the candidate, before any program ran: that
            # limit is the build's own, and it is held against what the original's build took, not against the
            # run of its program: the longest build of the original's compiled checks, since this check's own may
            # have been the little that was left to build (a result that does not say what its build took proves
            # nothing).
            took = previous["build"].get("seconds") if isinstance(previous.get("build"), dict) else None
            took = max(took, longest) if type(took) in (int, float) else float("inf")
        beyond = status == "timed_out" and took <= limit / 2
        exceeded = status == "output_limit_exceeded" and not previous.get("output_truncated")
        if status in _INCOMPLETE_RESULTS and not beyond and not exceeded:
            gap("deferred_repair_check" if current.get("reason") == "deferred_repair_check"
                else _INCOMPLETE_RESULTS[status])
            continue
        comparison = declaration.get("compare", "exit")
        if comparison not in {"exit", "output"}:
            gap("unsupported_comparison")
            continue
        kind = None
        cases = current.get("cases") or {}
        if check.get("reason") == CANDIDATE_NOT_BUILT and status == "failed":
            kind = CANDIDATE_NOT_BUILT  # the candidate's own build gave no program for it: a failure to repair
        elif beyond:
            kind = "timed_out_beyond_baseline"
        elif exceeded:
            kind = "output_limit_exceeded"
        elif status == "failed" and type(exit_code) is int and (
                exit_code != 0 or cases.get("failed") or cases.get("errors")):
            kind = "check_failed"
        elif status == "runtime_violation" and type(exit_code) is int:
            kind = "runtime_origin_failure"
        elif _successful(current):
            if check.get("reason") in {"baseline_cases_failed", "baseline_cases_not_executed"}:
                kind = check["reason"]  # JUnit cases that passed on the original no longer pass
            elif comparison == "output" and name in unstable and not declaration.get("scenario"):
                # Exit codes still compare; differing output is not a regression.
                set_aside("unstable_output_on_original")
                continue
            elif comparison == "output" and name in unstable:
                # A scenario's comparison judged the cases its original showed the same way twice
                # (verification.compare_result): it passed when they matched, and a result it left
                # unverified otherwise is a gap. One without such a case compared nothing (a comparison
                # made before scenarios were judged by their stable cases compared none either): its
                # passing exit status says nothing of its calls, so it is no criterion at all.
                from .scenarios import stable
                if stable(previous) is None or check.get("reason") == "unstable_baseline_output":
                    set_aside(UNSTABLE_CASES)
                    continue
            elif comparison == "output":
                mismatch = _output_mismatch(previous, current)
                if name in placed and not declaration.get("scenario") and check.get("status") != "regressed" and (
                        mismatch is None or mismatch and differs_with_tree_alone(placed[name], previous, current)):
                    # The original prints something else in a copy of its own tree, and the candidate
                    # runs in another one: an output that is not shown to be the original's is no
                    # regression and no gap (TREE_DEPENDENT; also where a digest is missing, since
                    # that output is no oracle whatever it is). One that is the original's byte
                    # for byte has passed, as any output check's. One that differs in a stream the
                    # original printed the same in both trees, or by more than its tree where the
                    # original's own outputs differ by no more, has regressed, as the comparison
                    # said (verification.compare_result): a comparison that read both outputs and
                    # held the difference against the candidate stands, also for a record that no
                    # longer holds what was printed.
                    set_aside(TREE_DEPENDENT)
                    continue
                if mismatch is None:
                    gap("comparison_evidence_incomplete")
                    continue
                if mismatch:
                    kind = "output_mismatch"
            if kind is None:
                if check.get("status") != "passed":
                    gap("comparison_not_established")
                continue
        else:
            gap("execution_evidence_incomplete")
            continue
        failed.append({**identity, "comparison": comparison, "status": "regressed",
                       "current_status": status, "failure_kind": kind, "exit_code": exit_code,
                       # A compiled check whose program was not built: no case of it ran (failed, timed_out).
                       **({"build": outcome} if outcome is not None else {}),
                       **({"original_seconds": took, "timeout_seconds": limit} if beyond else {}),
                       **(_errors(previous, current, imported.get(declaration.get("name"), ()), differing, members,
                                  requirements, absent, carried=carried, contract=contract) if errors else {}),
                       **_discovered(plan, previous, current),
                       **(_assertions(declaration, previous, current, known, lent) if assertions else {}),
                       **(_output_difference(declaration, previous, current, check.get("trees"))
                          if assertions and kind == "output_mismatch" else {})})

    return {
        "schema_version": 1,
        "repairable": bool(failed or defects) and not blockers,
        "unsafe": bool(blockers),
        "failed_checks": failed,
        "failed_capabilities": sorted({capability for check in failed for capability in check["capabilities"]}),
        "unverified_checks": unverified,
        "not_criteria": aside,
        "blocking_issues": sorted(blockers),
        "candidate_defects": defects,
        "slow_checks": slow,
        **({"count_checks": counted} if counted else {}),
    }


def repair_check_names(plan: dict, decision: dict) -> list[str] | None:
    """Screen failures, their dependency neighbourhood and always-on checks.

    Checks whose original took over SLOW_CHECK_SECONDS stay out unless they failed;
    the full comparison after the screen still runs them. This is a scheduling hint, never permission to reuse a previous commit's
    passes. A successful screen must be followed by a fresh full comparison.
    """
    if not decision.get("repairable") or decision.get("unsafe") or not decision.get("failed_checks"):
        return None  # Candidate defects alone invalidate every result: verify fully.
    affected = set(decision["failed_capabilities"])
    kept = set(plan["selection"]["kept"])
    nodes = plan["manifest"].get("capabilities", [])
    while True:
        before = set(affected)
        for node in nodes:
            dependencies = set(node.get("depends_on", []))
            if node["id"] in affected or dependencies & affected:
                affected.update({node["id"]} | dependencies)
        affected &= kept
        if affected == before:
            break
    failed_ids = {item["id"] for item in decision["failed_checks"]}
    slow = set(decision.get("slow_checks", [])) - failed_ids  # the full verification still runs them
    return [check["name"] for index, check in enumerate(plan["manifest"]["checks"])
            if "check-" + str(index + 1) not in slow and set(check.get("capabilities", [])) <= kept and (
                "check-" + str(index + 1) in failed_ids or not check.get("capabilities")
                or set(check["capabilities"]) & affected)]
