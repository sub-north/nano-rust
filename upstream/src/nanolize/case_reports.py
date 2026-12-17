# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Case reports a test runner writes to its own output.

A check's cases are what it is judged by case for case: which tests ran, and how each ended. A
runner that writes a JUnit file is told where (the ``{junit_path}`` of a check's command:
leaf_test_validity.parse_junit). Go's own runner writes no such file: ``go test`` prints, and with
``-json`` it prints one event for every test as it starts and ends. A check that runs it so
(kind) has those events read as its case report (read), into the fields a JUnit report fills, so
that a Go project's check is more than one exit status for a group of tests, and counts as a
behavior contract the way a check with a case report does (execution_readiness).

Nothing is run there and no file is read: the events are in the output the check's run kept.

Jest writes no JUnit file without a package of its own either, but a report of its own it does:
``jest --json --outputFile={junit_path}``. That file is read here (read_file), by its content, in
the place of a JUnit file, so that a Jest check has cases without anything installed for it.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

GO = "go_test_json"  # ``go test ... -json``: the events of test2json on the command's output
_PROGRAM = re.compile(r"(?i)\.exe$")
_ENDS = {"pass": "passed", "fail": "failed", "skip": "skipped"}  # the action that ends a test, and what it says
_BENCHMARK = "Benchmark"  # how the name of a benchmark begins, and of nothing else that go test runs
_CUT = "output_cut_at_"  # how the reason begins of a report that was lost with the end of the run's output (cut)


def cut_reason():
    """Why a run has no case report when its output passed the bound a check's output is kept to:
    the reason names the bound (``output_cut_at_256_kib``)."""
    from .verification import MAX_OUTPUT_BYTES
    return _CUT + "%g_kib" % (MAX_OUTPUT_BYTES / 1024)


def cut(reason):
    """Whether ``reason`` (a result's ``case_evidence_reason``, or None) is that one (cut_reason)."""
    return isinstance(reason, str) and reason.startswith(_CUT)


def cut_said():
    """What is said of a check whose case report was lost so (cut_reason), for its owner: the bound,
    and what to do. A clause that follows the check's name."""
    from .verification import MAX_OUTPUT_BYTES
    return ("the report of its cases is its own output, and that was cut at %g KiB, the most that is kept of a "
            "check's output, so no case was read. Split it into checks that each run fewer tests (one for a package, "
            "or for a -run expression)" % (MAX_OUTPUT_BYTES / 1024))


def kind(argv):
    """Which runner's own case report the command ``argv`` prints, or None: GO for ``go test``
    with ``-json`` among its flags (before ``-args``, after which words are the test binary's
    own). The program is ``go`` by its name, wherever it lies; a directory to change to first
    (``go -C dir test``) is allowed."""
    words = [word for word in argv if isinstance(word, str)]
    if not words or _PROGRAM.sub("", Path(words[0]).name) != "go":
        return None
    rest = words[3:] if words[1:2] == ["-C"] else words[1:]
    if rest[:1] != ["test"]:
        return None
    flags = rest[1:rest.index("-args")] if "-args" in rest else rest[1:]
    return GO if any(word in ("-json", "--json", "-json=true", "--json=true") for word in flags) else None


def read(argv, result):
    """The case report in the output of a check's run (``result``: its ``stdout`` and whether it
    was cut), for a command whose runner prints one (kind): ``{"case_evidence": "available",
    "cases": {passed, failed, errors, skipped, executed}, "case_status": {case: status}}``, as a
    JUnit report gives them, or ``{"case_evidence": "unavailable", "case_evidence_reason": ...}``.
    {} for a command of no such runner.

    A case is ``<package>::<test>``, a subtest under its own name (``TestGroup/one``), with the
    status its last ending event gives: passed, failed or skipped. A test that started and never
    ended (the binary panicked, or ran out of time) is an error. A benchmark is no case
    (``go test -json -bench``): one that ran has an event for its start and none for its end,
    so it would be an error in a run that passed. Its events are passed over, one that failed
    included: how the run ended is the package's own event, which is the check's exit status.
    A package that did not build has no test at all: the report then holds no case, and the
    check's exit status says the rest.
    An output that was cut at its bound may lack events, so it is no report, and the reason names
    the bound (cut_reason: a JUnit file may be larger than a check's output, so this is not its
    REPORT_TOO_LARGE); one with no event of a test run in it is none either (INVALID_REPORT)."""
    if kind(argv) != GO:
        return {}
    from .leaf_test_validity import IDENTITIES_TOO_LARGE, INVALID_REPORT, MAX_CASE_BYTES, MAX_CASES, TOO_MANY_CASES
    if result.get("output_truncated"):
        return {"case_evidence": "unavailable", "case_evidence_reason": cut_reason()}
    statuses, seen, size = {}, False, 0
    for line in str(result.get("stdout") or "").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        action = event.get("Action") if isinstance(event, dict) else None
        if not isinstance(action, str) or not isinstance(event.get("Package"), str):
            continue
        seen = True  # an event of a test run: the output is the runner's report
        test = event.get("Test")
        if not isinstance(test, str) or not test or test.startswith(_BENCHMARK):
            continue
        identity = event["Package"] + "::" + test
        if identity not in statuses:
            size += len(identity.encode())
            if len(statuses) >= MAX_CASES:
                return {"case_evidence": "unavailable", "case_evidence_reason": TOO_MANY_CASES}
            if size > MAX_CASE_BYTES:
                return {"case_evidence": "unavailable", "case_evidence_reason": IDENTITIES_TOO_LARGE}
            statuses[identity] = "errors"  # until an event says how it ended
        if action in _ENDS:
            statuses[identity] = _ENDS[action]
    if not seen:
        return {"case_evidence": "unavailable", "case_evidence_reason": INVALID_REPORT}
    cases = {key: sum(value == key for value in statuses.values()) for key in ("passed", "failed", "errors", "skipped")}
    cases["executed"] = len(statuses) - cases["skipped"]
    return {"case_evidence": "available", "cases": cases, "case_status": statuses}


JEST_FILE = "test file"  # the case that stands for a test file that failed while no test of it did
# How Jest says a test ended, and what that is here. pending is a test the project skips (it.skip), todo one
# it left to do (it.todo): neither ran.
_JEST_ENDS = {"passed": "passed", "failed": "failed", "pending": "skipped", "skipped": "skipped", "todo": "skipped",
              "disabled": "skipped"}
_SNIFFED = 512  # bytes read of a report to tell a JSON document from a JUnit file
_JEST_ASSERTION = re.compile(r"(?:[A-Za-z]*Error: )?expect\(")  # how the message of a failed expect(...) begins


def _jest_file(name, root):
    """The test file a Jest report names (its whole path), as the path from the tree ``root`` the
    check ran in, so that a case is called the same on the original and on a candidate; a path
    that is written from the tree already as it is. A file outside the tree, or one of a report
    read without a tree, is called by its own name alone."""
    name = str(name)
    if not os.path.isabs(name):
        return Path(name).as_posix()
    if root is not None:
        try:
            return Path(os.path.realpath(name)).relative_to(os.path.realpath(root)).as_posix()
        except (ValueError, OSError):
            pass
    return Path(name).name


MAX_ASKING_BYTES = 2 * 1024 * 1024  # of a file that asked for a module, read to see that it writes what it asked for


def asked_module(text, root, started=None, tracked=None, output=False):
    """What a failure's ``text`` says of a module that could not be found, for a case's record
    (``case_modules``): {``module``: what was asked for, ``from``: the file that asked, as its path
    in the tree ``root``, ``written``: whether that file holds what was asked for as a text of
    its own, between quotes}. None where the text's message is no such sentence of a runner's
    (assertion_feedback.not_found), or the file that asked is no file of the tree that a frame
    could name (failure_digest.whose: a source file or a test of it). The record is the
    verifier's: what of it a repair is told is repair_policy._modules'. ``output``: the text is
    the plain output of a check that wrote no report, in which Node's own sentence is looked for
    (assertion_feedback.not_found_in_output)."""
    from . import assertion_feedback, failure_digest
    read = assertion_feedback.not_found_in_output if output else assertion_feedback.not_found
    found = read(text) if root is not None else None
    if not found:
        return None
    owner, relative = failure_digest.whose(found[1], root, started, tracked)
    if owner not in ("candidate", "verifier") or relative is None:
        return None
    written = False
    try:
        path = Path(root) / relative
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_ASKING_BYTES:
            source = path.read_text(encoding="utf-8", errors="replace")
            written = any(quote + found[0] + quote in source for quote in ("'", '"', "`"))
    except OSError:
        written = False
    return {"module": found[0], "from": relative, "written": written}


_SCRIPT_LINES = re.compile(r"\r\n|[\n\r\u2028\u2029]")  # where a line of a script ends, as its parsers count them
MAX_SOURCE_FILE = 4 * 1024 * 1024  # bytes of a file whose line at a place is read
MAX_SOURCE_KEPT = 2000             # characters of that line a record keeps


def _own_line(path, line):
    """Line ``line`` of the file at ``path`` as the file itself has it, without the spaces around
    it and cut at MAX_SOURCE_KEPT; None where the file has no such line, is larger than
    MAX_SOURCE_FILE or cannot be read."""
    try:
        if path.stat().st_size > MAX_SOURCE_FILE:
            return None
        lines = _SCRIPT_LINES.split(path.read_bytes().decode("utf-8", errors="replace"))
    except OSError:
        return None
    return lines[line - 1] if 0 < line <= len(lines) else None


def asked_transform(text, root, started=None, tracked=None, output=False):
    """What a failure's ``text`` says of a file that a transform refused, for a case's record
    (``case_transforms``) or a run's (``output_transform``, with ``output``): {``file``: the file,
    as its path in the tree ``root``, ``message``: the first line of what the transform says, and,
    where the sentence names a place the file has, ``line``, ``column`` and ``source``: the
    file's own line there}. None where the text holds no such sentence
    (assertion_feedback.transform_refused) or the file is no source file of the tree
    (failure_digest.whose: there before the check started, tracked, no test by its name).

    The line is read from the file in the tree, never from the text: what stands below the
    sentence is the failure's, a test's to write and a runner's to fill with another file's
    frame. A line the file does not have is no place: ``line`` and ``column`` are left out and
    the sentence stays; a column beyond the line is left out alone. ``source`` is there where
    the line holds something. The record is the verifier's: what of it a repair is told is
    repair_policy._transforms'."""
    from . import assertion_feedback, failure_digest
    found = assertion_feedback.transform_refused(text, output=output) if root is not None else None
    if not found:
        return None
    owner, relative = failure_digest.whose(found["path"], root, started, tracked)
    if owner != "candidate" or relative is None:
        return None
    told = {"file": relative, **{key: value for key, value in found.items() if key != "path"}}
    if "line" in told:
        own = _own_line(Path(root) / relative, told["line"])
        if own is None:
            del told["line"]
            told.pop("column", None)
        else:
            if not 0 <= told.get("column", 0) <= len(own) + 1:
                del told["column"]
            if own.strip():
                told["source"] = own.strip()[:MAX_SOURCE_KEPT]
    return told


def _jest_raised(messages, details, test_file, root, started, tracked):
    """The message of the error a failed Jest test ended with and the file of the frame that raised
    it, {``lines``, ``from``}, where that frame is a source file of the tree that is not the test
    file of the case (``test_file``: Jest's report names it); None otherwise.

    Where the report gives the two apart (an entry of the test's ``failureDetails`` that holds the
    error's ``message`` and its ``stack`` as texts), the frame is the first of the stack after the
    message's end (assertion_feedback.raising_frame). Jest 30 writes an error into its report as
    an empty object: there the one text it keeps (``failureMessages``) is read, the message is
    what stands before its first line that is written as a frame, and the frame is that line
    (assertion_feedback states what this costs). Never for a text that begins with a matcher's
    line (``expect(...)``, of Jest's own or of the project's, with the colours Jest writes where
    a command forces them or without): that is a failed assertion, and what stands below the
    line is the matcher's, the pattern or the words a test expected among it. This guard reads
    Jest's own text: a matcher of the project's whose message does not begin so, and in vitest a
    matcher that a carried helper calls, are told as an error that file raised, with the words
    the test handed it (the stated cost of what a test hands a helper)."""
    from . import assertion_feedback, failure_digest
    if root is None:
        return None
    apart = next((detail for detail in details if isinstance(detail, dict) and isinstance(detail.get("message"), str)
                  and isinstance(detail.get("stack"), str)), None) if isinstance(details, list) else None
    # A failed matcher is no error that some file raised, whatever stack its text holds: Jest writes the
    # stack of the error a failed toThrow received into the matcher's message, below the pattern or the
    # words the test expected, and the first frame of that stack is the candidate's. Of a matcher's text
    # only what assertion_feedback.of_jest reads is told.
    if _JEST_ASSERTION.match(assertion_feedback.uncoloured(apart["stack"] if apart is not None else _jest_text(messages)).lstrip()):
        return None
    if apart is not None:
        found = assertion_feedback.apart(apart["message"], apart["stack"])
        if found is None:
            return None
        stack, lines = found[1], assertion_feedback.raised(found[0].splitlines())
    else:
        stack = _jest_text(messages)
        lines = assertion_feedback.raised(assertion_feedback._message(stack))
    raiser = failure_digest.raising_file(stack, root, started, tracked)
    return {"lines": lines, "from": raiser} if raiser and raiser != test_file and lines else None


def _jest_text(messages):
    """The text Jest kept of a failed test's error: the first of its messages that holds anything
    (a test file that failed as a whole has one text and no list)."""
    return next((item for item in messages if isinstance(item, str) and item.strip()), "") if isinstance(messages, list) \
        else messages if isinstance(messages, str) else ""


def _jest_error(messages, root, started, tracked):
    """What failure_digest lets an author see of a failed Jest test, from the messages Jest kept
    for it (the first one: its line and the stack below it). A failed ``expect(...)`` is an
    assertion, whatever class Jest raised it with."""
    from .failure_digest import describe
    text = _jest_text(messages)
    head, _, below = text.strip().partition("\n")
    from .assertion_feedback import uncoloured
    declared = "AssertionError" if _JEST_ASSERTION.match(uncoloured(head).lstrip()) else None  # with Jest's colours or without
    return describe(head, below, root, declared, started=started, tracked=tracked)


# What the fast-check plug-ins of vitest and of Jest write behind the label of a property test: the seed its run
# drew, another number in every run.
_SEED = re.compile(r" \(with seed=-?[0-9]+\)\Z")


def unseeded(identities, may=None):
    """{a case's name in a report: the name without its seed}, for the cases whose name ends with the seed
    of a property test's run (``label (with seed=<number>)``) and that stay the only case of that name in
    the report once the seed is left out. The test is its label: under another seed it is the same case,
    and with the seed in its name the original itself lost and gained a case in every run. Two cases that
    would fall on one name keep theirs (two property tests of one label, a test of the label's own name
    beside it): they are two cases, and one must not hide the other. ``may``: which names are asked at all
    (None: every one); ``identities``: the names of the report's cases."""
    short = {}
    for identity in identities:
        if (may is None or may(identity)) and _SEED.search(identity):
            short.setdefault(_SEED.sub("", identity), []).append(identity)
    return {names[0]: name for name, names in short.items() if len(names) == 1 and name not in identities}


def read_file(path, root=None, started=None, tracked=None, runner=None):
    """The case report in the file at ``path`` where it is a test runner's own and no JUnit file,
    in the fields a JUnit report fills (leaf_test_validity.parse_junit, which asks this first);
    None for any other file, which that reader reads. The format is told by the content: a
    check's ``{junit_path}`` is the path of the run's case report, whatever the runner writes.

    Jest: the report of ``jest --json --outputFile=<path>``, a JSON object with
    ``testResults``. A case is ``<file>::<group> > <test>``, the form of a vitest JUnit report:
    the test file as its path in the tree the check ran in (_jest_file), the ``describe`` groups
    around the test and its title. Its status is what Jest says: passed, failed, and skipped for
    a test the project skips or leaves to do; any other word (``focused``) is an error, since
    nothing says that the test passed. A case named twice keeps its worst outcome. A test file
    that Jest calls failed while no test of it failed is one case more, ``<file>::test file``, and
    an error: a file that does not load (a module it imports is gone) has no test in the report
    and would be missing without a word, and one whose ``afterAll`` raised has only tests that
    passed. With ``root``, ``case_errors`` maps at most MAX_FAILED_CASES of the cases that did
    not pass to what failure_digest lets an author see (the type, whose code raised it, the place
    in the author's own code). For a test that failed, of those cases, what a repair may be told
    of the failure is kept beside it, where the check's own command asks for Jest's report
    (``runner`` is ``jest``, assertion_feedback.report_form; that module states the limits):
    ``case_assertions`` maps the case to what a matcher of Jest's own compared, and
    ``case_messages`` to {``lines``: the message of its error, ``from``: the file of the frame
    that raised it} where that frame is a source file of the tree other than the case's own test
    file (_jest_raised). ``case_modules`` maps a case, a test file that does not load among them,
    to the module that could not be found and the file that asked for it (asked_module), and
    ``case_transforms`` to the file that the project's transform refused (asked_transform).
    Nothing else of a message is kept.

    Bounded as a JUnit report is: a regular file that is not reached through a link, at most
    MAX_JUNIT_BYTES of UTF-8, MAX_CASES cases whose names are at most MAX_CASE_BYTES. A report
    past a bound says which (TOO_MANY_CASES, REPORT_TOO_LARGE, IDENTITIES_TOO_LARGE); anything
    else that is not such a report but begins like one is INVALID_REPORT.

    Like a JUnit file of vitest or of the Node test runner, the report is written by the process
    under test: nothing here shows a report that a candidate's code rewrote before the process
    ended. Only a pytest run carries the verifier's own two cases for that (tripwire)."""
    import stat

    from .leaf_test_validity import (IDENTITIES_TOO_LARGE, INVALID_REPORT, MAX_CASE_BYTES, MAX_CASES,
                                     MAX_FAILED_CASES, MAX_JUNIT_BYTES, REPORT_TOO_LARGE, TOO_MANY_CASES, _SEVERITY)
    unavailable = lambda reason: {"case_evidence": "unavailable", "case_evidence_reason": reason}  # noqa: E731
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)  # here: os.fdopen refuses a directory and leaves its descriptor open
            return None
    except OSError:
        return None  # parse_junit says what a file that cannot be opened is
    with os.fdopen(descriptor, "rb") as stream:
        try:
            # Only the beginning is looked at to tell the format: a JUnit file is read by its own reader, piece
            # by piece, and may be as large as that reader allows.
            data = stream.read(_SNIFFED)
        except OSError:
            return None  # parse_junit says what a file that cannot be read is
        if not data.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
            return None  # no JSON object: a JUnit file, or nothing this reader knows
        try:
            data += stream.read(max(0, MAX_JUNIT_BYTES + 1 - len(data)))  # one byte past the bound shows a report beyond it
        except OSError:
            return unavailable(INVALID_REPORT)
    if len(data) > MAX_JUNIT_BYTES:
        return unavailable(REPORT_TOO_LARGE)
    try:
        report = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return unavailable(INVALID_REPORT)
    files = report.get("testResults") if isinstance(report, dict) else None
    if not isinstance(files, list) or not all(isinstance(item, dict) for item in files):
        return unavailable(INVALID_REPORT)
    statuses, errors, size = {}, {}, 0
    said = {"compared": {}, "raised": {}, "module": {}, "transform": {}}
    for item in files:
        tests = item.get("assertionResults")
        if not isinstance(item.get("name"), str) or not item["name"] or not isinstance(tests, list):
            return unavailable(INVALID_REPORT)
        file = _jest_file(item["name"], root)
        found = []
        for test in tests:
            groups = test.get("ancestorTitles") if isinstance(test, dict) else None
            if (not isinstance(test, dict) or not isinstance(test.get("title"), str) or not test["title"]
                    or not isinstance(groups, list) or not all(isinstance(group, str) for group in groups)):
                return unavailable(INVALID_REPORT)
            found.append((file + "::" + " > ".join([*groups, test["title"]]),
                          _JEST_ENDS.get(test.get("status"), "errors"), test.get("failureMessages"),
                          test.get("failureDetails")))
        if item.get("status") == "failed" and not any(outcome in ("failed", "errors") for _, outcome, _, _ in found):
            # The file failed and no test of it did: it does not load, or what it runs around its tests
            # raised (an afterAll). Without a case of its own the report would read as all passed.
            found.append((file + "::" + JEST_FILE, "errors", item.get("message"), None))
        for identity, outcome, messages, details in found:
            if identity not in statuses:
                size += len(identity.encode())
                if len(statuses) >= MAX_CASES:
                    return unavailable(TOO_MANY_CASES)
                if size > MAX_CASE_BYTES:
                    return unavailable(IDENTITIES_TOO_LARGE)
            if _SEVERITY[outcome] >= _SEVERITY[statuses.get(identity, "passed")]:
                statuses[identity] = outcome
                if outcome in ("failed", "errors") and root is not None \
                        and (identity in errors or len(errors) < MAX_FAILED_CASES):
                    error = _jest_error(messages, root, started, tracked)
                    if error:
                        errors[identity] = error
                    for kept in said.values():  # the worse outcome of a case named twice says nothing of the other
                        kept.pop(identity, None)
                    # A module that could not be found, of a test or of a test file that does not load.
                    module = asked_module(_jest_text(messages), root, started, tracked) if runner == "jest" else None
                    # A file that the project's transform refused, for every test that loads it.
                    refused = asked_transform(_jest_text(messages), root, started, tracked) if runner == "jest" and not module else None
                    if module:
                        said["module"][identity] = module
                    elif refused:
                        said["transform"][identity] = refused
                    elif outcome == "failed" and error and runner == "jest":
                        from .assertion_feedback import of_jest
                        compared = of_jest(_jest_text(messages))
                        thrown = None if compared else _jest_raised(messages, details, file, root, started, tracked)
                        if compared:
                            said["compared"][identity] = compared
                        elif thrown:
                            said["raised"][identity] = thrown
    short = unseeded(statuses)  # a property test is its label, where that is one case's alone
    if short:
        statuses, errors = ({short.get(key, key): value for key, value in kept.items()} for kept in (statuses, errors))
        said = {kind: {short.get(key, key): value for key, value in kept.items()} for kind, kept in said.items()}
    cases = {key: sum(value == key for value in statuses.values()) for key in ("passed", "failed", "errors", "skipped")}
    cases["executed"] = len(statuses) - cases["skipped"]
    return {"case_evidence": "available", "cases": cases, "case_status": statuses,
            **({"case_errors": errors} if errors else {}),
            **({"case_assertions": said["compared"]} if said["compared"] else {}),
            **({"case_messages": said["raised"]} if said["raised"] else {}),
            **({"case_modules": said["module"]} if said["module"] else {}),
            **({"case_transforms": said["transform"]} if said["transform"] else {})}
