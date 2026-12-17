# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the failed assertion of a check's own program compared, from one more run that is no evidence.

A manifest's check may be a small program written into its command: ``python -c "from pkg import
fmt; assert fmt(1e6) == '1e+06'"``. It has no test file and no case report, so when its assertion
fails on a candidate the repair is told an ``AssertionError`` and nothing else, and repairs by
trial: one such repair took ten minutes where one that was told the failing frame took two.

The frozen command is never changed: how it is launched is part of the contract's digest, of the
baseline and of the exported bundle. Where it passed on the original and failed on a candidate
with an AssertionError, the same check is run once more, there and then (the same tree and
sandbox, within what the first run left of the check's own limit of time), with its program
wrapped (wrapped): each ``assert`` that compares two values evaluates them once, as the plain
program does, and the wrapper knows what the assertion that ended the program compared. The line
it prints for that assertion (``assert 3 == 4``, as pytest writes one) is put into the candidate's
result under ``case_assertions``, where the feedback of a repair finds it under the limits that
hold for every such line (assertion_feedback). Nothing else of the second run is kept: its status,
exit code and output are no result of the check, and the comparison never reads them.

Only a comparison with one operator is reported (``==``, ``!=``, ``<``, ``in``, ``is`` and their
relatives), and only when the AssertionError that ended the program is the one that assertion
raised: an assertion of another form, an error a library raised, a program that ends another way
and a second run that does not end in that assertion say nothing, and the repair is told what it
was told before. Only the program a Python interpreter is given with ``-c`` is read: an assertion
in a file it runs is never touched, and no other command is a program (``bash -c``, a test
runner's ``-c`` option).

The candidate's code runs in the second run as in the first, so it can print such a line itself.
That is the cost every told assertion has (assertion_feedback): the line is cut to what a real
one can be, and it reaches the candidate's own repair and nobody else.
"""
from __future__ import annotations

import json
from pathlib import PurePath

CASE = "program"  # the name under which a result's case_assertions holds the line: the check has no case
MARK = "NANOLIZE-ASSERTION-COMPARED "  # before the line, on a line of its own in the wrapper's stderr
MAX_VALUE = 140  # characters of one compared value, as its repr
MAX_SAID = len("assert ") + 2 * MAX_VALUE + len(" not in ")  # the longest line a wrapper prints
SHORTEST = 1.0  # seconds: with less left of the check's limit there is no second run

# The wrapper is the program of the second run. It uses nothing but the standard library of the
# check's own interpreter and runs the program where ``python -c`` runs it, in the module __main__;
# the names it adds there all start with __nanolize_, and what it needs besides is local to one
# function. An ``assert`` becomes the statement it stands for (``if __debug__: if not test: raise
# AssertionError(message)``) with the comparison evaluated once by the wrapper and the error made
# by the wrapper, which so knows which assertion raised the error that ends the program.
_WRAPPER = '''def __nanolize_wrapped__():
    import ast
    signs = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
             ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}
    state = {"compared": None, "raised": None}
    def said(value):
        try:
            text = repr(value)
        except Exception:
            text = "<" + type(value).__name__ + ">"
        return text if len(text) <= %(limit)d else text[:%(limit)d - 1] + "\\u2026"
    def compared(left, right, sign, holds):
        held = bool(holds(left, right))
        state["compared"] = None if held else "assert " + said(left) + " " + sign + " " + said(right)
        return held
    def failed(comparison, *message):
        error = AssertionError(*message)
        state["raised"] = (error, state["compared"] if comparison else None)
        return error
    def reported(error):
        raised = state["raised"]
        return raised[1] if raised is not None and raised[0] is error else None
    def name(text):
        return ast.Name(id=text, ctx=ast.Load())
    class Asserts(ast.NodeTransformer):
        def visit_Assert(self, node):
            self.generic_visit(node)
            test, comparison = node.test, False
            if isinstance(test, ast.Compare) and len(test.ops) == 1 and type(test.ops[0]) in signs:
                holds = ast.Lambda(
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="left"), ast.arg(arg="right")], vararg=None,
                                       kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                    body=ast.Compare(left=name("left"), ops=[test.ops[0]], comparators=[name("right")]))
                test = ast.Call(func=name("__nanolize_compared__"),
                                args=[test.left, test.comparators[0], ast.Constant(value=signs[type(test.ops[0])]), holds],
                                keywords=[])
                comparison = True
            error = ast.Call(func=name("__nanolize_failed__"),
                             args=[ast.Constant(value=comparison), *([node.msg] if node.msg is not None else [])], keywords=[])
            raising = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=test), body=[ast.Raise(exc=error, cause=None)], orelse=[])
            return ast.copy_location(ast.If(test=name("__debug__"), body=[raising], orelse=[]), node)
    tree = ast.fix_missing_locations(Asserts().visit(ast.parse(%(source)r, "<string>")))
    return compile(tree, "<string>", "exec"), compared, failed, reported
__nanolize_code__, __nanolize_compared__, __nanolize_failed__, __nanolize_reported__ = __nanolize_wrapped__()
del __nanolize_wrapped__
try:
    exec(__nanolize_code__)
except AssertionError as __nanolize_error__:
    __nanolize_line__ = __nanolize_reported__(__nanolize_error__)
    if __nanolize_line__:
        __import__("sys").stderr.write("\\n%(mark)s" + __import__("json").dumps(__nanolize_line__) + "\\n")
        __import__("sys").stderr.flush()
    raise
'''


def program(check):
    """Where a check's command gives a Python interpreter its program with ``-c``, and the program:
    (the index in its argv, the source). The interpreter is the first item named python or pypy,
    and its options are read as it reads them, bundled ones too (``-Bc``), up to ``-c``. None for
    any other check: a module (``-m``), a script, a program on standard input, a program glued to
    its flag, and every ``-c`` that is another command's option (``bash -c``, ``pytest -c``, the
    arguments of a module)."""
    from .runners import _INTERPRETER, _TAKES_A_VALUE
    argv = check.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        return None
    start = next((at for at, item in enumerate(argv) if _INTERPRETER.match(PurePath(item).name)), None)
    index = None if start is None else start + 1
    while index is not None and index < len(argv) and argv[index].startswith("-") and argv[index] not in {"-", "--"}:
        option = argv[index]
        if option.startswith("--"):
            index += 2 if option == "--check-hash-based-pycs" else 1
            continue
        for at, letter in enumerate(option[1:], 1):
            if letter == "c":
                return (index + 1, argv[index + 1]) if not option[at + 1:] and index + 1 < len(argv) else None
            if letter == "m":
                return None
            if letter in _TAKES_A_VALUE:
                index += 0 if option[at + 1:] else 1
                break
        index += 1
    return None


def wrapped(check):
    """``check`` with its program wrapped for the second run (the module's text says how), or None
    when its command carries no program."""
    found = program(check)
    if found is None:
        return None
    index, source = found
    argv = list(check["argv"])
    argv[index] = _WRAPPER % {"source": source, "limit": MAX_VALUE, "mark": MARK}
    return {**check, "argv": argv}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _time(check, result):
    """The seconds the second run gets, or None when it gets none: three times what the first run
    took, five at least, and never more than the first run left of the check's own limit. So the
    two runs together stay within that limit, which is what a batch of checks is given time for
    (where the checks run on a compute node as well), and a program that now takes much longer
    than it did is not waited for."""
    took, limit = result.get("duration_seconds"), check.get("timeout")
    took = max(0.0, took) if _number(took) else 0.0
    wanted = max(5.0, 3 * took)
    if _number(limit):
        wanted = min(wanted, limit - took)
    return wanted if wanted >= SHORTEST else None


def wanted(check, result):
    """Whether the candidate's ``result`` of ``check`` is one a second run can say more about: the
    check carries its own program, it ran to its end and failed, it has no case report, and what
    its output says went wrong is an AssertionError (``output_errors``, failure_digest)."""
    if program(check) is None or result.get("status") != "failed" or isinstance(result.get("case_status"), dict):
        return False
    errors = result.get("output_errors")
    return isinstance(errors, list) and any(isinstance(error, dict) and error.get("type") == "AssertionError"
                                            for error in errors)


def line(result):
    """The line the wrapper printed in a second run's ``result``: the last one after MARK in its
    stderr, or None when the run did not end in an assertion the wrapper reports."""
    found = None
    for text in str(result.get("stderr") or "").splitlines():
        if text.startswith(MARK):
            try:
                said = json.loads(text[len(MARK):])
            except ValueError:
                continue
            if isinstance(said, str) and said.startswith("assert "):
                found = said[:MAX_SAID]  # what a wrapper prints is no longer, whoever printed this one
    return found


def diagnose(check, result, run):
    """Add to the candidate's ``result`` of ``check`` what its failed assertion compared, where a
    second run says it (wanted, wrapped, line): ``case_assertions`` {CASE: [the line]}. ``run``
    runs a check as the first run ran this one and returns its result. Returns ``result``; its
    status, exit code and output stay those of the first run."""
    if not wanted(check, result):
        return result
    again, seconds = wrapped(check), _time(check, result)
    said = line(run({**again, "timeout": seconds})) if again is not None and seconds is not None else None
    if said:
        result["case_assertions"] = {CASE: [said]}
    return result
