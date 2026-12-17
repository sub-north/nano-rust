# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two cases of the verifier's own in every pytest run whose cases it reads: one that passes and
one that fails.

A check's cases are read from the report pytest writes, and pytest has imported the code under
test by then. Code that turns the runner's failures into passes from inside (a patch of its
report objects made at import, say) turns this failing case into a pass too, and the report
shows it. So a run is read like this (read):

- ``held``: the passing case passed and the failing case failed. The report is taken, without
  the two cases. The failing case does not count among the run's failures (the plugin puts
  pytest's own count back once the case is reported), so the process ends as it would have
  without the two: with "tests failed" only when something of the project's failed, or when
  something else made the run fail that no case shows (a coverage floor, say).
- ``tripped``: the failing case is reported as passed. Something reports failures as passes;
  the check has failed, whatever else its report says.
- ``unavailable``: the cases are not in the report as they must be (the run could not load them,
  a setting of the project left them out or skipped them, or the report was cut). The check is
  run again without them, and its result says so; a candidate's run in which they are
  unavailable when the original's held them is no evidence (verification.compare_result).

The cases are items a plugin adds when collection is over, so no file is put into the tree, no
path of the command changes and no selection (-k, -m) of the project's own leaves them out. The
plugin is a module beside the run's private report, named at random like the two cases, and found
through the last entry of PYTHONPATH.

This catches a blanket rewrite of results, which is the simple way. A rewrite that leaves these
two cases alone gets past it; they cannot look like the project's own tests to code that looks.
"""
from __future__ import annotations

import os
from pathlib import Path
import secrets

PLUGIN = '''import pytest


class Case(pytest.Item):
    def __init__(self, fails=False, **arguments):
        super().__init__(**arguments)
        self.fails = fails

    def runtest(self):
        if self.fails:
            raise AssertionError("the verifier's own failing case")

    def repr_failure(self, excinfo, style=None):
        return "the verifier's own failing case"

    def reportinfo(self):
        return getattr(self, "path", getattr(self, "fspath", None)), None, self.name


_SESSION = []


def pytest_sessionstart(session):
    # In every process of the run: where tests are distributed, the one that counts collects nothing itself.
    _SESSION[:] = [session]
    distributed = session.config.pluginmanager.getplugin("dsession")
    counts = getattr(distributed, "_handlefailures", None)
    if callable(counts):  # that process keeps a count of failures of its own, which stops the run at a limit
        def without(report):
            if report.nodeid.rpartition("::")[2] != %(fails)r:
                counts(report)
        distributed._handlefailures = without


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    items.append(Case.from_parent(session, name=%(passes)r))
    items.append(Case.from_parent(session, name=%(fails)r, fails=True))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_logreport(report):
    # The failing case is no failure of the run: pytest's count of failures is what it was before the
    # case was reported, and the case does not reach a limit of failures (-x), so the process ends
    # as it would have without the case.
    session = _SESSION[0] if _SESSION and report.nodeid.rpartition("::")[2] == %(fails)r else None
    if session is None:
        yield
        return
    counted, option = session.testsfailed, getattr(session.config, "option", None)
    limit = getattr(option, "maxfail", None)
    if limit:
        option.maxfail = 0
    yield
    session.testsfailed = counted
    if limit:
        option.maxfail = limit


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    # The failing case is no test of the project's to run first next time.
    cache = getattr(session.config, "cache", None)
    failed = cache.get("cache/lastfailed", None) if cache is not None else None
    if isinstance(failed, dict) and %(fails)r in failed:
        failed.pop(%(fails)r)
        cache.set("cache/lastfailed", failed)
'''


def plant(directory, argv, program):
    """Put the plugin into ``directory`` (the run's private one) and return how to run with it:
    {"argv": the command with the plugin named after pytest at ``argv[program]``, "path": what
    goes last on PYTHONPATH, "passes" and "fails": the two cases as the report will name them}."""
    mark = secrets.token_hex(8)
    module, passes, fails = "nanolize_tripwire_" + mark, "verifier_case_%s_a" % mark, "verifier_case_%s_b" % mark
    Path(directory, module + ".py").write_text(PLUGIN % {"passes": passes, "fails": fails}, encoding="utf-8")
    return {"argv": [*argv[:program + 1], "-p", module, *argv[program + 1:]], "path": str(directory),
            "passes": "::" + passes, "fails": "::" + fails, "mark": mark}


def unnamed(output, planted):
    """A run's ``output`` (bytes) without what is new in every run: the mark in the names of the two
    cases and of their plugin. What is kept of a check's output then says "verifier_case_a" and
    "verifier_case_b" (the one that fails) in every run."""
    return output.replace(("_" + planted["mark"]).encode(), b"")


def environment(env, planted):
    """``env`` with the plugin's directory last on its PYTHONPATH."""
    return {**env, "PYTHONPATH": os.pathsep.join([*filter(None, [env.get("PYTHONPATH")]), planted["path"]])}


def read(planted, result, parsed):
    """What a run with the cases showed (see the module docstring): "held", "tripped" or
    "unavailable". ``parsed`` (leaf_test_validity.parse_junit's reading of the report) loses the
    two cases whatever they showed: they are the verifier's, in no result. ``result`` stays what
    the process said: its exit status is the run's own (see alone)."""
    cases = parsed.get("case_status") if parsed.get("case_evidence") == "available" else None
    if not isinstance(cases, dict):
        return "unavailable"
    passed, failed = cases.pop(planted["passes"], None), cases.pop(planted["fails"], None)
    counts = {key: sum(value == key for value in cases.values()) for key in ("passed", "failed", "errors", "skipped")}
    parsed["cases"] = {**counts, "executed": len(cases) - counts["skipped"]}
    for key in ("module_failures", "case_errors", "case_assertions", "case_messages", "case_modules", "case_transforms"):  # nothing of the verifier's own failure is the project's
        if key in parsed:
            kept = ([name for name in parsed[key] if name != planted["fails"]] if isinstance(parsed[key], list)
                    else {name: value for name, value in parsed[key].items() if name != planted["fails"]})
            if kept:
                parsed[key] = kept
            else:
                del parsed[key]
    if failed == "passed":
        return "tripped"
    if passed != "passed" or failed != "failed":
        return "unavailable"
    return "held"


def alone(result, parsed):
    """Whether a run in which the cases held ended as failed although no case of the project's
    failed. Either something else made the run fail (a coverage floor), or this project's pytest
    counts the verifier's failing case after all (a plugin that counts failures by itself, or
    stops for them): the same command without the cases tells which."""
    cases = parsed.get("cases") if parsed.get("case_evidence") == "available" else None
    return (result.get("status") == "failed" and isinstance(cases, dict)
            and not cases.get("failed") and not cases.get("errors"))
