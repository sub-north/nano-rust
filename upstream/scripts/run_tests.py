#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the unit tests in parallel, each test class in a process of its own.

    python scripts/run_tests.py                          # everything under tests/
    python scripts/run_tests.py -j 8 test_cli test_mcp.McpTests

The tests and the verdict are those of ``python -m unittest discover -s tests`` (or of
``python -m unittest`` with the same names), which stays the reference and is what CI runs
on main (a pull request's shards are scripts/ci_tests.py);
only the process boundaries differ, so a test that passes here does not depend on what
another class left behind. tests/durations.json lists the slow
classes: it orders the processes (longest first) and splits a class slower than SPLIT seconds
into several processes of about CHUNK seconds. It only schedules, here and for those shards;
refresh it with --record.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
# A test job's checks run on this machine, whatever scheduler it has (nanolize.check_executor).
os.environ.setdefault("NANOLIZE_CHECK_EXECUTOR", "local")
DURATIONS = TESTS / "durations.json"
SPLIT, CHUNK, RECORDED = 20, 10, 3  # seconds; --record keeps the classes slower than RECORDED
MARK = "run_tests result: "
# The processes that are running, each the leader of a session of its own, so stop() can end them.
RUNNING, STOPPED, LOCK = set(), threading.Event(), threading.Lock()


def _cases(suite):
    for item in suite:
        yield from _cases(item) if isinstance(item, unittest.TestSuite) else [item]


def _class(test):
    return type(test).__module__ + "." + type(test).__qualname__


def child(names):
    """Run the named tests in this process (the working directory is tests/, as for discover);
    the last line of output reports the tests it loaded, the counts and each class's seconds
    inside its tests."""
    sys.path.insert(0, os.getcwd())
    spent = collections.Counter()

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            self.started = time.perf_counter()
            super().startTest(test)

        def stopTest(self, test):
            spent[_class(test)] += time.perf_counter() - self.started
            super().stopTest(test)

    runner = unittest.TextTestRunner(resultclass=Result, warnings=None if sys.warnoptions else "default")
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    tests = [test.id() for test in _cases(suite)]  # now: a suite drops each test it has run
    result = runner.run(suite)
    print(MARK + json.dumps({"ran": result.testsRun, "skipped": len(result.skipped), "seconds": spent,
                             "tests": tests}), flush=True)
    return 0 if result.wasSuccessful() else 1


def units(names, durations):
    """The processes to run, slowest first: (the test names of one process, its expected seconds,
    the ids of the tests it is to run). Each given name is loaded as ``python -m unittest`` loads
    it, so a test named alone runs alone. What cannot be loaded (a module that cannot be imported,
    a name that matches nothing) is one process under the name as given, which reports the error."""
    sys.path.insert(0, str(TESTS))
    loader = unittest.TestLoader()
    loaded = [(name, loader.loadTestsFromName(name)) for name in names] or [(None, loader.discover(str(TESTS)))]
    found = []
    for given, suite in loaded:
        classes = collections.defaultdict(list)
        for test in _cases(suite):
            if type(test).__name__ == "_FailedTest":  # the loader's stand-in; discover names it by the module
                found.append(([given or test._testMethodName], 1, [test.id()]))
            elif test.id() not in classes[_class(test)]:  # discover finds a class again where it is imported
                classes[_class(test)].append(test.id())
        for name, tests in classes.items():
            expected = durations.get(name, 1)
            parts = min(len(tests), -(-expected // CHUNK)) if expected > SPLIT else 1
            if parts == 1:  # the class by its name, unless the unit is a single test (the class may have more)
                found.append(([name] if len(tests) > 1 else tests, expected, tests))
            else:  # contiguous runs of tests, as even in number as they come
                size = -(-len(tests) // parts)
                found += [(tests[start:start + size], expected / parts, tests[start:start + size])
                          for start in range(0, len(tests), size)]
    return sorted(found, key=lambda unit: -unit[1])


def environment(scratch):
    """The tests' environment: PATH starts with a directory that holds only a link to git. A job
    runs git hundreds of times and each call otherwise searches the whole PATH, which is a
    quarter of a job test's time where exec calls are audited. The same git runs either way."""
    git = shutil.which("git")
    if git is None:
        return None
    os.symlink(git, Path(scratch) / "git")
    return {**os.environ, "PATH": os.pathsep.join([scratch, os.environ.get("PATH", os.defpath)])}


def _signal(process, number):
    """Signal a unit and the helpers it started: it leads its own session, so the group is its own."""
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass


def stop(*_):
    """Stop the run on Ctrl-C or a request to terminate, which reach only the runner (each unit is
    in a session of its own): interrupt every unit, as the terminal did when they shared its
    session, and let no other start; a second signal kills the units that are still running. The
    run then ends (130) once the units it started have. The handler raises nothing: an exception
    raised wherever a signal lands can leave a lock of the pool held, and the run would hang."""
    with LOCK:
        for process in RUNNING:
            _signal(process, signal.SIGKILL if STOPPED.is_set() else signal.SIGINT)
        STOPPED.set()
    os.write(2, b"\nInterrupted: the running tests were stopped.\n")  # not print: this may interrupt one


def run(unit, timeout, env):
    names, _, planned = unit
    started = time.monotonic()
    # The output goes to a file, not a pipe: nothing then waits for a helper that outlives the unit.
    with tempfile.TemporaryFile() as log:
        with LOCK:  # stop() reaches every unit that started, and none starts after it
            if STOPPED.is_set():
                return None
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--unit", *names], cwd=TESTS,
                                       stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            RUNNING.add(process)
        try:
            code, late = process.wait(timeout=timeout), ""
        except subprocess.TimeoutExpired:
            _signal(process, signal.SIGKILL)
            process.wait()
            code, late = 1, "\nNo result after " + str(timeout) + " seconds; the process was killed.\n"
        finally:
            with LOCK:
                RUNNING.discard(process)
        log.seek(0)
        output = log.read().decode(errors="replace") + late  # a test may print bytes that are not text
    report, start = None, output.rfind(MARK)  # the last marker, also after a line a test left unfinished
    if start >= 0:
        line, _, rest = output[start + len(MARK):].partition("\n")
        try:
            report, output = json.loads(line), (output[:start] + rest).rstrip("\n") + "\n"
        except ValueError:
            pass
    if report is None:  # the process ended without finishing its tests
        report, code = {"ran": 0, "skipped": 0, "seconds": {}, "tests": planned}, code or 1
    loaded = report.pop("tests")
    if sorted(loaded) != sorted(planned):  # a pass of other tests is not a pass of these
        code = 1
        output += ("\nThe process loaded " + str(len(loaded)) + " tests, not the " + str(len(planned)) + " planned for "
                   "it. Not in both: " + ", ".join(sorted(set(loaded) ^ set(planned))[:20]) + "\n")
    return {"names": names, "code": code, "output": output, "elapsed": time.monotonic() - started, **report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="modules, classes or tests, as for python -m unittest (default: all)")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 2,
                        help="processes at a time (default: one per CPU)")
    parser.add_argument("-v", "--verbose", action="store_true", help="print each process as it finishes")
    parser.add_argument("--timeout", type=int, default=900, help="seconds one process may take (default: 900)")
    parser.add_argument("--record", action="store_true", help="rewrite tests/durations.json from this run of all tests")
    args = parser.parse_args(argv)
    if args.record and args.names:
        parser.error("--record measures the whole suite; give no names")
    durations = json.loads(DURATIONS.read_text()) if DURATIONS.is_file() else {}
    started = time.monotonic()
    work = units(args.names, durations)
    results = []
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, stop)
    with tempfile.TemporaryDirectory() as scratch, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        env = environment(scratch)
        pending = {pool.submit(run, unit, args.timeout, env) for unit in work}
        while pending:
            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for result in (future.result() for future in done):
                if result is None or STOPPED.is_set():
                    continue  # not started, or ended by the stop: a stopped run has no verdict
                results.append(result)
                if args.verbose or result["code"]:
                    label = result["names"][0] + (" (+" + str(len(result["names"]) - 1) + ")" if len(result["names"]) > 1 else "")
                    print(("ok   " if not result["code"] else "FAIL ") + label + "  " + str(round(result["elapsed"], 1)) + "s", flush=True)
    if STOPPED.is_set():
        return 130
    failed = [result for result in results if result["code"]]
    for result in failed:
        print("\n" + "=" * 70 + "\n" + " ".join(result["names"]) + "\n" + result["output"], end="")
    ran, skipped = sum(result["ran"] for result in results), sum(result["skipped"] for result in results)
    print("\nRan " + str(ran) + " tests in " + str(round(time.monotonic() - started, 1)) + "s (" + str(len(work))
          + " processes, " + str(args.jobs) + " at a time)")
    if failed:
        print("FAILED (processes=" + str(len(failed)) + ")")
        return 1
    print("OK" + (" (skipped=" + str(skipped) + ")" if skipped else ""))
    if args.record:
        spent = collections.Counter()
        for result in results:
            spent.update(result["seconds"])
        DURATIONS.write_text(json.dumps({name: round(seconds) for name, seconds in sorted(spent.items())
                                         if seconds >= RECORDED}, indent=1) + "\n")
        print("Recorded " + str(DURATIONS.relative_to(ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(child(sys.argv[2:]) if sys.argv[1:2] == ["--unit"] else main())
