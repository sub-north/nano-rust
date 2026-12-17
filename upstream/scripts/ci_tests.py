#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one shard of the unit tests as a pull request's job does, and run again alone what failed.

    python scripts/ci_tests.py --shard 2/6   # the second of six shards, in this one process
    python scripts/ci_tests.py --check 6     # print six shards; fail unless they hold every test once
    python scripts/ci_tests.py --only test_cli.CliTests.test_help   # the named tests, loaded the same way

Run it where ``python -m unittest discover -s tests -v`` is run. That command stays the reference:
main runs it whole, in one process, and a failure there is a failure. A shard loads the suite as
that command does (every test module is imported, in the same order, by the same program), then
runs its share of the test classes in the order discovery gave them, so a test sees what the
modules of the other shards did at import but nothing their tests left behind.

A test class is never split. The classes are dealt out by the seconds ``tests/durations.json``
records for them (DEFAULT seconds a test for a class it does not list): the longest first, each
to the shard that is lightest so far. A stale file only makes the shards uneven.

When a shard fails with at most LIMIT tests, and each is an ordinary test (no module that did
not import, no fixture of a class or a module, no unexpected success), those tests are run once
more in a new process. If they pass there the shard passes and names them as flaky, in the log
and in the job's summary; if one fails again, or the shard does not qualify, the shard fails.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

START = "tests"                       # relative to the working directory, as for discover
DURATIONS = Path(START) / "durations.json"
DEFAULT, LIMIT = 0.5, 5               # seconds a test of an unrecorded class; tests run again


def cases(suite):
    for item in suite:
        yield from cases(item) if isinstance(item, unittest.TestSuite) else [item]


def class_of(test):
    return type(test).__module__ + "." + type(test).__qualname__


def loader_made(test):
    """A module that failed to import or skipped itself: the loader's stand-in, not a test class."""
    return type(test).__module__ == "unittest.loader"


def deal(counts, shards, durations):
    """{class: shard index} for {class: its number of tests}, and the seconds estimated per shard."""
    seconds = {name: durations.get(name, DEFAULT * tests) for name, tests in counts.items()}
    loads, where = [0.0] * shards, {}
    for name in sorted(seconds, key=lambda name: (-seconds[name], name)):
        lightest = min(range(shards), key=lambda index: (loads[index], index))
        where[name], loads[lightest] = lightest, loads[lightest] + seconds[name]
    return where, loads


def split(tests, shards, durations):
    """The tests of each shard, in the order given; a loader's stand-in is in every shard."""
    where, loads = deal(collections.Counter(class_of(test) for test in tests if not loader_made(test)),
                        shards, durations)
    return [[test for test in tests if loader_made(test) or where[class_of(test)] == index]
            for index in range(shards)], loads


def recorded():
    return json.loads(DURATIONS.read_text()) if DURATIONS.is_file() else {}


def named(tests, names):
    found = [test for test in tests if test.id() in names]
    missing = sorted(set(names) - {test.id() for test in found})
    if missing:
        raise SystemExit("No such test: " + ", ".join(missing))
    return found


def as_unittest(select, run=True):
    """What ``select`` keeps of the tests ``python -m unittest discover -s tests -v`` finds: loaded
    by the default loader of the same program with the same arguments, and (with ``run``) run by
    it. Returns the tests, or the result."""
    script = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0] or ".").resolve() == script:
        sys.path[0] = os.getcwd()     # -m puts the working directory there, not this directory
    sys.argv = [os.path.basename(sys.executable) + " -m unittest", "discover", "-s", START, "-v"]
    loader, kept = unittest.defaultTestLoader, []

    def discover(*args, **kwargs):
        del loader.discover           # only the program's own discovery is filtered
        kept.extend(select(list(cases(loader.discover(*args, **kwargs)))))
        return loader.suiteClass(kept if run else [])

    loader.discover = discover
    try:
        program = unittest.main(module=None, exit=False) if run else None
        if not run:
            loader.discover(START)
    finally:
        vars(loader).pop("discover", None)
    return program.result if run else kept


def again(result):
    """The ids of the failed tests to run once more, or None when a second run settles nothing."""
    if result.unexpectedSuccesses:
        return None
    ids = []
    for test, _ in result.failures + result.errors:
        test = getattr(test, "test_case", test)       # a failed subTest stands for its test
        if not isinstance(test, unittest.TestCase) or loader_made(test):
            return None
        if test.id() not in ids:
            ids.append(test.id())
    return ids if 0 < len(ids) <= LIMIT else None


def summarize(title, ids):
    """Into the job's summary, where GitHub gives one."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("### " + title + "\n\n" + "".join("- `" + name + "`\n" for name in ids) + "\n")


def shard(text):
    try:
        index, total = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("K/N, as in 2/6") from None
    if not 1 <= index <= total:
        raise argparse.ArgumentTypeError("K/N with 1 <= K <= N")
    return index, total


def check(shards):
    tests = as_unittest(lambda tests: tests, run=False)
    parts, loads = split(tests, shards, recorded())
    own = [test for test in tests if not loader_made(test)]
    times = collections.Counter(id(test) for part in parts for test in part if not loader_made(test))
    for index, (part, load) in enumerate(zip(parts, loads), 1):
        print(f"{index}/{shards}: {len(part)} tests of {len({class_of(test) for test in part})} classes, "
              f"about {load / 60:.1f} minutes as recorded")
    print(f"{len(own)} tests of {len({class_of(test) for test in own})} classes"
          + (f", and {len(tests) - len(own)} stand-ins of the loader in every shard" if len(own) < len(tests) else ""))
    whole = all(times[id(test)] == 1 for test in own) and sum(times.values()) == len(own)
    empty = [index for index, part in enumerate(parts, 1) if not any(not loader_made(test) for test in part)]
    if not whole or empty:
        print("Not every test is in exactly one shard." if not whole else f"No test in shard {empty[0]}/{shards}.")
    return int(not whole or bool(empty))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=shard, metavar="K/N", help="run the K-th of N shards, and once more alone what failed")
    mode.add_argument("--check", type=int, metavar="N", help="print N shards and fail unless they hold every test once")
    mode.add_argument("--only", nargs="+", metavar="TEST", help="run the tests with these ids")
    args = parser.parse_args(argv)
    if args.check is not None:
        return check(args.check)
    if args.only:
        result = as_unittest(lambda tests: named(tests, args.only))
        return int(not result.wasSuccessful() or result.testsRun != len(set(args.only)))
    index, total = args.shard
    result = as_unittest(lambda tests: split(tests, total, recorded())[0][index - 1])
    if not result.testsRun:
        print(f"Shard {index}/{total} ran no test.", flush=True)
        return 5                      # what unittest itself answers from Python 3.12 on
    if result.wasSuccessful():
        return 0
    ids = again(result)
    if ids is None:
        print(f"Not run again: more than {LIMIT} tests failed, or what failed is no single test.", flush=True)
        return 1
    print(f"\nRunning the {len(ids)} failed test(s) once more, alone in a new process.\n", flush=True)
    sys.stderr.flush()
    alone = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--only", *ids]).returncode
    if alone:
        print(f"\nFailed in shard {index}/{total} and again alone: " + ", ".join(ids), flush=True)
        summarize(f"Failed in shard {index}/{total} and again alone", ids)
        return 1
    print("\n" + "\n".join(f"::warning title=Flaky test::{name} failed in shard {index}/{total} and passed alone"
                           for name in ids), flush=True)
    summarize(f"Flaky: failed in shard {index}/{total}, passed alone", ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
